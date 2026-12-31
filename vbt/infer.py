"""Sensor data only: find the sets, name the exercises, count the reps.

This is the "one day just give it sensor data" mode. It runs on every workout
as a *shadow test*: with the log hidden, and with personal knowledge learned
only from *other* workouts, how close does it get to what was logged? The
score is tracked by vbt.evaluate and shown in each report, so progress toward
log-free use is measured, not guessed.

Steps:
1. candidate segments: regular-rhythm runs on every rep signal (vbt.align.candidate_runs),
   overlapping runs merged;
2. recognise: the most similar stored sets (vbt.fingerprint), or, without a fingerprint
   library, the nearest personal prototype (vbt.personal.Prototypes);
3. count: that exercise's generic profile re-detects the reps and the set's true edges
   (learned rep signals are for known windows only; learned count mode and norms apply);
4. filter: keep stretches whose reps look like stored sets of that exercise; without a
   fingerprint library, segments that look like lifting (enough regular, clean reps,
   plausible range of motion), where unrecognised regular movement is kept as "unknown";
5. join: consecutive segments of the same exercise a few seconds apart are one set
   (split-squat legs, a re-grip).
"""
import json
from pathlib import Path

import numpy as np

from .align import candidate_runs
from .head import (
    has_head,
    head_channels,
    head_edge_range,
    head_features,
    head_prior_penalty,
    is_head_primary_exercise,
    is_walking_head,
)
from .workout import PROFILES, FEATURES, analyze_set, set_features, split_bouts, rep_shape, same_exercise
from . import personal as P
from . import fingerprint as F

MIN_REPS = 3
UNKNOWN_FACTOR = 2.5      # distance beyond this x the exercises' own spread -> "unknown"
# Set-vs-noise rule. PROVISIONAL: tuned on 2026-11-01 only (keeps 21/21 real sets, drops
# 13/14 noise segments there). Re-check with every new workout; replace with a learned
# filter once checked sessions provide enough real and noise examples.
MIN_ROM_M = 0.15          # reps smaller than this are fidgeting / walking arm swing
NEAR_DIST = 1.2           # close to a known exercise's prototype
LOOK_PCT = 95             # a set may sit as far from its exercise as 95% of your real sets do
PRINT_WEIGHT = 20.0       # fingerprint distance (0.05-0.3) vs rhythm (0.5 x cv): the look decides
LIFT_CV, LIFT_ROM, LIFT_CLEAN = 0.25, 0.25, 0.75   # or unmistakably lift-like on its own


def is_set(dist, cv, rom, clean_frac):
    """Does a candidate look like a real set rather than walking, loading plates or fidgeting?"""
    if rom < MIN_ROM_M:
        return False
    return dist <= NEAR_DIST or (cv <= LIFT_CV and rom >= LIFT_ROM and clean_frac >= LIFT_CLEAN)


def _blocks(data, fs=25.0, gap_s=1.5):
    runs = candidate_runs(data, fs, pos_prom_m=0.08, grav_prom=0.12, min_len=4)
    bl = []
    for r in sorted(runs, key=lambda r: r.t_start):
        if bl and r.t_start <= bl[-1][1] + gap_s:
            bl[-1][1] = max(bl[-1][1], r.t_end)
        else:
            bl.append([r.t_start, r.t_end])
    return [tuple(b) for b in bl]


def _count(data, a, b, key, placement, fs, label=""):
    """Generic rep signal for the exercise (see infer_sets: learned signals are log-guided only)."""
    return analyze_set(data, a, b, key, fs=fs, placement=placement, profile=None, extend=0, label=label)


def _quality(reps):
    if len(reps) < 2:
        return 1.0, 0.0, 0.0
    rs = np.array([r["rep_s"] for r in reps])
    cv = float(rs.std() / (rs.mean() + 1e-9))
    clean = float(np.mean([r["ok"] for r in reps]))
    rom = float(np.median([r["rom"] for r in reps if r["ok"]] or [r["rom"] for r in reps]))
    return cv, clean, rom


def _fits(reps, key, norm_rom):
    """Do these cycles make a plausible set of this exercise? -> (cv, clean, rom) or None."""
    if len(reps) < MIN_REPS:
        return None
    bouts = PROFILES.get(key, PROFILES["auto"])["bouts"]
    if bouts > 1:
        units = split_bouts(reps, bouts)
        if len(units) < 2 or min(len(u) for u in units) < 2:
            return None
    cv, clean, rom = _quality(reps)
    ok = cv <= 0.45 and clean >= 0.5 and rom >= (0.5 * norm_rom if norm_rom else 0.10)
    return (cv, clean, rom) if ok else None


def _by_prototype(data, a, b, protos, prof_by_label, placement, fs, distances):
    """The best lift-like hypothesis for one segment, by motion-feature prototypes (no fingerprints)."""
    best = None
    has_h = has_head(data)
    for label in protos.labels:
        key = protos.keys.get(label, "auto")
        # generic rep signals only. A learned signal (vbt.personal) is chosen on sets with
        # known edges; here, tried as a hypothesis on every segment, it also finds tidy
        # "reps" in other exercises, and with unknown edges it counts worse (2026-12-05:
        # rope pushdown gz/bottom cost 6 points of readiness; recounting with it after
        # naming still lost 4 exact counts). Learned count_mode and norms still apply.
        reps = _count(data, a - 2, b + 2, key, placement, fs, label=label)["reps"]
        if has_h and len(reps) >= 4:
            he = head_edge_range(data, reps, key)
            if he is not None:
                reps = reps[he[0]:he[1]]
        fit = _fits(reps, key, (prof_by_label.get(label) or {}).get("rom_m"))
        if fit is None:
            continue
        cv, clean, rom = fit
        span = (reps[0]["t_start"], reps[-1]["t_end"])
        hf = head_features(data, *span) if has_h else None
        if hf is not None and rom < 0.18 and is_walking_head(data["head"], *span):
            continue
        f = set_features(data, *span)
        # rep shape helps choose WHICH exercise; the set-vs-noise gate (is_set) stays on
        # the summary-feature distance it was calibrated with
        try:
            full = distances(f, span, rep_shape(data, reps), head_feats=hf).get(label, np.inf)
            dist = distances(f, span, None, head_feats=hf).get(label, np.inf)
        except TypeError:
            h_pen = 2.5 * head_prior_penalty(hf, key, label) if hf is not None else 0.0
            full = distances(f, span, rep_shape(data, reps)).get(label, np.inf) + h_pen
            dist = distances(f, span, None).get(label, np.inf) + h_pen
        # only hypotheses under which the segment looks like a real set compete
        if is_set(dist, cv, rom, clean) and (best is None or full + 0.5 * cv < best[0]):
            best = (full + 0.5 * cv, label, key, reps, dist, cv, rom, dist <= UNKNOWN_FACTOR * protos.spread)
    return [best[1:]] if best else []


def _by_look(data, a, b, protos, prof_by_label, placement, fs, distances, ch, prints, head_ch=None):
    """Every set in one segment, by fingerprints: stretches whose cycles look like stored reps.

    A segment can hold more than one set (supersets) or a set plus plate handling, so each
    exercise proposes the stretch that looks like it and the closest looks win, as long as
    they don't overlap."""
    limit = F.CYCLE_LIMIT * prints.limit(95)
    has_h = has_head(data)
    found = []
    for label in protos.labels:
        key = protos.keys.get(label, "auto")
        norm = (prof_by_label.get(label) or {}).get("rom_m")
        every = _count(data, a - 2, b + 2, key, placement, fs, label=label)["reps"]
        if len(every) < MIN_REPS:
            continue
        prof = PROFILES.get(key, PROFILES["auto"])
        runs = [every[i:j] for i, j in F.matching_runs(prints.cycles(ch, every, label) or [], limit) if j - i >= MIN_REPS]
        tidy = _fits(every, key, norm)
        # barbell: only the matching cycles (walk-outs, bar setup and plates go). Elsewhere a
        # tidy segment keeps all its cycles: nothing is racked, and trimming cut real reps.
        if tidy and not (runs and key in F.BARBELL):
            options = [every]
        else:
            options = runs if prof["bouts"] == 1 else []
        for reps in options:
            if has_h and len(reps) >= 4:
                he = head_edge_range(data, reps, key)
                if he is not None:
                    reps = reps[he[0]:he[1]]
            cv, clean, rom = _quality(reps)
            span = (reps[0]["t_start"], reps[-1]["t_end"])
            hf = head_features(data, *span) if has_h else None
            if hf is not None and rom < 0.18 and is_walking_head(data["head"], *span):
                continue
            p = (F.window_print_with_head(ch, head_ch, *span)
                 if (head_ch is not None and hf is not None) else F.window_print(ch, *span))
            look = (next((d for d, c in prints.rank(p["shape"], head_shape=p.get("head_shape"))
                          if c == prints.name_for(label)), np.inf) if p else np.inf)
            if hf is not None:
                look = look + head_prior_penalty(hf, key, label)
            dist = distances(set_features(data, *span), span, None).get(label, np.inf)
            # A set looks like stored sets as a whole. Second chance: it tidily repeats cycles
            # that do; the only way in for lifts that leave the wrist still (leg curl), whose
            # print looks like standing around.
            vis_ok = prof.get("visible", True) or (hf is not None and is_head_primary_exercise(key, label))
            whole = look <= prints.limit(LOOK_PCT) and vis_ok
            if whole or (runs and tidy and is_set(dist, cv, rom, clean)):
                found.append((PRINT_WEIGHT * min(look, 9.0) + 0.5 * cv, label, key, reps, dist, cv, rom, True))
    keep = []
    for h in sorted(found, key=lambda h: h[0]):
        t0, t1 = h[3][0]["t_start"], h[3][-1]["t_end"]
        if all(t1 <= k[3][0]["t_start"] or t0 >= k[3][-1]["t_end"] for k in keep):
            keep.append(h)
    return [h[1:] for h in keep]


def infer_sets(data, protos, prof_by_label=None, placement="wrist", fs=50.0, distances=None, prints=None):
    """Sensor-only set list. protos: vbt.personal.Prototypes (required).

    Every known exercise is tried as a hypothesis for each candidate segment: its
    own rep signal finds the reps and the set's edges, motion features are measured
    over those reps only, and the distance to that exercise's prototype says how
    well it fits. The best lift-like hypothesis wins. (Measuring features over the
    whole segment fails: segments often include setup fidgeting.)

    distances: optional callable(features, (t0, t1), shape) -> {label: distance}, used by
    the shadow test to hide the set being judged from the prototypes.

    prints: optional vbt.fingerprint.Library of other workouts; it then replaces the
    prototypes (see _by_look). Measured 2026-12-27, 5 workouts, 110 sets, log hidden: found
    98 -> 101, named 67 -> 88, exact 31 -> 46 and fully right 27 -> 45 of 99, false sets
    25 -> 8. Every workout is better on named, exact and fully right; Nov 1 finds 20
    sets instead of 22 (one of the two had been "found" as another exercise). The design was
    chosen on these workouts, so the next new workout is the real test.
    """
    prof_by_label = prof_by_label or {}
    distances = distances or (lambda f, span, shape=None, head_feats=None: protos.distances(f, shape, head_feats))
    ch = F.channels(data) if prints and F.usable(data, placement) else None
    head_ch = head_channels(data["head"], ch[0]) if (ch is not None and has_head(data)) else None
    out = []
    for a, b in _blocks(data):
        found = _by_prototype(data, a, b, protos, prof_by_label, placement, fs, distances) if ch is None \
            else _by_look(data, a, b, protos, prof_by_label, placement, fs, distances, ch, prints, head_ch=head_ch)
        for label, key, reps, dist, cv, rom, known in found:
            mode = (prof_by_label.get(label) or {}).get("count_mode", "all")
            units = split_bouts(reps, PROFILES.get(key, PROFILES["auto"])["bouts"])
            counted = [sum(r["ok"] for r in u) if mode == "clean" else len(u) for u in units]
            out.append({"t_start": round(reps[0]["t_start"] - 1.0, 2), "t_end": round(reps[-1]["t_end"] + 1.0, 2),
                        "label": label if known else None, "guess": label, "key": key,
                        "distance": round(dist, 3),
                        "reps": sum(counted), "cycles": len(reps), "clean_reps": sum(r["ok"] for r in reps),
                        "bouts": counted, "count_mode": mode,
                        "rep_cv": round(cv, 3), "rom_m": round(rom, 3), "_reps": reps,
                        "mean_velocity": round(float(np.mean([r["mean_velocity"] for r in reps])), 3)})
    # join consecutive segments of the same exercise (per-side bouts, re-grips)
    joined = []
    for s in sorted(out, key=lambda s: s["t_start"]):
        if joined and s["label"] and s["label"] == joined[-1]["label"]:
            prev = joined[-1]
            bouts = PROFILES.get(prev["key"], PROFILES["auto"])["bouts"]
            if s["t_start"] - prev["t_end"] <= (15.0 if bouts > 1 else 4.0):
                if ch is not None:       # the cycles are already checked: just put them together
                    reps = prev["_reps"] + [r for r in s["_reps"] if r["t_start"] >= prev["_reps"][-1]["t_end"] - 0.5]
                else:
                    reps = _count(data, prev["t_start"], s["t_end"], s["key"], placement, fs)["reps"]
                prev.update(t_end=s["t_end"], reps=len(reps), clean_reps=sum(r["ok"] for r in reps), _reps=reps,
                            bouts=[len(u) for u in split_bouts(reps, bouts)])
                continue
        if joined and s["t_start"] < joined[-1]["t_end"]:
            # overlapping segments: keep the one with more clean reps
            if s["clean_reps"] > joined[-1]["clean_reps"]:
                joined[-1] = s
            continue
        joined.append(s)
    for s in joined:
        del s["_reps"]
    return joined


# ------------------------------------------------------------------ shadow test
def _match(inferred, truth):
    """Greedy one-to-one matching by overlap. Returns {truth_index: inferred_index}."""
    pairs = []
    for i, g in enumerate(truth):
        if g.get("t_start") is None:
            continue
        for j, s in enumerate(inferred):
            ov = min(g["t_end"], s["t_end"]) - max(g["t_start"], s["t_start"])
            if ov > 0:
                pairs.append((ov, i, j))
    used_i, used_j, m = set(), set(), {}
    for ov, i, j in sorted(pairs, reverse=True):
        if i not in used_i and j not in used_j:
            m[i] = j
            used_i.add(i)
            used_j.add(j)
    return m


def shadow_test(d, data, log_sets, truth, root, placement="wrist"):
    """Run sensor-only inference with the log hidden and score it against the log.

    Personal knowledge comes from *other* checked sessions. With none yet, it falls
    back to this session's other sets (leave-one-set-out, flagged 'same day':
    optimistic, since grip and fit don't change within a day).
    """
    sid = Path(d).name
    others = P.load_evidence(root, exclude=sid)
    prof_by_label = P.profiles(root, exclude=sid)
    mode = "other workouts"
    protos = P.Prototypes.from_root(root, exclude=sid)
    distances = None
    if protos is None:
        mine = P.load_evidence(root)
        mine = [e for e in mine if e["session"] == sid]
        if not mine:
            return {"mode": "unavailable", "note": "no checked sets yet to learn from"}
        rows = mine[0]["sets"]
        protos = P.Prototypes(rows)
        mode = "same day (leave-one-set-out)"
        tw = {r["index"]: (truth[r["index"] - 1]["t_start"], truth[r["index"] - 1]["t_end"]) for r in rows
              if truth[r["index"] - 1].get("t_start") is not None}

        cache = {}

        def distances(f, span, shape=None):
            hide = tuple(sorted(r["index"] for r in rows if r["index"] in tw
                                and min(tw[r["index"]][1], span[1]) - max(tw[r["index"]][0], span[0]) > 0))
            if hide not in cache:
                keep = [r for r in rows if r["index"] not in hide]
                cache[hide] = P.Prototypes(keep) if len({r["label"] for r in keep}) >= 2 else protos
            return cache[hide].distances(f, shape)
    # fingerprints need other workouts too; the same-day fallback stays on prototypes
    prints = F.load(root, exclude=sid) if others else None
    inferred = infer_sets(data, protos, prof_by_label, placement, distances=distances, prints=prints)
    m = _match(inferred, truth)
    rows = []
    for i, (s, g) in enumerate(zip(log_sets, truth)):
        if g.get("unsure") or g.get("skipped") or g.get("t_start") is None:
            continue                     # not checkable: unsure, or the sensor didn't record it
        j = m.get(i)
        row = {"set": i + 1, "label": s["exercise"], "logged": s["reps"], "found": j is not None,
               "reps_checked": not g.get("reps_unsure")}
        if j is not None:
            x = inferred[j]
            per_side = PROFILES.get(x["key"], PROFILES["auto"])["bouts"] > 1
            units = x["bouts"] if per_side else [x["reps"]]
            err = max(abs(u - s["reps"]) for u in units)
            row.update(guess=x["guess"], known=x["label"] is not None, named=same_exercise(x["label"], s["exercise"]),
                       sensed=units, rep_err=err,
                       t_start=x["t_start"], t_end=x["t_end"])
        rows.append(row)
    found = [r for r in rows if r["found"]]
    n = len(rows)
    # a set whose logged count the user isn't sure of (reps_unsure) is scored on found and
    # named only; exact reps and readiness are over the sets with a trusted count
    counted = [r for r in found if r["reps_checked"]]
    n_rc = sum(r["reps_checked"] for r in rows)
    res = {"mode": mode, "n_sets": n, "trained_on_sets": sum(len(e["sets"]) for e in others),
           "found": len(found),
           # with unconfirmed sets in the log, an unmatched detection may be one of them: unknown
           "false_sets": (None if any(g.get("unsure") for g in truth)
                          else sum(1 for j in range(len(inferred)) if j not in m.values())),
           "unmatched_found": sum(1 for j in range(len(inferred)) if j not in m.values()),
           "named": sum(r["named"] for r in found),
           "n_reps_checked": n_rc,
           "reps_exact": sum(r["rep_err"] == 0 for r in counted),
           "reps_within1": sum(r["rep_err"] <= 1 for r in counted),
           "fully_right": sum(r["named"] and r["rep_err"] == 0 for r in counted),
           "rows": rows,
           "unmatched": [{k: v for k, v in x.items() if k in ("t_start", "t_end", "guess", "reps")}
                         for j, x in enumerate(inferred) if j not in m.values()]}
    res["readiness_pct"] = round(100 * res["fully_right"] / n_rc, 1) if n_rc else None
    return res


def main(argv=None):
    """python -m vbt.infer <session_id> : sensor-only shadow test for one session."""
    import argparse
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    from .pipeline import load_session, logged_sets, SESSIONS
    ap = argparse.ArgumentParser(prog="python -m vbt.infer")
    ap.add_argument("sid")
    a = ap.parse_args(argv)
    d, meta, log, data = load_session(a.sid)
    truth = json.loads((d / "sets.json").read_text())["sets"]
    r = shadow_test(d, data, logged_sets(log), truth, SESSIONS,
                    (meta.get("sensor_info") or {}).get("placement", "wrist"))
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=1))
    for row in r.get("rows", []):
        print(row)


if __name__ == "__main__":
    main()
