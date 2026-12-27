"""Rebuild the Swift parity fixture: a made-up workout, its model, and what vbt.live says about it.

    python apple/make_fixture.py        # after any change to vbt/live.py

`swift test` in apple/LiftEngine then checks that the watch engine says exactly the same.
Made-up data only: nothing from your recordings goes into the fixture.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from vbt import live as L  # noqa: E402
from test_live import B, C, PLAN, _part, _workout  # noqa: E402

OUT = ROOT / "apple/LiftEngine/Tests/LiftEngineTests/Fixtures"


def main():
    model = L.model_from([_part(*_workout(PLAN, s, k)) for s, k in ((1, 1.0), (2, 1.15))]).to_json()
    data, _ = _workout([(C, 7), (B, 6), (C, 12), (B, 3)], 11, tempo=1.05)
    data = {k: np.round(v, 5) for k, v in data.items()}
    tr, ev = L.run(L.LiveModel.from_json(model), data)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model.json").write_text(json.dumps(model))
    (OUT / "workout.json").write_text(json.dumps({
        "samples": np.column_stack([data["t"], data["acc"], data["grav"], data["gyro"]]).tolist(),
        "reps": [{"t": e["t"], "exercise": e["label"], "n": e["n"]} for e in ev if e["event"] == "rep"],
        "sets": [{"exercise": s["label"], "bouts": s["bouts"], "start": s["t_start"], "end": s["t_end"],
                  "rest": s["rest_s"], "loss": s["velocity_loss_pct"],
                  "speeds": [r and r["mean_velocity"] for r in s["rep_list"]],
                  "rom": [r and r["rom_m"] for r in s["rep_list"]]} for s in tr.sets]}))
    print(OUT, len(ev), "events")


if __name__ == "__main__":
    main()
