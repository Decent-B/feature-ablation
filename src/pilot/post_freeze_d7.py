"""POST-FREEZE, EXPLORATORY: "D7", the ablation strategy (mean vs resample) as a dependence test.

Why: the preregistration tests the strategy only as secondary analysis S2 (D1 and D2 recomputed under resample
ablation, plus Kendall tau of the method ranking). This script asks the D-test questions directly, with the frozen
helpers in analysis_v3 (measure, _compare, reversal_test) and the frozen thresholds (delta, alpha, B):
  D7 (difference, like D1/D2/D6): for each of the 9 methods, Ē(mean) - Ē(resample) in the reference cell;
     holds if at least one is reliable (|diff| >= delta, CI excludes 0, BH q <= alpha within the 9).
  D7 reversal (like D3-D5): a method pair whose order reverses reliably between the two strategies.
Mean and resample cells share the (model, task) bootstrap weights, so the differences are paired.
The frozen files are not edited; label the result post-freeze. It never changes the headline label.

Usage: .venv/bin/python -m pilot.post_freeze_d7 <confirm run dir>
Writes <run dir>/analyze/post_freeze/d7_strategy.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import analysis_v3 as A
from .utils import read_json


def main(run_dir: Path) -> Path:
    man = read_json(run_dir / "manifest.json")
    hyp = A.load_hyp3(run_dir)
    dat = A.Data(run_dir, int(hyp["metric"]["bootstrap"]), int(man["config"]["seed"]), hyp)
    cells = A.plan_cells(dat, read_json(run_dir / "inclusion.json"), man["config"])
    ref, rs = cells["reference"], cells["resample"]
    dat.mode = "avg"
    mm, mr = A.methods(dat, ref), A.methods(dat, rs)

    frozen = {(r["basis"], r["rule"]): r["E_bar"] for r in read_json(run_dir / "analyze" / "methods.json")
              if r["model"] == ref["model"] and r["task"] == ref["task"] and r["layer"] == ref["layer"]
              and r["strategy"] == "mean" and r["basis"] in A.BASES}
    for k, v in frozen.items():                                   # must reproduce the frozen Ē exactly
        assert abs(mm[k][0] - v) < 1e-9, ("mismatch with frozen methods.json", k)

    items = [{"fixed": f"{b}/{r}", "x": "mean", "y": "resample", "a": mm[(b, r)], "b": mr[(b, r)]}
             for b in A.BASES for r in A.RULES3 if (b, r) in mm and (b, r) in mr]
    items = A._compare(dat, items)
    rel = [it for it in items if it["reliable"]]
    diff = {"holds": bool(rel), "n_comparisons": len(items), "n_reliable": len(rel), "comparisons": items}
    rev = A.reversal_test(dat, {"mean": ref, "resample": rs})

    out = run_dir / "analyze" / "post_freeze" / "d7_strategy.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(A.clean_json({"note": "POST-FREEZE, EXPLORATORY (see src/pilot/post_freeze_d7.py)",
                                            "B": dat.B, "delta": dat.delta, "alpha": dat.alpha,
                                            "cells": {"mean": ref, "resample": rs},
                                            "D7_difference": diff, "D7_reversal": rev}), indent=1))
    print(f"D7 difference: {diff['n_reliable']} of {diff['n_comparisons']} reliable, holds={diff['holds']}")
    print(f"D7 reversal: {rev['n_reliable']} of {rev['n_comparisons']} reliable, {rev['n_reversals']} reversals, "
          f"holds={rev['holds']}")
    for it in items:
        print(f"  {it['fixed']:14s} mean-resample {it['point']:+.3f} [{it['ci'][0]:+.3f}, {it['ci'][1]:+.3f}] "
              f"q={it['q']:.3f} reliable={it['reliable']}")
    for r in rev["reversals"]:
        print("  REV", r)
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1]))
