"""POST-FREEZE, EXPLORATORY: tests of the v3 extension (documents/pilot-v3-extension.md). Never changes the frozen
headline label; every number here is labelled post-freeze.

Data: the base run's chunks (minus the ungated tasks, which the extension recomputes) plus the extension run's
chunks. Bootstrap weights depend only on (seed, model, task), so the two runs' interventions are paired exactly as
inside one run. Every helper and threshold is the frozen analysis_v3 one (measure, difference_test, reversal_test,
_compare; delta, alpha, B); the script first checks that it reproduces the frozen Ē of every base method.

Tests (bases B4 = sae, pca, dims, mlp unless noted):
  D1, D2          reference cell, as frozen, with MLP neurons (6 basis pairs x 3 rules; 3 rule pairs x 4 bases)
  D3              reversal between tasks, all tasks incl. the ungated ones; also D3_five_tasks with the frozen
                  three bases (what D3 would have been without the entry check) and D3_base_tasks (MLP, frozen tasks)
  D4              reversal between models: every model incl. the extension's new ones (Gemma-2-9B); also D4_two_models
                  (the base run's two, with MLP), D4_three_bases (all models, frozen bases), D4_sae_only, D4_native
                  (pca, dims, mlp: bases native to each model), D4_gemma_sizes (gemma-2-2b vs gemma-2-9b, main SAEs)
                  and D4_gemma_sizes_16k (the same with both models' 16k SAE: everything matched but model size)
  D6@m            the SAE-width test inside another model's D4 cell, when its second width ran (gemma-2-9b: 131k vs 16k)
  D1@m, D2@m      D1 and D2 inside each other model's D4 cell (same design as the reference cell: one setting,
                  every basis x rule + random, same budgets), so no extra interventions
  D5              reversal between depths
  D7              mean vs resample ablation (difference per method + reversal), as post_freeze_d7, with MLP
  D8 any depth    difference per method between the any-depth cell and the reference depth (holds if one is
                  reliable) and reversal between the two; descriptive: reversal vs each single depth, the any-depth
                  cell vs each method's best single depth, and which layers the picked units come from
  D9 all layers   the same with every layer pooled (bases pca, dims, mlp; 9 methods), plus all layers vs the
                  depth-test pool (difference per method and reversal)
Supporting: S4 single budgets and S5 cost-matched for the extended tests; S1 / S3 controls for MLP neurons.
Writes analyze/ext_tests.json, analyze/ext_methods.json and report_v3_extend.md in the extension run.
Usage: .venv/bin/python -m pilot.post_freeze_ext <extension run dir>
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis_v3 as A
from . import stats
from .utils import read_json, write_json
from .v3common import HarnessError

B3 = ("sae", "pca", "dims")
B4 = ("sae", "pca", "dims", "mlp")
B9 = ("pca", "dims", "mlp")                          # D9: bases available at every layer
POOL = {"any": -1, "all": -2}                        # layer code of the pooled cells in result rows
RULES3 = A.RULES3


class CombinedData(A.Data):
    """analysis_v3.Data over several runs: sources = [(run_dir, tasks to skip)]. The base run's analysis cache is
    read when present and never written."""

    def __init__(self, sources: list, B: int, seed: int, hyp: dict, writable: Path):
        self.run_dir, self.B, self.hyp = Path(writable), B, hyp
        m = hyp["metric"]
        self.delta, self.alpha = float(m["delta"]), float(m["alpha"])
        tabs, Db, Cb, Dp, Cp = [], [], [], [], []
        n = 0
        for rd, skip in sources:
            rd = Path(rd)
            root = rd / "ablate" / "chunks"
            for c in A._chunks(rd):
                if c.relative_to(root).parts[1] in skip:
                    continue
                cpath = Path(str(c.with_suffix("")).replace("/ablate/chunks/", "/analyze/cache/")).with_suffix(f".B{B}.npz")
                s = A.chunk_samples(c, B, seed, cache=(rd == self.run_dir) or cpath.exists())
                r = s["rows"].copy()
                r["i"] = np.arange(n, n + len(r))
                r["source"] = rd.name
                n += len(r)
                tabs.append(r)
                Db.append(s["dmg_b"])
                Cb.append(s["cost_b"])
                Dp.append(s["dmg_p"])
                Cp.append(s["cost_p"])
        self.rows = pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame()
        self.Db = np.concatenate(Db) if Db else np.zeros((0, B))
        self.Cb = np.concatenate(Cb) if Cb else np.zeros((0, B))
        self.Dp = np.concatenate(Dp) if Dp else np.zeros(0)
        self.Cp = np.concatenate(Cp) if Cp else np.zeros(0)
        self._cache = {}
        self.mode = "avg"


# ============================================================================= tests

def _diff(dat, items: list[dict]) -> dict:
    items = A._compare(dat, items)
    rel = [it for it in items if it["reliable"]]
    return {"holds": bool(rel), "n_comparisons": len(items), "n_reliable": len(rel), "comparisons": items,
            "largest": max(items, key=lambda x: abs(x["point"])) if items else None, "computable": bool(items)}


def strategy_test(dat, refc: dict, rsc: dict) -> dict:
    mm, mr = A.methods(dat, refc, B4), A.methods(dat, rsc, B4)
    items = [{"fixed": f"{k[0]}/{k[1]}", "x": "mean", "y": "resample", "a": mm[k], "b": mr[k]} for k in sorted(mm) if k in mr]
    return {"difference": _diff(dat, items), "reversal": A.reversal_test(dat, {"mean": refc, "resample": rsc}, B4)}


def pooled_test(dat, refc: dict, anyc: dict, depth_cells: dict, bases=B4, name: str = "any depth") -> dict:
    """D8 / D9: a pooled cell against the reference depth (the test), against each depth and against each method's best
    single depth (descriptive)."""
    ma, mr = A.methods(dat, anyc, bases), A.methods(dat, refc, bases)
    items = [{"fixed": f"{k[0]}/{k[1]}", "x": name, "y": "reference depth", "a": ma[k], "b": mr[k]}
             for k in sorted(ma) if k in mr]
    out = {"difference": _diff(dat, items),
           "reversal": A.reversal_test(dat, {"reference": refc, "any": anyc}, bases)}
    vs = {}
    for lv, c in depth_cells.items():
        if c == refc:
            continue                                   # already the main reversal test above
        t = A.reversal_test(dat, {lv: c, "any": anyc}, bases)
        vs[lv] = {"n_reversals": t["n_reversals"], "n_reliable": t["n_reliable"], "n_comparisons": t["n_comparisons"],
                  "reversals": t["reversals"]}
    out["reversal_vs_each_depth"] = vs
    per = {lv: A.methods(dat, c, bases) for lv, c in depth_cells.items()}
    best = []
    for k in sorted(ma):
        cands = [(lv, per[lv][k]) for lv in per if k in per[lv]]
        if not cands:
            continue
        lv, m = max(cands, key=lambda x: x[1][0])
        lo, hi = stats.percentile_ci(ma[k][1] - m[1])
        best.append({"method": f"{k[0]}/{k[1]}", "pooled": ma[k][0], "best_depth": lv, "best_single": m[0],
                     "diff": ma[k][0] - m[0], "ci": [float(lo), float(hi)]})
    out["vs_best_single_depth"] = best
    return out


def all_vs_any(dat, allc: dict, anyc: dict) -> dict:
    """D9 vs D8: every layer pooled against the depth-test layers pooled (PCA, raw dims, MLP)."""
    ma, mb = A.methods(dat, allc, B9), A.methods(dat, anyc, B9)
    items = [{"fixed": f"{k[0]}/{k[1]}", "x": "all layers", "y": "depth-test layers", "a": ma[k], "b": mb[k]}
             for k in sorted(ma) if k in mb]
    return {"difference": _diff(dat, items), "reversal": A.reversal_test(dat, {"depth-test layers": anyc,
                                                                              "all layers": allc}, B9)}


def composition(dat, anyc: dict) -> dict:
    """Mean number of ablated units per layer, per pooled-cell method and budget."""
    r = dat.rows
    if r.empty or "units_per_layer" not in r:
        return {}
    g = r[(r.model == anyc["model"]) & (r.task == anyc["task"]) & (r.layer == anyc["layer"])]
    out = defaultdict(dict)
    for (b, rule, k), gg in g.groupby(["basis", "rule", "k"]):
        acc = defaultdict(list)
        for s in gg.units_per_layer.dropna():
            for part in str(s).split(","):
                L, c = part.split(":")
                acc[int(L)].append(int(c))
        out[f"{b}/{rule}"][int(k)] = {L: float(np.mean(v)) for L, v in sorted(acc.items())}
    return dict(out)


def controls_mlp(dat, refc: dict) -> dict:
    r = dat.rows
    out = {"S3_cross_task": [x for x in A.cross_task(dat, refc) if x["basis"] == "mlp"]}
    g = r[(r.model == refc["model"]) & (r.task == refc["task"]) & (r.layer == refc["layer"]) & (r.basis == "mlp")
          & (r.rule == "readout_group")] if not r.empty else r
    if len(g) >= 3:
        ii = g.i.to_numpy()
        rho_s = A.spearman(g.strength.to_numpy(), dat.Db[ii].T)
        lo, hi = stats.percentile_ci(rho_s)
        out["S1_readout_vs_damage"] = {"rho_strength": float(A.spearman(g.strength.to_numpy(), dat.Dp[ii][None])[0]),
                                       "ci": [float(lo), float(hi)], "n_groups": int(len(g)),
                                       "mean_damage": float(dat.Dp[ii].mean())}
    return out


def methods_table(dat, cells: list[dict]) -> list[dict]:
    rows = []
    for c in cells:
        for b in B4 + ("sae_x",):
            for r in RULES3:
                m = A.measure(dat, c, b, r, "avg")
                if m is None:
                    continue
                lo, hi = stats.percentile_ci(m[1])
                d = dat.sel(c, b, r)
                rows.append({**c, "basis": b, "rule": r, "E_bar": m[0], "ci": [float(lo), float(hi)],
                             "mean_cost": float(dat.Cp[d.i].mean()), "max_cost": float(dat.Cp[d.i].max())})
    return rows


def base_holds(base: Path) -> dict:
    """The base run's own test results (D1-D6 from tests.json, D7 from post_freeze_d7 when it was run)."""
    out = {k: bool(v.get("holds")) for k, v in (read_json(base / "analyze" / "tests.json").get("tests") or {}).items()}
    p = base / "analyze" / "post_freeze" / "d7_strategy.json"
    if p.exists():
        out["D7"] = bool(read_json(p)["D7_difference"]["holds"])
    return out


def _label(holds: list[bool]) -> str:
    n = sum(bool(h) for h in holds)
    return "SUPPORTED" if n == 4 else ("PARTIALLY SUPPORTED" if n else "NOT SUPPORTED")


def analyze_ext(ext_dir: Path) -> dict:
    ext_dir = Path(ext_dir)
    cfg = read_json(ext_dir / "manifest.json")["config"]
    base = Path(cfg["base_run"])
    hyp = A.load_hyp3(base)
    B = int(cfg["analysis"]["bootstrap"]) if cfg["base_phase"] == "smoke" else int(hyp["metric"]["bootstrap"])
    ung = set(cfg["extension"]["ungated_tasks"])
    dat = CombinedData([(base, ung), (ext_dir, set())], B, int(cfg["seed"]), hyp, ext_dir)
    inc = read_json(base / "inclusion.json")
    cells = A.plan_cells(dat, inc, cfg)
    refc = cells["reference"]
    dat.mode = "avg"

    # ---- the combined data must reproduce the frozen Ē of every base method
    mism = []
    for rec in read_json(base / "analyze" / "methods.json"):
        if rec["task"] in ung:
            continue
        c = {k: rec[k] for k in ("model", "task", "layer", "strategy")}
        m = A.measure(dat, c, rec["basis"], rec["rule"], "avg")
        if m is None or abs(m[0] - rec["E_bar"]) > 1e-9:
            mism.append({**c, "basis": rec["basis"], "rule": rec["rule"], "frozen": rec["E_bar"],
                         "now": None if m is None else m[0]})
    if mism:
        raise HarnessError(f"post_freeze_ext: {len(mism)} base methods do not reproduce the frozen Ē, e.g. {mism[0]}")

    anyc = {"model": refc["model"], "task": refc["task"], "layer": POOL["any"], "strategy": "mean"}
    allc = {"model": refc["model"], "task": refc["task"], "layer": POOL["all"], "strategy": "mean"}

    def present(c):
        return bool((not dat.rows.empty) and ((dat.rows.layer == c["layer"]) & (dat.rows.model == c["model"])).any())
    has_any, has_all = present(anyc), present(allc)
    task_all = cells.get("task", {})
    task_base = {t: c for t, c in task_all.items() if t not in ung}
    model_all = cells.get("model", {})
    base_models = set(inc["baselines"])
    model_base = {m: c for m, c in model_all.items() if m in base_models}
    gemmas = {m: c for m, c in model_all.items() if m.startswith("google/gemma-2-")}

    def tests(mode):
        dat.mode = mode
        T = {"D1": A.difference_test(dat, refc, "basis", B4), "D2": A.difference_test(dat, refc, "rule", B4),
             "D3": A.reversal_test(dat, task_all, B4), "D3_five_tasks": A.reversal_test(dat, task_all, B3),
             "D3_base_tasks": A.reversal_test(dat, task_base, B4), "D4": A.reversal_test(dat, model_all, B4),
             "D4_two_models": A.reversal_test(dat, model_base, B4),
             "D4_three_bases": A.reversal_test(dat, model_all, B3),
             "D4_sae_only": A.reversal_test(dat, model_all, ("sae",)),
             "D4_native": A.reversal_test(dat, model_all, ("pca", "dims", "mlp")),
             "D5": A.reversal_test(dat, cells.get("depth", {}), B4)}
        if len(gemmas) == 2:
            T["D4_gemma_sizes"] = A.reversal_test(dat, gemmas, B4)
            t16 = A.reversal_test(dat, gemmas, ("sae_x", "pca", "dims", "mlp"))
            if all(A.methods(dat, c, ("sae_x",)) for c in gemmas.values()):
                T["D4_gemma_sizes_16k"] = t16
        for m, c in model_all.items():                 # D1 / D2 inside every other model's D4 cell
            if m != refc["model"]:
                T[f"D1@{m.split('/')[-1]}"] = A.difference_test(dat, c, "basis", B4)
                T[f"D2@{m.split('/')[-1]}"] = A.difference_test(dat, c, "rule", B4)
                if A.methods(dat, c, ("sae_x",)):
                    t6 = A.difference_test(dat, c, "width", ("sae", "sae_x"))
                    sc = cfg["models"][m]["sae"]
                    for it in t6["comparisons"]:
                        it["x"], it["y"] = f"sae ({sc['width']})", f"sae_x ({sc['extra_width']})"
                    T[f"D6@{m.split('/')[-1]}"] = t6
        if cells.get("resample"):
            T["D7"] = strategy_test(dat, refc, cells["resample"])
        if has_any:
            T["D8"] = pooled_test(dat, refc, anyc, cells.get("depth", {}), B4, "any depth")
        if has_all:
            T["D9"] = pooled_test(dat, refc, allc, cells.get("depth", {}), B9, "all layers")
            if has_any:
                T["D9"]["vs_depth_test_pool"] = all_vs_any(dat, allc, anyc)
        return T

    T = tests("avg")
    dat.mode = "avg"
    frozen_like = {"D1": A.difference_test(dat, refc, "basis", B3)["holds"],
                   "D2": A.difference_test(dat, refc, "rule", B3)["holds"],
                   "D4": A.reversal_test(dat, model_base, B3)["holds"]}

    def holds(t):
        if "holds" in t:
            return bool(t["holds"])
        return bool(t["difference"]["holds"])
    sec = {"S4_single_budgets": {}, "S5_cost_matched": {}}
    for k in hyp["metric"]["single_budgets"]:
        sec["S4_single_budgets"][str(k)] = {d: holds(t) for d, t in tests(int(k)).items()}
    c5 = float(hyp["metric"]["cost_matched"])
    sec["S5_cost_matched"] = {"cost": c5, "holds": {d: holds(t) for d, t in tests(("cost", c5)).items()}}
    dat.mode = "avg"
    sec["controls_mlp"] = controls_mlp(dat, refc)
    all_cells = [refc] + list(cells.get("depth", {}).values()) + list(task_all.values()) + \
        list(cells.get("model", {}).values()) + ([cells["resample"]] if cells.get("resample") else []) + \
        ([anyc] if has_any else []) + ([allc] if has_all else [])
    seen, uniq = set(), []
    for c in all_cells:
        k = tuple(sorted(c.items()))
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    res = {"note": "POST-FREEZE, EXPLORATORY (src/pilot/post_freeze_ext.py); never changes the frozen label",
           "base_run": str(base), "extension_run": str(ext_dir), "B": B, "delta": dat.delta, "alpha": dat.alpha,
           "ungated_tasks": sorted(ung), "cells": {**cells, "any_depth": anyc if has_any else None,
                                                   "all_layers": allc if has_all else None},
           "frozen_reproduced": True, "tests": T, "secondary": sec,
           "label_frozen": read_json(base / "analyze" / "tests.json").get("label"),
           "frozen_holds": base_holds(base),
           "label_five_tasks": _label([frozen_like["D1"], frozen_like["D2"], T["D3_five_tasks"]["holds"], frozen_like["D4"]]),
           "label_with_extension": _label([T["D1"]["holds"], T["D2"]["holds"], T["D3"]["holds"], T["D4"]["holds"]]),
           "composition": composition(dat, anyc) if has_any else {},
           "composition_all_layers": composition(dat, allc) if has_all else {},
           "gates": {t: (read_json(base / "inclusion.json")["baselines"].get(refc["model"], {}).get(t))
                     for t in sorted(ung)},
           "models": sorted(model_all), "new_models": sorted(set(model_all) - base_models),
           "new_model_gates": {m: read_json(ext_dir / "models" / m.split("/")[-1].lower() / "gate" / "gate.json")["tasks"]
                               .get(refc["task"], {}) for m in sorted(set(model_all) - base_models)}}
    return A.clean_json(res), A.clean_json(methods_table(dat, uniq))


# ============================================================================= report

def _f(x, nd=3, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _ci(it):
    return f"{_f(it['point'], sign=True)} [{_f(it['ci'][0], sign=True)}, {_f(it['ci'][1], sign=True)}]"


def _rel(it, delta):
    if it["reliable"]:
        return "**yes**"
    if it["ci"][0] <= 0 <= it["ci"][1]:
        return "no: CI includes 0"
    if abs(it["point"]) < delta:
        return f"no: under {delta}"
    return "no: fails the multiple-comparison correction"


def _comp_table(t: dict, delta: float, head=("Fixed", "Comparison")) -> list[str]:
    L = [f"| {head[0]} | {head[1]} | Difference [95% CI] | Reliable? |", "|---|---|---|---|"]
    for it in t["comparisons"]:
        L.append(f"| {it['fixed']} | {it['x']} − {it['y']} | {_ci(it)} | {_rel(it, delta)} |")
    return L


def _rev_line(t: dict) -> str:
    s = f"{t.get('n_reliable', 0)} of {t.get('n_comparisons', 0)} comparisons reliable, {t.get('n_reversals', 0)} reversals"
    if t.get("reversals"):
        s += ": " + "; ".join(f"{r['x']} vs {r['y']} ({r['x_better_at']} / {r['y_better_at']})" for r in t["reversals"][:6])
    return s


def report(res: dict, meth: list[dict], checks: dict) -> str:
    T, d = res["tests"], res["delta"]
    E = {(m["model"].split("/")[-1], m["task"], m["layer"], m["strategy"], m["basis"], m["rule"]): m for m in meth}
    ref = res["cells"]["reference"]
    M, rt, RL = ref["model"].split("/")[-1], ref["task"], ref["layer"]

    def h(t):
        return "yes" if (t.get("holds") if "holds" in t else t["difference"]["holds"]) else "no"
    L = ["# Pilot v3 extension: MLP neurons, units from any depth, D3 without the entry check", "",
         "> **Post-freeze and exploratory.** Not part of the preregistration; the base run's label stays "
         f"**{res['label_frozen']}**. Same analysis code and thresholds as the frozen run (δ = {d}, α = {res['alpha']}, "
         f"{res['B']} bootstrap resamples); the combined data reproduces every Ē of the base run exactly. "
         "\"Frozen\" below means the base run's own result.", "",
         f"Base run: `{res['base_run']}`  ", f"Extension run: `{res['extension_run']}`", "",
         "## At a glance", "",
         "| Test | Question | Frozen | With the extension | Reliable comparisons |", "|---|---|---|---|---|"]
    rows = [("D1", "Does the basis change the damage? (+ MLP)", T["D1"]), ("D2", "Does the rule change it? (+ MLP)", T["D2"]),
            ("D3", "Does the best method change between tasks? (5 tasks, + MLP)", T["D3"]),
            ("D3, 3 bases", "... five tasks, the frozen three bases", T["D3_five_tasks"]),
            ("D4", f"... between the {len(res.get('models') or [])} models? (+ MLP)", T["D4"]),
            ("D5", "... between depths? (+ MLP)", T["D5"])]
    fh = res.get("frozen_holds") or {}

    def yn(k):
        return "—" if k not in fh else ("yes" if fh[k] else "no")
    for k, q, t in rows:
        L.append(f"| {k} | {q} | {yn(k.split(',')[0])} | **{h(t)}** | {t.get('n_reliable', 0)} of "
                 f"{t.get('n_comparisons', 0)} |")
    if "D7" in T:
        L.append(f"| D7 | Does mean vs resample ablation change it? (+ MLP) | {yn('D7')} | **{h(T['D7'])}** | "
                 f"{T['D7']['difference']['n_reliable']} of {T['D7']['difference']['n_comparisons']} |")
    if "D8" in T:
        dd = T["D8"]["difference"]
        L.append(f"| D8 | Does letting units come from any depth change it? | — (new) | **{h(T['D8'])}** | "
                 f"{dd['n_reliable']} of {dd['n_comparisons']} |")
    if "D9" in T:
        dd = T["D9"]["difference"]
        L.append(f"| D9 | ... from any layer? (PCA, raw dims, MLP) | — (new) | **{h(T['D9'])}** | "
                 f"{dd['n_reliable']} of {dd['n_comparisons']} |")
    for k, t in T.items():
        if k.startswith(("D1@", "D2@", "D6@")):
            what = {"D1": "Basis", "D2": "Rule", "D6": "SAE-width"}[k.split("@")[0]]
            L.append(f"| {k} | {what} test in the {k.split('@')[1]} D4 cell "
                     f"| — | **{h(t)}** | {t.get('n_reliable', 0)} of {t.get('n_comparisons', 0)} |")
    L += ["", f"Label if D1–D4 included MLP neurons and five tasks: **{res['label_with_extension']}**. "
          f"With five tasks but the frozen three bases: **{res['label_five_tasks']}**.", ""]

    # ---- D3 without the entry check
    L += ["## D3 with answerability and toxicity (no entry check)", ""]
    for t, g in (res.get("gates") or {}).items():
        if g and g.get("baseline"):
            L.append(f"- {t}: clean AUROC {_f(g['baseline']['auroc'])} (the entry check asked for 0.85); damage is "
                     "measured from this lower starting point.")
    tasks = sorted({k[1] for k in E if k[0] == M and k[2] == RL and k[3] == "mean"})
    L += ["", "| Method | " + " | ".join(tasks) + " |", "|---|" + "---|" * len(tasks)]
    for b in B4:
        for r in RULES3:
            vals = [E.get((M, t, RL, "mean", b, r)) for t in tasks]
            L.append(f"| {b} + {r} | " + " | ".join(_f(v["E_bar"]) if v else "—" for v in vals) + " |")
    L += ["", f"- D3 (four bases, all tasks): {_rev_line(T['D3'])}.",
          f"- D3 (frozen three bases, all tasks): {_rev_line(T['D3_five_tasks'])}.",
          f"- D3 (four bases, frozen tasks only): {_rev_line(T['D3_base_tasks'])}.", ""]

    # ---- D4 with the new models
    models = res.get("models") or []
    L += ["## D4 with " + ", ".join(m.split("/")[-1] for m in models), ""]
    for m, g in (res.get("new_model_gates") or {}).items():
        if g.get("baseline"):
            L.append(f"- {m} is new to the extension: truth clean AUROC {_f(g['baseline']['auroc'])} "
                     f"(entry check {'passed' if g['gate']['pass'] else 'FAILED'}).")
    cols = [(m.split("/")[-1], res["cells"]["model"][m]["layer"]) for m in models]
    L += ["", "| Method | " + " | ".join(f"{n} (L{lay})" for n, lay in cols) + " |", "|---|" + "---|" * len(cols)]
    for b in B4 + ("sae_x",):
        for r in RULES3:
            vals = [E.get((n, rt, lay, "mean", b, r)) for n, lay in cols]
            if b == "sae_x" and not any(vals):
                continue
            L.append(f"| {'sae_x (16k)' if b == 'sae_x' else b} + {r} | " +
                     " | ".join(_f(v["E_bar"]) if v else "—" for v in vals) + " |")
    L += ["", "SAE widths: gemma-2-2b 65k (sae) and 16k (sae_x, from D6); gemma-2-9b 131k (sae) and 16k (sae_x); "
          "Qwen 32k.", "", f"- D4 (all models, four bases): {_rev_line(T['D4'])}.",
          f"- D4 (the base run's two models, four bases): {_rev_line(T['D4_two_models'])}.",
          f"- D4 (all models, the frozen three bases): {_rev_line(T['D4_three_bases'])}.",
          f"- D4, SAE basis only (each model has its own SAE release): {_rev_line(T['D4_sae_only'])}.",
          f"- D4, bases native to each model (PCA, raw dims, MLP): {_rev_line(T['D4_native'])}."]
    if "D4_gemma_sizes" in T:
        L.append(f"- Gemma 2B vs 9B (same family, tokenizer and SAE release): {_rev_line(T['D4_gemma_sizes'])}.")
    if "D4_gemma_sizes_16k" in T:
        L.append(f"- Gemma 2B vs 9B with both models' 16k SAE (only the model size differs): "
                 f"{_rev_line(T['D4_gemma_sizes_16k'])}.")
    for k, t in T.items():
        if k.startswith(("D1@", "D2@", "D6@")):
            what = {"D1": "basis", "D2": "rule", "D6": "SAE width"}[k.split("@")[0]]
            L += ["", f"### {k.split('@')[0]} · {what} in the {k.split('@')[1]} cell (truth, 50% depth)", ""]
            L += _comp_table(t, d, ("Basis", "Comparison") if k.startswith("D2") else ("Rule", "Comparison"))
    L.append("")

    # ---- MLP neurons
    L += ["## MLP neurons as a fourth basis", "", "### D1 · basis (reference setting)", ""]
    L += _comp_table(T["D1"], d, ("Rule", "Comparison"))
    L += ["", "### D2 · rule (reference setting)", ""] + _comp_table(T["D2"], d, ("Basis", "Comparison"))
    L += ["", f"- D5 (depths, four bases): {_rev_line(T['D5'])}."]
    if "D7" in T:
        L += [f"- D7 reversal (mean vs resample, four bases): {_rev_line(T['D7']['reversal'])}.", "",
              "### D7 · mean vs resample ablation", ""] + _comp_table(T["D7"]["difference"], d, ("Method", "Comparison"))
    L += ["", "### Ē and collateral cost of MLP methods", "", "| Setting | Rule | Ē [95% CI] | Mean cost (nats) |",
          "|---|---|---|---|"]
    for m in meth:
        if m["basis"] == "mlp" and m["layer"] != -1:
            L.append(f"| {m['model'].split('/')[-1]} / {m['task']} / L{m['layer']} / {m['strategy']} | {m['rule']} | "
                     f"{_f(m['E_bar'])} [{_f(m['ci'][0])}, {_f(m['ci'][1])}] | {_f(m['mean_cost'], 4)} |")

    # ---- D8
    if "D8" in T:
        D8 = T["D8"]
        L += ["", "## D8 · units from any depth", "",
              "Same settings as D5, but each basis pools the units of every depth-test layer; the rules rank the pool and "
              "the picked units are switched off at their own layers in one pass.", "",
              "| Method | " + " | ".join(f"L{c['layer']}" for c in res["cells"]["depth"].values()) + " | any depth |",
              "|---|" + "---|" * (len(res["cells"]["depth"]) + 1)]
        for b in B4:
            for r in RULES3:
                vals = [E.get((M, rt, c["layer"], "mean", b, r)) for c in res["cells"]["depth"].values()]
                a = E.get((M, rt, -1, "mean", b, r))
                L.append(f"| {b} + {r} | " + " | ".join(_f(v["E_bar"]) if v else "—" for v in vals) +
                         f" | **{_f(a['E_bar']) if a else '—'}** |")
        L += ["", "Any depth − reference depth:", ""] + _comp_table(D8["difference"], d, ("Method", "Comparison"))
        L += ["", f"- Reversal vs the reference depth: {_rev_line(D8['reversal'])}."]
        for lv, v in D8["reversal_vs_each_depth"].items():
            L.append(f"- Reversal vs depth {lv}: {_rev_line(v)}.")
        L += ["", "Any depth vs each method's best single depth (descriptive; the best depth is picked on the same data):",
              "", "| Method | Any depth | Best single depth | Difference [95% CI] |", "|---|---|---|---|"]
        for x in D8["vs_best_single_depth"]:
            L.append(f"| {x['method']} | {_f(x['pooled'])} | {_f(x['best_single'])} ({x['best_depth']}) | "
                     f"{_f(x['diff'], sign=True)} [{_f(x['ci'][0], sign=True)}, {_f(x['ci'][1], sign=True)}] |")
        comp = res.get("composition") or {}
        if comp:
            L += ["", "Where the picked units come from (units per layer, at each budget):", "",
                  "| Method | k | Units per layer |", "|---|---|---|"]
            for meth_k, per_k in comp.items():
                for k, per_L in sorted(per_k.items(), key=lambda x: int(x[0])):
                    L.append(f"| {meth_k} | {k} | " + ", ".join(f"L{lay}: {v:g}" for lay, v in per_L.items()) + " |")

    # ---- D9
    if "D9" in T:
        D9 = T["D9"]
        L += ["", "## D9 · units from any layer", "",
              "Same as D8, but the pool is every layer of the model (PCA, raw dims and MLP neurons; each layer's own PCA).",
              "", "| Method | 50% depth | Depth-test layers (D8) | All layers (D9) | Mean cost, all layers |",
              "|---|---|---|---|---|"]
        for b in B9:
            for r in RULES3:
                a0, a1, a2 = (E.get((M, rt, lay, "mean", b, r)) for lay in (RL, -1, -2))
                L.append(f"| {b} + {r} | {_f(a0['E_bar']) if a0 else '—'} | {_f(a1['E_bar']) if a1 else '—'} | "
                         f"**{_f(a2['E_bar']) if a2 else '—'}** | {_f(a2['mean_cost'], 4) if a2 else '—'} |")
        L += ["", "All layers − reference depth (the D9 test):", ""] + _comp_table(D9["difference"], d, ("Method", "Comparison"))
        L += ["", f"- Reversal vs the reference depth: {_rev_line(D9['reversal'])}."]
        if D9.get("vs_depth_test_pool"):
            v = D9["vs_depth_test_pool"]
            L += ["", "All layers − depth-test layers (does going beyond five layers matter?):", ""]
            L += _comp_table(v["difference"], d, ("Method", "Comparison"))
            L += ["", f"- Reversal between the two pools: {_rev_line(v['reversal'])}."]
        L += ["", "| Method | All layers | Best single depth | Difference [95% CI] |", "|---|---|---|---|"]
        for x in D9["vs_best_single_depth"]:
            L.append(f"| {x['method']} | {_f(x['pooled'])} | {_f(x['best_single'])} ({x['best_depth']}) | "
                     f"{_f(x['diff'], sign=True)} [{_f(x['ci'][0], sign=True)}, {_f(x['ci'][1], sign=True)}] |")
        comp = res.get("composition_all_layers") or {}
        if comp:
            L += ["", "Where the picked units come from (layers with at least one unit):", "",
                  "| Method | k | Units per layer |", "|---|---|---|"]
            for meth_k, per_k in comp.items():
                for k, per_L in sorted(per_k.items(), key=lambda x: int(x[0])):
                    L.append(f"| {meth_k} | {k} | " + ", ".join(f"L{lay}: {v:g}" for lay, v in per_L.items() if v) + " |")

    # ---- supporting
    sec = res["secondary"]
    L += ["", "## Supporting checks", "", "| Test | " + " | ".join(f"k = {k}" for k in sec["S4_single_budgets"]) +
          f" | cost {sec['S5_cost_matched']['cost']} |", "|---|" + "---|" * (len(sec["S4_single_budgets"]) + 1)]
    for t in T:
        L.append(f"| {t} | " + " | ".join("yes" if v.get(t) else "no" for v in sec["S4_single_budgets"].values()) +
                 f" | {'yes' if sec['S5_cost_matched']['holds'].get(t) else 'no'} |")
    cm = sec["controls_mlp"]
    if cm.get("S1_readout_vs_damage"):
        s1 = cm["S1_readout_vs_damage"]
        L.append(f"\n- MLP readout strength vs damage (S1): ρ = {_f(s1['rho_strength'], 2)} "
                 f"[{_f(s1['ci'][0], 2)}, {_f(s1['ci'][1], 2)}] over {s1['n_groups']} groups.")
    if cm.get("S3_cross_task"):
        n = len(cm["S3_cross_task"])
        L.append(f"- MLP task specificity (S3): {sum(x['specific'] for x in cm['S3_cross_task'])} of {n} cross-task "
                 "ablations did less than half the damage of the task's own units.")

    # ---- machinery checks
    L += ["", "## Machinery checks", ""]
    for m, rec in checks.items():
        ok = [k for k, v in rec.items() if isinstance(v, dict) and v.get("pass") is True]
        bad = [k for k, v in rec.items() if isinstance(v, dict) and v.get("pass") is False]
        L.append(f"- {m} (layer {rec.get('layer')}): {len(ok)} passed ({', '.join(ok)})" + (f"; FAILED: {bad}" if bad else ""))
    return "\n".join(L) + "\n"


def stage_analyze_ext(ext_dir: Path) -> dict:
    ext_dir = Path(ext_dir)
    res, meth = analyze_ext(ext_dir)
    out = ext_dir / "analyze"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "ext_tests.json", res)
    write_json(out / "ext_methods.json", meth)
    p = ext_dir / "checks" / "checks.json"
    (ext_dir / "report_v3_extend.md").write_text(report(res, meth, read_json(p) if p.exists() else {}))
    return {"label_with_extension": res["label_with_extension"],
            "holds": {k: (v.get("holds") if "holds" in v else v["difference"]["holds"]) for k, v in res["tests"].items()}}


if __name__ == "__main__":
    r = stage_analyze_ext(Path(sys.argv[1]))
    print(json.dumps(r, indent=1))
