"""POST-FREEZE EXTENSION of pilot v3 (documents/pilot-v3-extension.md; config/v3_extend.yaml). Not preregistered.

Adds, on top of a finished v3 run (the "base": confirm, or smoke for the plumbing test), without editing it:
  * MLP neurons as a fourth basis (`mlp`: the inputs of each decoder layer's down_proj) in every v3 experiment;
  * D8, "any depth": the depth-test settings, but units may come from any of the depth-test layers;
  * D9, "all layers": the same with every layer of the model (PCA, raw dims and MLP neurons);
  * the toxicity and answerability tasks, which failed the entry check on Gemma, run for D3 without it;
  * Gemma-2-9B as a third model in D4 (config `new_models`): the frozen v3 per-model steps, then the D4 cell.
The base's data, gates, PCA, sink thresholds and generic continuations are copied into a new run directory
(runs/v3/extend/<id>/); only the new cells are computed. The analysis (post_freeze_ext) reads both runs' chunks.

  bash run_v3_extend.sh                                   the whole thing, unattended (smoke first, then full)
  bash run_pilot.sh --v3 --extend --base RUN [--resume]   one extension run

Stages (DONE markers; --resume skips finished ones and resumes an interrupted one):
  setup    copy the base artefacts (the ungated tasks' data and tokenization are already there)
  layers   D9: sink thresholds and PCA fits at the layers the base run did not cover (same procedures and seeds)
  new:<m>  each new model: gate_v3.stage_gate (entry checks, sink thresholds, SAE quality with measured input scaling),
           then prep_v3.stage_prep for the reference task (every basis; the frozen code, unchanged), plus one extra
           selection pass for its second SAE width (`sae_x`, Gemma Scope 16k) when that file passes the quality check
  checks   MLP-site, gradient and multi-layer machinery checks (any failure stops the run)
  prep     selection statistics: MLP wherever v3 has a cell; every basis for the ungated tasks; pooled orderings
  ablate   the extension blocks (config/v3_extend.yaml extension.blocks)
  analyze  post-freeze tests and report_v3_extend.md
"""

from __future__ import annotations

import copy
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import bases as BZ
from . import sites as ST
from .utils import CONFIG_DIR, LOG, deep_merge, git_commit, load_yaml, read_json, rng_for, setup_logging, \
    update_json, versions, write_json
from .v3common import V3_RUNS, HarnessError, depths_for, models_in, plan_cells, ref, same, slug, task_ok

EXT_CONFIG = CONFIG_DIR / "v3_extend.yaml"
EXT_RUNS = V3_RUNS / "extend"


# ============================================================================= config and run directory

def load_ext_config(base: Path) -> dict:
    """The base run's own config, with config/v3_extend.yaml `overrides` merged in and its `extension` section."""
    man = read_json(base / "manifest.json")
    ext = load_yaml(EXT_CONFIG)
    cfg = deep_merge(copy.deepcopy(man["config"]), ext.get("overrides") or {})
    cfg["extension"] = ext["extension"]
    if man.get("dev_tiny"):                          # tiny stand-ins for models the base run did not have
        from .devtiny_v3 import dev_tiny_overrides

        cfg = deep_merge(cfg, dev_tiny_overrides(cfg))
    cfg["base_run"] = str(base)
    cfg["base_phase"] = man["config"]["phase"]
    cfg["phase"] = "extend"
    return cfg


def base_models(cfg: dict) -> list[str]:
    base = Path(cfg["base_run"])
    return [m for m in models_in(cfg) if (base / "models" / slug(m) / "gate" / "gate.json").exists()]


def new_models(cfg: dict) -> list[str]:
    """Models of the extension the base run did not have (config extension.new_models)."""
    have = set(base_models(cfg))
    return [m for m in models_in(cfg) if m in (cfg["extension"].get("new_models") or []) and m not in have]


def base_gates(cfg: dict) -> dict:
    base = Path(cfg["base_run"])
    return {m: read_json(base / "models" / slug(m) / "gate" / "gate.json") for m in base_models(cfg)}


def run_gates(run) -> dict:
    """Base gates for the base models, this run's gates for the new models."""
    out = base_gates(run.cfg)
    for m in new_models(run.cfg):
        p = run.run_dir / "models" / slug(m) / "gate" / "gate.json"
        if p.exists():
            out[m] = read_json(p)
    return out


def base_tasks(cfg: dict, model: str) -> list[str]:
    """Tasks the base run included for `model` (passed the entry check, or gates not enforced), minus the ungated
    tasks, which the extension always computes itself."""
    from .v3common import tasks_in

    g = base_gates(cfg)
    ung = set(cfg["extension"]["ungated_tasks"])
    return [t for t in tasks_in(cfg) if t not in ung and task_ok(cfg, g, model, t)]


def ungated(cfg: dict, model: str) -> list[str]:
    """Ungated tasks available for `model`: tokenized and with answer tokens in the base gate (no AUROC check)."""
    g = base_gates(cfg).get(model, {}).get("tasks", {})
    return [t for t in cfg["extension"]["ungated_tasks"] if t in g and g[t].get("answer_ids")]


def all_layers(cfg: dict, mc) -> list[int]:
    """Every decoder layer of the model when D9 is configured (reference model only), else []."""
    if not (cfg["extension"].get("all_layers") or {}).get("bases") or mc.model_id != ref(cfg)["model"]:
        return []
    return list(range(int(mc.gate["model_info"]["n_layers"])))


def _run_dir(base: Path, out: str | None, resume: bool, dev_tiny: bool) -> Path:
    EXT_RUNS.mkdir(parents=True, exist_ok=True)
    last = EXT_RUNS / f".last_{base.name}"
    if out:
        d = Path(out) if Path(out).is_absolute() else Path.cwd() / out
    elif resume and last.exists():
        d = Path(last.read_text().strip())
    else:
        d = EXT_RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}-extend-{read_json(base / 'manifest.json')['config']['phase']}" \
                       f"{'-devtiny' if dev_tiny else ''}"
    if d.exists() and any(d.rglob("DONE")) and not resume:
        raise SystemExit(f"{d} already has finished stages; pass --resume or choose a new --out")
    d.mkdir(parents=True, exist_ok=True)
    last.write_text(str(d) + "\n")
    (EXT_RUNS / ".last").write_text(str(d) + "\n")
    return d


# ============================================================================= stage: setup

def stage_setup(run) -> dict:
    base = Path(run.cfg["base_run"])
    rd = run.run_dir
    shutil.copy2(base / "inclusion.json", rd / "inclusion.json")
    shutil.copytree(base / "data", rd / "data", dirs_exist_ok=True)
    n = 0
    for m in base_models(run.cfg):
        src, dst = base / "models" / slug(m), rd / "models" / slug(m)
        for sub in ("gate", "data", "prep"):
            (dst / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "gate" / "gate.json", dst / "gate" / "gate.json")
        for f in (src / "data").glob("*.parquet"):
            shutil.copy2(f, dst / "data" / f.name)
            n += 1
        for f in [src / "prep" / "norms.json", src / "prep" / "generic_cont.pt", *(src / "prep").glob("pca_L*.pt")]:
            if f.exists():
                shutil.copy2(f, dst / "prep" / f.name)
                n += 1
    return {"base": str(base), "files_copied": n}


# ============================================================================= stage: layers (D9)

def stage_layers(run) -> dict:
    """Sink thresholds and PCA fits at every layer the base run did not cover (reference model), so D9 can use every
    layer. Same procedures and seeds as the base run (gate_v3._norm_stats; prep_v3._prep_pca on the base's prep
    tasks); each layer is computed on its own, so a layer's result does not depend on which other layers are done."""
    from .gate_v3 import _norm_stats
    from .prep_v3 import _prep_pca

    cfg = run.cfg
    mc = run.mctx(ref(cfg)["model"])
    Ls = all_layers(cfg, mc)
    if not Ls:
        return {"skipped": "D9 not configured"}
    pdir = mc.dir / "prep"
    norms = read_json(pdir / "norms.json")
    miss_n = [L for L in Ls if str(L) not in norms]
    if miss_n:
        norms.update(_norm_stats(mc, miss_n))
        norms = {k: norms[k] for k in sorted(norms, key=int)}
        write_json(pdir / "norms.json", norms)
    miss_p = [L for L in Ls if not (pdir / f"pca_L{L}.pt").exists()]
    tasks = list(read_json(Path(cfg["base_run"]) / "models" / mc.slug / "prep" / "prep_summary.json")["per_task"])
    info = _prep_pca(mc, miss_p, norms, tasks) if miss_p else {}
    rec = {"layers": Ls, "norms_added": miss_n, "pca_added": miss_p, "pca_tasks": tasks, "pca": info}
    write_json(pdir / "layers_ext.json", rec)
    return {"norms_added": len(miss_n), "pca_added": len(miss_p)}


# ============================================================================= stage: new models (D4)

def stage_new_gate(run, mc) -> dict:
    """The frozen v3 gate for a model the base run did not have: tokenization of every split, answer tokens, task gates,
    sink thresholds, SAE quality per file (input scaling measured: config sae_input_norm_measure)."""
    from .gate_v3 import stage_gate

    stage_gate(mc)
    g = read_json(mc.dir / "gate" / "gate.json")
    return {"tasks": {t: {"auroc": v["baseline"]["auroc"], "pass": v["gate"]["pass"]} for t, v in g["tasks"].items()},
            "sae": {L: v.get("used") for L, v in g["sae"].items()}}


def stage_new_prep(run, mc) -> dict:
    """The frozen v3 prep for the reference task (as Qwen's in the base run), every basis incl. MLP neurons, then the
    second SAE width."""
    from .prep_v3 import stage_prep

    rt = run.ref_task
    if not task_ok(run.cfg, run_gates(run), mc.model_id, rt):
        LOG.warning("%s: the reference task %s failed its gate; no D4 cell for this model", mc.model_id, rt)
        return {"included": False}
    out = {"included": True, **stage_prep(mc, [rt], rt)}
    out.update(_add_extra_sae(run, mc, rt))
    return out


def _add_extra_sae(run, mc, task: str) -> dict:
    """Selection statistics for a new model's second SAE width (`sae_x`; Gemma Scope's 16k file) at its reference
    layer, merged into the files stage_prep wrote (stage_prep computes `sae_x` only for the reference model, for D6).
    Same pass and ranking code; the random draw and the discovery subset depend only on (model, task, layer, basis),
    so the result equals what one combined pass would give."""
    from .prep_v3 import _rank_layer, _task_pass, load_orders

    L = mc.layer(float(ref(run.cfg)["depth"]))
    if not mc.sae_included(L, "extra"):
        LOG.info("%s L%d: no second SAE width passed the quality check; no sae_x basis", mc.slug, L)
        return {"sae_x": None}
    B = {L: mc.bases(L, ["sae_x"])}
    tp = _task_pass(mc, task, [L], B, read_json(mc.dir / "prep" / "norms.json"), set())
    y_np = mc.tokenized(task, "discovery").label.to_numpy().astype(int)
    orders, caps, info = _rank_layer(mc, task, L, B[L], tp["acc"][L], tp["cnt_ex"][L], y_np)
    p = mc.dir / "prep" / task / f"L{L}.pt"
    rec = torch.load(p, weights_only=False)
    for k in ("means", "absd", "A_full", "alive", "n_alive"):
        if "sae_x" in info[k]:
            rec[k]["sae_x"] = info[k]["sae_x"]
    rec["l1"].update(info["l1"])
    rec["caps"].update(caps)
    rec["bases"] = list(rec["bases"]) + ["sae_x"]
    torch.save(rec, p)
    allo = {**load_orders(mc, task, L), **orders}
    np.savez(mc.dir / "prep" / task / f"L{L}_orders.npz", **{k.replace("|", "__"): v for k, v in allo.items()})
    return {"sae_x": {"layer": L, "n_alive": info["n_alive"].get("sae_x")}}


# ============================================================================= stage: checks

def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))


def _grad_checks(mc, task: str, L: int, tol: float) -> dict:
    """SiteGradCapture vs GradCapture (residual gradient with the MLP leaf below it) and dS/dm vs the chain rule
    through down_proj, on one small discovery batch."""
    from .engine_v3 import forward_query, query_lists, score_fn

    disc = mc.tokenized(task, "discovery").iloc[:8]
    sf = score_fn(mc, task, disc)
    pkv = mc.prefix(task)
    b = mc.batches(query_lists(disc), "grad")[0]

    def backward(cap):
        try:
            with torch.enable_grad():
                sf(forward_query(mc, pkv, b)[:, -1, :].float(), b.idx)[0].sum().backward()
        finally:
            cap.remove()
    g0 = ST.GradCapture(mc.layers, [L])
    backward(g0)
    store = {}

    def out_hook(module, args, output):
        output.register_hook(lambda g: store.__setitem__("g_out", g))
    g1 = ST.SiteGradCapture(mc.layers, [L], [L])
    h = mc.layers[L].mlp.down_proj.register_forward_hook(out_hook)
    try:
        backward(g1)
    finally:
        h.remove()
    W = mc.layers[L].mlp.down_proj.weight.float()                    # [d, f]: out = m @ W.T, so dS/dm = dS/dout @ W
    chain = store["g_out"].float() @ W
    r1, r2 = _rel(g1.g[L], g0.g[L]), _rel(g1.mg[L], chain)
    return {"resid_grad_rel_diff": r1, "mlp_grad_vs_chain_rule_rel_diff": r2, "tol": tol,
            "pass": bool(r1 <= tol and r2 <= tol)}


def ext_checks(run) -> dict:
    from .engine_v3 import TaskRunner, forward_query, query_masks

    cfg = run.cfg
    ck = cfg["extension"]["checks"]
    tol, ftol = float(cfg["identity_tol"]), float(cfg["fast_path_tol"])
    base = Path(cfg["base_run"])
    bg = run_gates(run)
    r = ref(cfg)
    out = {}
    for m in models_in(cfg):
        mc = run.mctx(m)
        task = run.ref_task
        if not task_ok(cfg, bg, m, task):
            continue
        depth = float(r["depth"]) if any(same(r["depth"], d) for d in mc.depths()) else mc.depths()[0]
        L = mc.layer(depth)
        dev = mc.run.device
        rn = TaskRunner(mc, task, depth)
        rec = {"layer": L}
        rec["fast_path"] = rn.fast_path_check(ftol)
        rec["fast_path"]["pass"] = rec["fast_path"]["enabled"]
        f = mc.d_mlp
        nb = BZ.NeuronBasis(f, dev)
        rng = rng_for(cfg["seed"], m, "ext-checks")
        zeros = {ST.PROMPT: torch.zeros(f)}
        # ---- identity: neurons set to their own value change nothing (fast path from layer L - 1)
        u = np.sort(rng.choice(f, min(f, int(ck["identity_units"])), replace=False))
        o = rn.run(nb, u, "mean", zeros, identity=True)
        d = float(np.abs(o["score"] - rn.clean["score"]).max())
        rec["mlp_identity"] = {"units": int(len(u)), "max_abs_score_change": d, "max_kl9": float(o["kl9"].max()),
                               "tol": tol, "pass": bool(d <= tol and o["kl9"].max() <= 1e-3)}
        # ---- explicit values captured in a separate pass (positions / examples line up)
        b = rn.eval_b[0]
        cap = {}
        hh = mc.layers[L].mlp.down_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("m", a[0].detach()))
        try:
            with torch.inference_mode():
                forward_query(mc, rn.pkv, b)
        finally:
            hh.remove()
        ue = np.sort(rng.choice(f, min(f, int(ck["explicit_units"])), replace=False))
        uet = torch.as_tensor(ue, device=dev)
        pm, pos = query_masks(b)
        table = torch.zeros(int(b.idx.max()) + 1, b.S + 1, len(ue), device=dev)
        Xm = cap["m"].float()[..., uet]
        for i, ex in enumerate(b.idx):
            table[int(ex), pos[i][pm[i]]] = Xm[i][pm[i]]   # real tokens only: pad slots clamp to pos 0 (CUDA write race)
        thr = mc.sink_thr_site(L, "mlp")
        hook = ST.MLPSiteHook(nb.directions(uet), nb.reader(uet), thr, "S1", ST.ExplicitValues(table), L)
        hook.set_batch(torch.as_tensor(b.idx, dtype=torch.long), pm, pos)
        clean_b = rn._forward(b, None, 1, True, fast=False)
        d = float((rn._forward(b, hook, 1, True, fast=False) - clean_b).abs().max())
        rec["mlp_explicit_identity"] = {"units": int(len(ue)), "max_abs_logit_change": d, "tol": tol, "pass": d < tol,
                                        "edited": hook.n_edit}
        # ---- the hook path (fast path from L - 1) vs an independent pre-hook that zeroes the same neurons
        um = torch.as_tensor(np.sort(rng.choice(f, min(f, int(ck["manual_units"])), replace=False)), device=dev)
        hook = ST.MLPSiteHook(nb.directions(um), nb.reader(um), thr, "S1", ST.MeanValues(torch.zeros(len(um))), L)
        hook.set_batch(torch.as_tensor(b.idx, dtype=torch.long), pm, pos)
        via_hook = rn._forward(b, hook, 1, True)

        def manual(module, a):
            x = a[0].clone()
            sel = x[..., um]
            x[..., um] = torch.where(pm.to(x.device).unsqueeze(-1), torch.zeros_like(sel), sel)
            return (x,) + tuple(a[1:])
        hh = mc.layers[L].mlp.down_proj.register_forward_pre_hook(manual)
        try:
            via_manual = rn._forward(b, None, 1, True, fast=False)
        finally:
            hh.remove()
        d = float((via_hook - via_manual).abs().max())
        moved = float((via_manual - clean_b).abs().max())
        rec["mlp_hook_vs_manual"] = {"units": int(len(um)), "max_abs_logit_diff": d, "ablation_effect": moved,
                                     "tol": ftol, "pass": bool(d < ftol)}
        # ---- gradients
        rec["gradients"] = _grad_checks(mc, task, L, float(ck["grad_rel_tol"]))
        # ---- several layers in one pass (reference model, depth-test layers)
        Ls = sorted({mc.layer(x) for x in depths_for(cfg, m)})
        if len(Ls) > 1:
            pb = mc.pooled("mlp", Ls)
            pu = np.concatenate([pb.offsets[j] + rng.choice(pb.parts[j][1].n_units, 16, replace=False)
                                 for j in range(len(Ls))])
            o = rn.run(pb, pu, "mean", {ST.PROMPT: torch.zeros(pb.n_units)}, identity=True)
            d = float(np.abs(o["score"] - rn.clean["score"]).max())
            rec["pooled_identity"] = {"layers": Ls, "units": int(len(pu)), "max_abs_score_change": d, "tol": tol,
                                      "pass": bool(d <= tol)}
            L2 = max(x for x in Ls if x != L)
            pd_ = mc.pooled("dims", Ls)
            j = Ls.index(L2)
            pu = pd_.offsets[j] + np.arange(8)
            o = rn.run(pd_, pu, "mean", {ST.PROMPT: torch.zeros(pd_.n_units)})
            db = BZ.DimsBasis(mc.d_model, dev)
            it = torch.arange(8, device=dev)
            s_man = np.zeros(len(rn.ev), np.float32)
            with torch.inference_mode():
                for bb in rn.eval_b:
                    hk = ST.SiteHook(db.directions(it), db.reader(it), mc.sink_thr(L2), "S1",
                                     ST.MeanValues(torch.zeros(8)))
                    p2, q2 = query_masks(bb)
                    hk.set_batch(torch.as_tensor(bb.idx, dtype=torch.long), p2, q2)
                    x, _ = rn.sf(forward_query(mc, rn.pkv, bb, 1, hk, L2)[:, -1, :].float(), bb.idx)
                    s_man[bb.idx] = x.cpu().numpy()
            d = float(np.abs(o["score"] - s_man).max())
            rec["pooled_vs_direct"] = {"layer": L2, "runner_layer": L, "max_abs_score_diff": d, "tol": ftol * 10,
                                       "pass": bool(d <= ftol * 10)}
        # ---- D9: every layer in one pass (MLP neurons of layer 0 included: no fast path)
        allL = all_layers(cfg, mc)
        if allL:
            worst = {}
            for key in cfg["extension"]["all_layers"]["bases"]:
                pb = mc.pooled(key, allL)
                pu = np.concatenate([pb.offsets[j] + rng.choice(pb.parts[j][1].n_units, 8, replace=False)
                                     for j in range(len(allL))])
                o = rn.run(pb, pu, "mean", {ST.PROMPT: torch.zeros(pb.n_units)}, identity=True)
                worst[key] = float(np.abs(o["score"] - rn.clean["score"]).max())
            rec["all_layers_identity"] = {"layers": len(allL), "max_abs_score_change": worst, "tol": tol,
                                          "pass": bool(max(worst.values()) <= tol)}
        # ---- clean references match the base run
        bc = base / "ablate" / "chunks" / mc.slug / task / f"L{L}" / "clean.npz"
        if bc.exists():
            z = np.load(bc)
            same_ex = bool(np.array_equal(z["eval_pids"], rn.ev.pid.to_numpy().astype(str)))
            d = float(np.abs(z["score"] - rn.clean["score"]).max()) if same_ex else float("inf")
            rec["clean_matches_base"] = {"same_examples": same_ex, "max_abs_score_diff": d,
                                         "tol": float(ck["clean_score_tol"]),
                                         "pass": bool(same_ex and d <= float(ck["clean_score_tol"]))}
        rec["fast_path_extra"] = {str(k): v for k, v in rn.fast_checks.items()}
        out[m] = rec
        del rn
        LOG.info("%s extension checks: %s", mc.slug, {k: v.get("pass") for k, v in rec.items() if isinstance(v, dict)})
    write_json(run.run_dir / "checks" / "checks.json", out)
    bad = [f"{m}:{k}" for m, rec in out.items() for k, v in rec.items() if isinstance(v, dict) and v.get("pass") is False]
    if bad:
        raise HarnessError(f"extension checks failed: {', '.join(bad)} (details: {run.run_dir / 'checks' / 'checks.json'})")
    return {m: True for m in out}


# ============================================================================= stage: prep

def prep_plan(run, mc) -> dict:
    """Per task: bases per layer, pools ({tag, keys, layers}), the layers whose single-layer orderings are saved,
    reservoir layers, and the layer of the readout groups. The reference task's single pass covers the depth-test
    layers (every basis) and, for D9, every other layer (PCA, raw dims, MLP neurons)."""
    cfg = run.cfg
    ext = cfg["extension"]
    r = ref(cfg)
    rt = run.ref_task
    ref_L = mc.layer(float(r["depth"])) if any(same(r["depth"], d) for d in mc.depths()) else mc.layer(mc.depths()[0])
    allb = list(ext["bases_all"])
    plan = {}
    if mc.model_id == r["model"]:
        Ls = sorted({mc.layer(d) for d in depths_for(cfg, mc.model_id)})
        allL = all_layers(cfg, mc)
        d9 = list(ext["all_layers"]["bases"]) if allL else []
        bases = {L: list(allb) for L in Ls}
        for L in allL:
            bases[L] = [k for k in allb if k in set(bases.get(L, [])) | set(d9)]
        pooled = []
        if len(Ls) > 1:
            pooled.append({"tag": "any", "keys": list(ext["any_depth"]["bases"]), "layers": Ls})
        if allL:
            pooled.append({"tag": "all", "keys": d9, "layers": allL})
        plan[rt] = {"bases": bases, "pooled": pooled, "save_layers": Ls, "res_L": {ref_L}, "groups_L": ref_L}
        for t in base_tasks(cfg, mc.model_id):
            if t != rt:
                plan[t] = {"bases": {ref_L: ["mlp"]}, "groups_L": ref_L}
        for t in ungated(cfg, mc.model_id):
            plan[t] = {"bases": {ref_L: allb}, "groups_L": ref_L}
    elif rt in base_tasks(cfg, mc.model_id):
        plan[rt] = {"bases": {ref_L: ["mlp"]}}
    return plan


def _overlap_with_base(cfg: dict, mc, task: str, L: int, orders: dict) -> dict:
    """Top-k overlap of the recomputed residual-basis orderings with the base run's (reproducibility, not a gate)."""
    p = Path(cfg["base_run"]) / "models" / mc.slug / "prep" / task / f"L{L}_orders.npz"
    if not p.exists():
        return {}
    z = np.load(p)
    out = {}
    for k in z.files:
        kk = k.replace("__", "|")
        if kk in orders and "|random|" not in kk:
            a, b = set(z[k][:100].tolist()), set(orders[kk][:100].tolist())
            out[kk] = round(len(a & b) / max(1, len(a | b)), 3)
    return out


def stage_prep_ext(run, mc) -> dict:
    from .prep_v3 import _rank_layer, _task_pass, rank_pooled, save_layer

    norms = read_json(mc.dir / "prep" / "norms.json")
    plan = prep_plan(run, mc)
    summary = {"plan": {t: {"bases": {str(L): v for L, v in p["bases"].items()}, "pooled": p.get("pooled", []),
                            "save_layers": p.get("save_layers")}
                        for t, p in plan.items()}, "tasks": {}, "overlap_with_base_top100": {}}
    for task, pl in plan.items():
        Ls = sorted(pl["bases"])
        B = {L: mc.bases(L, pl["bases"][L]) for L in Ls}
        tp = _task_pass(mc, task, Ls, B, norms, set(pl.get("res_L", set())) & set(Ls))
        y_np = mc.tokenized(task, "discovery").label.to_numpy().astype(int)
        st = summary["tasks"].setdefault(task, {})
        for spec in pl.get("pooled", []):
            po, pc, pinfo, pool = rank_pooled(mc, task, spec["layers"], B, tp["acc"], y_np, spec["keys"], spec["tag"])
            st[spec["tag"]] = save_layer(mc, task, spec["tag"], {k: None for k in pool}, tp, y_np, po, pc, pinfo, False,
                                         pool=pool)
            st[spec["tag"]]["pool"] = pool
        for L in pl.get("save_layers", Ls):
            orders, caps, info = _rank_layer(mc, task, L, B[L], tp["acc"][L], tp["cnt_ex"][L], y_np)
            st[str(L)] = save_layer(mc, task, L, B[L], tp, y_np, orders, caps, info, pl.get("groups_L") == L)
            ov = _overlap_with_base(run.cfg, mc, task, L, orders)
            if ov:
                summary["overlap_with_base_top100"][f"{task}/L{L}"] = ov
        LOG.info("%s/%s: extension selection done at %d layers (pools %s)", mc.slug, task, len(Ls),
                 [(x["tag"], x["keys"], len(x["layers"])) for x in pl.get("pooled", [])])
        del tp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_json(mc.dir / "prep" / "prep_summary_ext.json", summary)
    return {"tasks": list(plan)}


# ============================================================================= stage: ablate

def ext_cells(run, blk: dict) -> list[dict]:
    cfg = run.cfg
    r = ref(cfg)
    M, D = r["model"], float(r["depth"])
    ung = set(cfg["extension"]["ungated_tasks"])
    bg = base_gates(cfg)
    kind = blk["cells"]
    if kind == "new_models":
        g = run_gates(run)
        return [{"model": m, "task": run.ref_task, "depth": D, "strategy": "mean", "kind": "grid", "block": blk["id"],
                 "test": "D4"} for m in new_models(cfg) if task_ok(cfg, g, m, run.ref_task)]
    if kind == "all_layers":
        allL = all_layers(cfg, run.mctx(M))
        return [{"model": M, "task": run.ref_task, "depth": D, "strategy": "mean", "kind": "all_layers", "block": blk["id"],
                 "test": "D9", "pool": "all", "pool_layers": allL}] if allL else []
    if kind == "ungated_tasks":
        return [{"model": M, "task": t, "depth": D, "strategy": "mean", "kind": "grid", "block": blk["id"], "test": "D3"}
                for t in ungated(cfg, M)]
    cells = plan_cells(cfg, blk, run.ref_task, bg)
    return [c for c in cells if c["task"] not in ung]


def stage_ablate_ext(run) -> dict:
    from .ablate_v3 import Ablator
    from .analysis_v3 import results_table

    cfg = run.cfg
    ab = Ablator(run)
    out_dir = run.d("ablate")
    blocks_path = out_dir / "blocks.json"
    state = read_json(blocks_path) if blocks_path.exists() else {"blocks": {}}
    ctl_tasks = base_tasks(cfg, ref(cfg)["model"])
    for blk in cfg["extension"]["blocks"]:
        rec = state["blocks"].setdefault(blk["id"], {})
        if rec.get("status") == "done":
            continue
        cells = ext_cells(run, blk)
        keys = blk.get("keys")
        t0 = time.time()
        LOG.info("[block %s] %d cells, bases %s", blk["id"], len(cells), keys or "all")
        for c in cells:
            if c["kind"] in ("any_depth", "all_layers"):
                ab.pooled_cell(c, keys)
            elif c["kind"] == "controls":
                ab.controls_cell(c, keys=keys, tasks=ctl_tasks)
            else:
                ab.grid_cell(c, keys=keys or list(cfg["extension"]["bases_all"]), anchors=bool(blk.get("anchors")))
        ab.drop_runners()
        rec.update(status="done", seconds=round(time.time() - t0, 1), n_cells=len(cells),
                   cells=[{k: c[k] for k in ("model", "task", "depth", "strategy", "kind")} for c in cells])
        write_json(blocks_path, state)
    write_json(out_dir / "checks.json", ab.checks)
    res = results_table(run.run_dir)
    res.to_parquet(out_dir / "results.parquet", index=False)
    return {"interventions": int(len(res)), "blocks": {k: v.get("status") for k, v in state["blocks"].items()}}


# ============================================================================= driver

def run_extend(base: str, out: str | None = None, resume: bool = False, dev_tiny: bool = False) -> int:
    from .cli_v3 import EXIT_ABORT_MEMORY, EXIT_ACCESS, EXIT_HARNESS, _stage
    from .engine_v3 import RunCtx
    from .memory import MemoryWatchdog, effective_threshold_gb
    from .resources_v3 import ResourceError

    base = Path(base).resolve()
    bm = base / "manifest.json"
    if not bm.exists() or not (base / "ablate" / "DONE").exists():
        print(f"[extend] REFUSED: {base} is not a finished v3 run (needs manifest.json and ablate/DONE)")
        return 2
    man = read_json(bm)
    if bool(man.get("dev_tiny")) != bool(dev_tiny):
        print(f"[extend] REFUSED: base dev_tiny={man.get('dev_tiny')} but this run dev_tiny={dev_tiny}")
        return 2
    cfg = load_ext_config(base)
    setup_logging(None)
    if dev_tiny:
        from .devtiny_v3 import ensure_tiny_models

        ensure_tiny_models()
    else:
        from .prefetch_v3 import AccessError, check_token

        try:
            from .prefetch_v3 import GATED

            check_token(tuple(GATED) + tuple(m for m in new_models(cfg) if m.startswith("google/")))
        except AccessError as e:
            LOG.error("%s", e)
            return EXIT_ACCESS
    rd = _run_dir(base, out, resume, dev_tiny)
    setup_logging(rd / "log.txt")
    LOG.info("=" * 70)
    LOG.info("v3 extension run %s on base %s (dev_tiny=%s, resume=%s)", rd.name, base.name, dev_tiny, resume)
    thr, why = effective_threshold_gb(float(cfg["memory"]["watchdog_min_available_gb"]))
    wd = MemoryWatchdog(thr).start()
    run = RunCtx(cfg, rd, wd)
    update_json(run.manifest_path, {"run_id": rd.name, "phase": "extend", "dev_tiny": dev_tiny, "base_run": str(base),
                                    "base_phase": cfg["base_phase"], "git_commit": git_commit(), "versions": versions(),
                                    "config": cfg, "note": "POST-FREEZE EXTENSION (not preregistered)"})
    t0 = time.time()
    try:
        _stage(run, "setup", rd / "setup", lambda: stage_setup(run), resume)
        _stage(run, "layers", rd / "layers", lambda: stage_layers(run), resume)
        for m in new_models(cfg):
            mc = run.mctx(m)
            _stage(run, f"gate:{mc.slug}", rd / "new" / mc.slug / "gate", lambda mc=mc: stage_new_gate(run, mc), resume)
            _stage(run, f"prep-new:{mc.slug}", rd / "new" / mc.slug / "prep", lambda mc=mc: stage_new_prep(run, mc),
                   resume)
        _stage(run, "checks", rd / "checks", lambda: ext_checks(run), resume)
        for m in base_models(cfg):
            mc = run.mctx(m)
            _stage(run, f"prep:{mc.slug}", rd / "prep" / mc.slug, lambda mc=mc: stage_prep_ext(run, mc), resume)
        _stage(run, "ablate", rd / "ablate", lambda: stage_ablate_ext(run), resume)
        run.unload_all()
        from .post_freeze_ext import stage_analyze_ext

        _stage(run, "analyze", rd / "analyze", lambda: stage_analyze_ext(rd), resume)
    except KeyboardInterrupt:
        if wd.tripped:
            LOG.error("stage aborted by the memory watchdog (%s); rerun with --resume", wd.trip_reason)
            return EXIT_ABORT_MEMORY
        LOG.error("interrupted; finished stages are kept: rerun with --resume")
        return 130
    except ResourceError as e:
        LOG.error("NOT ENOUGH FREE MEMORY: %s", e)
        (rd / "RESOURCE_STOP.txt").write_text(str(e) + "\n")
        return EXIT_ABORT_MEMORY
    except HarnessError as e:
        LOG.error("HARNESS ERROR: %s", e)
        (rd / "HARNESS_ERROR.txt").write_text(str(e) + "\n")
        return EXIT_HARNESS
    finally:
        wd.stop()
    update_json(run.manifest_path, {"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    LOG.info("v3 extension finished in %.1f s: %s (report: %s)", time.time() - t0, rd, rd / "report_v3_extend.md")
    return 0


def results_rows(run_dir: Path) -> pd.DataFrame:
    p = Path(run_dir) / "ablate" / "results.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()
