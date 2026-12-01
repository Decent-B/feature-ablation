"""Figures for the plain-language v3 report (runs/v3/pilot-v3-report.md). Reads analyze/methods.json and
analyze/tests.json only; nothing is recomputed.

Encoding, the same in every figure: colour = selection rule (palette slots 1-3, validated all-pairs);
marker shape / line style = basis; value labels or a table beside every chart (aqua is below 3:1 contrast).

Usage: .venv/bin/python -m pilot.plot_v3_report <confirm run dir> <output dir>
Writes overview.png, d1_basis.png ... d6_sae_width.png, and d7_strategy.png when post_freeze_d7 has run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .plots import DIVERGING, GRID, INK, INK2, RULE_COLOR, SURFACE  # noqa: E402

RULES = ("meandiff", "l1probe", "attrib")
BASES = ("sae", "pca", "dims")
RULE_NAME = {"meandiff": "mean difference", "l1probe": "L1 probe", "attrib": "attribution"}
BASIS_NAME = {"sae": "SAE", "pca": "PCA", "dims": "raw dims"}
MARK = {"sae": "o", "pca": "s", "dims": "^"}
LINE = {"sae": "-", "pca": "--", "dims": ":"}
YLAB = "Ē: damage beyond random\n(AUROC drop)"

REF = ("gemma-2-2b", "truth", 13, "mean")
DEPTHS = [(25, 7), (40, 10), (50, 13), (60, 16), (75, 20)]


# ----------------------------------------------------------------------------- helpers

def _load(run_dir: Path):
    rows = json.loads((run_dir / "analyze" / "methods.json").read_text())
    tests = json.loads((run_dir / "analyze" / "tests.json").read_text())["tests"]
    idx = {(r["model"].split("/")[-1], r["task"], r["layer"], r["strategy"], r["basis"], r["rule"]): r for r in rows}
    return idx, tests


def _style(ax):
    ax.set_facecolor(SURFACE)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK2, lw=0.8)


def _fig(ncols, w, h, sharey=True):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), sharey=sharey, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes[0]:
        _style(ax)
    return fig, axes[0]


def _title(fig, text, sub):
    fig.suptitle(text, fontsize=11, color=INK, x=0.01, ha="left", y=0.995, fontweight="bold")
    fig.text(0.01, 0.925, sub, fontsize=8.5, color=INK2, ha="left")


def _bars(ax, xs, recs, colors, hatch=None, fill=True, width=0.6):
    """Bars with CI whiskers and value labels; 2px surface gap between neighbours."""
    for x, rec, col in zip(xs, recs, colors):
        v, (lo, hi) = rec["E_bar"], rec["ci"]
        ax.bar(x, v, width=width, color=col if fill else SURFACE, edgecolor=col, linewidth=0 if fill else 1.6,
               hatch=hatch, zorder=2)
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK2, elinewidth=1, capsize=0, zorder=3)
        top = hi if v >= 0 else lo
        ax.text(x, top + (0.008 if v >= 0 else -0.008), f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=8, color=INK)


def _bracket(ax, x1, x2, y, text, h=0.012):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=INK2, lw=0.9)
    ax.text((x1 + x2) / 2, y + h + 0.004, text, ha="center", va="bottom", fontsize=7.5, color=INK)


def _top(recs):
    return max(r["ci"][1] for r in recs)


# ----------------------------------------------------------------------------- overview (all settings)

OV_COLS = [("Reference", *REF), ("Depth\n25%", "gemma-2-2b", "truth", 7, "mean"),
           ("Depth\n40%", "gemma-2-2b", "truth", 10, "mean"), ("Depth\n60%", "gemma-2-2b", "truth", 16, "mean"),
           ("Depth\n75%", "gemma-2-2b", "truth", 20, "mean"), ("Task\nsentiment", "gemma-2-2b", "sentiment", 13, "mean"),
           ("Task\nIOI", "gemma-2-2b", "ioi", 13, "mean"), ("Model\nQwen", "Qwen3-1.7B-Base", "truth", 14, "mean"),
           ("Resample\nablation", "gemma-2-2b", "truth", 13, "resample")]


def overview(idx, out: Path):
    rows = [(b, r) for r in ("attrib", "meandiff", "l1probe") for b in BASES]
    E = np.full((len(rows), len(OV_COLS)), np.nan)
    C = np.full_like(E, np.nan)
    for j, (_, m, t, L, s) in enumerate(OV_COLS):
        for i, (b, r) in enumerate(rows):
            rec = idx.get((m, t, L, s, b, r))
            if rec:
                E[i, j], C[i, j] = rec["E_bar"], rec["mean_cost"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"wspace": 0.35})
    fig.patch.set_facecolor(SURFACE)
    lim = np.nanmax(np.abs(E))
    panels = [(axes[0], E, dict(cmap=DIVERGING, vmin=-lim, vmax=lim), "{:.2f}",
               "Damage beyond random (Ē, AUROC drop). Higher = the picked units matter more"),
              (axes[1], C, dict(cmap="Blues", norm=LogNorm(vmin=max(np.nanmin(C), 1e-4), vmax=np.nanmax(C))), "{:.3f}",
               "Collateral cost (mean KL on ordinary text, nats). Higher = more side damage")]
    for ax, M, kw, fmt, title in panels:
        im = ax.imshow(M, aspect="auto", **kw)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    bold = ax is axes[0] and i == int(np.nanargmax(E[:, j]))
                    ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7.5, color=INK,
                            fontweight="bold" if bold else "normal")
        ax.set_xticks(range(len(OV_COLS)), [c[0] for c in OV_COLS], fontsize=7.5, color=INK2)
        ax.set_yticks(range(len(rows)), [f"{BASIS_NAME[b]} + {RULE_NAME[r]}" for b, r in rows], fontsize=8, color=INK2)
        for y in (2.5, 5.5):
            ax.axhline(y, color=SURFACE, lw=3)
        ax.axvline(0.5, color=SURFACE, lw=3)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cb.ax.tick_params(labelsize=7, colors=INK2)
    fig.suptitle("Every method in every setting (bold = best method in that column)", fontsize=11, color=INK, x=0.01,
                 ha="left")
    fig.savefig(out, dpi=130, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- D1 and D2 (reference setting)

def _diff_label(c):
    return f"{c['point']:+.2f}" + (" ✓" if c["reliable"] else "")


def d1(idx, tests, out: Path):
    comps = tests["D1"]["comparisons"]
    fig, axes = _fig(3, 10, 3.9)
    for ax, r in zip(axes, RULES):
        recs = [idx[REF + (b, r)] for b in BASES]
        _bars(ax, range(3), recs, [RULE_COLOR[r]] * 3)
        y = _top(recs) + 0.035
        for c in [c for c in comps if c["fixed"] == r and c["reliable"]]:
            _bracket(ax, BASES.index(c["x"]), BASES.index(c["y"]), y, _diff_label(c))
            y += 0.04
        ax.set_xticks(range(3), [BASIS_NAME[b] for b in BASES], fontsize=8.5, color=INK)
        ax.set_title(f"rule: {RULE_NAME[r]}", fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel(YLAB, fontsize=8.5, color=INK2)
    axes[0].set_ylim(-0.07, 0.42)
    _title(fig, "D1 · Basis: same rule, different basis",
           "Gemma 2 2B, truth, 50% depth, mean ablation. Bars: Ē with 95% CI. Brackets: reliable differences (≥ 0.05, CI excludes 0).")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def d2(idx, tests, out: Path):
    comps = tests["D2"]["comparisons"]
    fig, axes = _fig(3, 10, 4.1)
    for ax, b in zip(axes, BASES):
        recs = [idx[REF + (b, r)] for r in RULES]
        _bars(ax, range(3), recs, [RULE_COLOR[r] for r in RULES])
        y = _top(recs) + 0.05
        for c in sorted([c for c in comps if c["fixed"] == b and c["reliable"]], key=lambda c: abs(RULES.index(c["x"]) - 2)):
            _bracket(ax, RULES.index(c["x"]), RULES.index(c["y"]), y, f"{-c['point']:+.2f} ✓")
            y += 0.045
        ax.set_xticks(range(3), [RULE_NAME[r] for r in RULES], fontsize=8.5, color=INK)
        ax.set_title(f"basis: {BASIS_NAME[b]}", fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel(YLAB, fontsize=8.5, color=INK2)
    axes[0].set_ylim(-0.07, 0.5)
    _title(fig, "D2 · Selection rule: same basis, different rule",
           "Gemma 2 2B, truth, 50% depth, mean ablation. Brackets: attribution's lead over each readout rule (all reliable).")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- D3-D5 (the 9 methods across levels)

def _legend(fig, extra=None):
    hs = [Patch(color=RULE_COLOR[r], label=RULE_NAME[r]) for r in RULES]
    hs += [Line2D([], [], ls=LINE[b], marker=MARK[b], color=INK2, ms=6, label=BASIS_NAME[b]) for b in BASES]
    hs += extra or []
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), fontsize=8, frameon=False, labelcolor=INK,
               bbox_to_anchor=(0.5, -0.01))


def d3(idx, tests, out: Path):
    tasks = [("truth", "truth"), ("sentiment", "sentiment"), ("ioi", "IOI")]
    fig, axes = _fig(1, 10, 4.4)
    ax = axes[0]
    for ti, (t, _) in enumerate(tasks):
        for ri, r in enumerate(RULES):
            for bi, b in enumerate(BASES):
                rec = idx[("gemma-2-2b", t, 13, "mean", b, r)]
                x = ti + (ri * 3 + bi - 4) * 0.075
                v, (lo, hi) = rec["E_bar"], rec["ci"]
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt=MARK[b], color=RULE_COLOR[r], ms=7, elinewidth=1,
                            markeredgecolor=SURFACE, markeredgewidth=1, capsize=0, zorder=3)
                if r == "attrib":
                    ax.text(x + 0.03, v, f"{v:.2f}", fontsize=7.5, color=INK, va="center")
    ax.set_xticks(range(3), [n for _, n in tasks], fontsize=9, color=INK)
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylabel(YLAB, fontsize=8.5, color=INK2)
    _title(fig, "D3 · Task: does the best method change between tasks?",
           "Gemma 2 2B, 50% depth, mean ablation. Each point is one method (Ē with 95% CI); values shown for attribution.")
    _legend(fig)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def d4(idx, tests, out: Path):
    models = [("gemma-2-2b", 13, "Gemma 2 2B"), ("Qwen3-1.7B-Base", 14, "Qwen3-1.7B-Base")]
    fig, axes = _fig(1, 8, 4.6)
    ax = axes[0]
    for r in RULES:
        for b in BASES:
            recs = [idx[(m, "truth", L, "mean", b, r)] for m, L, _ in models]
            ys = [x["E_bar"] for x in recs]
            ax.plot([0, 1], ys, ls=LINE[b], color=RULE_COLOR[r], lw=2, marker=MARK[b], ms=7, markeredgecolor=SURFACE,
                    markeredgewidth=1, zorder=3)
            for xi, x in enumerate(recs):
                ax.errorbar(xi, x["E_bar"], yerr=[[x["E_bar"] - x["ci"][0]], [x["ci"][1] - x["E_bar"]]], fmt="none",
                            ecolor=RULE_COLOR[r], elinewidth=1, alpha=0.8, zorder=2)
            if r == "attrib":
                for xi, v, ha, dx in ((0, ys[0], "right", -0.04), (1, ys[1], "left", 0.04)):
                    ax.text(xi + dx, v, f"{BASIS_NAME[b]} + attribution  {v:.2f}" if xi == 1 else f"{v:.2f}",
                            fontsize=7.5, color=INK, ha=ha, va="center")
    ax.text(1.04, -0.025, "readout rules (6 methods)", fontsize=7.5, color=INK2, ha="left", va="center")
    ax.set_xticks([0, 1], [n for *_, n in models], fontsize=9, color=INK)
    ax.set_xlim(-0.3, 1.75)
    ax.set_ylabel(YLAB, fontsize=8.5, color=INK2)
    _title(fig, "D4 · Model: does the best method change between models?",
           "Truth task, 50% depth, mean ablation. A reversal would show as two lines crossing, each gap ≥ 0.05.")
    _legend(fig)
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def d5(idx, tests, out: Path):
    focus = {("dims", "attrib"), ("sae", "meandiff")}
    xs = [d for d, _ in DEPTHS]
    fig, axes = _fig(1, 9.5, 4.6)
    ax = axes[0]
    for r in RULES:
        for b in BASES:
            recs = [idx[("gemma-2-2b", "truth", L, "mean", b, r)] for _, L in DEPTHS]
            ys = np.array([x["E_bar"] for x in recs])
            on = (b, r) in focus
            ax.plot(xs, ys, ls=LINE[b], color=RULE_COLOR[r], lw=2.4 if on else 1.3, marker=MARK[b], ms=7 if on else 5,
                    alpha=1 if on else 0.3, markeredgecolor=SURFACE, markeredgewidth=1, zorder=4 if on else 2)
            if on:
                lo = [x["ci"][0] for x in recs]
                hi = [x["ci"][1] for x in recs]
                ax.fill_between(xs, lo, hi, color=RULE_COLOR[r], alpha=0.15, lw=0, zorder=1)
                ax.text(76.5, ys[-1], f"{BASIS_NAME[b]} + {RULE_NAME[r]}  {ys[-1]:.2f}", fontsize=8, color=INK,
                        va="center")
    ax.axvline(50, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(50.5, 0.37, "reference", fontsize=7.5, color=INK2)
    ax.axvspan(71, 79, color=INK2, alpha=0.06, lw=0)
    ax.text(75, 0.37, "the reversal", fontsize=7.5, color=INK, ha="center")
    ax.set_xticks(xs, [f"{d}%" for d in xs], fontsize=9, color=INK)
    ax.set_xlim(22, 92)
    ax.set_ylim(-0.06, 0.4)
    ax.set_xlabel("depth (how far through the model)", fontsize=8.5, color=INK2)
    ax.set_ylabel(YLAB, fontsize=8.5, color=INK2)
    _title(fig, "D5 · Depth: does the best method change between layers?",
           "Gemma 2 2B, truth, mean ablation. Highlighted: the only pair that reverses (bands: 95% CI). Other methods faded.")
    _legend(fig)
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- D6 (SAE width)

def d6(idx, tests, out: Path):
    comps = {c["fixed"]: c for c in tests["D6"]["comparisons"]}
    fig, axes = _fig(1, 7.5, 4.2)
    ax = axes[0]
    for i, r in enumerate(RULES):
        big, small = idx[REF + ("sae", r)], idx[REF + ("sae_x", r)]
        _bars(ax, [i - 0.2], [big], [RULE_COLOR[r]], width=0.38)
        _bars(ax, [i + 0.2], [small], [RULE_COLOR[r]], fill=False, hatch="///", width=0.38)
        _bracket(ax, i - 0.2, i + 0.2, max(_top([big, small]), 0.0) + 0.035, _diff_label(comps[r]))
    ax.set_xticks(range(3), [RULE_NAME[r] for r in RULES], fontsize=9, color=INK)
    ax.set_ylim(-0.07, 0.36)
    ax.set_ylabel(YLAB, fontsize=8.5, color=INK2)
    hs = [Patch(facecolor=INK2, edgecolor=INK2, label="65k features (main SAE)"),
          Patch(facecolor=SURFACE, edgecolor=INK2, hatch="///", label="16k features")]
    fig.legend(handles=hs, loc="lower center", ncol=2, fontsize=8, frameon=False, labelcolor=INK)
    _title(fig, "D6 · SAE size: 65k vs 16k features, same layer",
           "Gemma 2 2B, truth, 50% depth, SAE basis. Brackets: 65k minus 16k (all reliable).")
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- D7 (ablation strategy, post-freeze)

def d7(idx, d7res, out: Path):
    """Mean vs resample ablation per method, reference cell. d7res: analyze/post_freeze/d7_strategy.json."""
    comps = {c["fixed"]: c for c in d7res["D7_difference"]["comparisons"]}
    rs = ("gemma-2-2b", "truth", 13, "resample")
    fig, axes = _fig(3, 11, 4.3)
    for ax, b in zip(axes, BASES):
        for i, r in enumerate(RULES):
            m, z = idx[REF + (b, r)], idx[rs + (b, r)]
            _bars(ax, [i - 0.2], [m], [RULE_COLOR[r]], width=0.38)
            _bars(ax, [i + 0.2], [z], [RULE_COLOR[r]], fill=False, hatch="///", width=0.38)
            c = comps[f"{b}/{r}"]
            if c["reliable"]:
                _bracket(ax, i - 0.2, i + 0.2, max(_top([m, z]), 0.0) + 0.04, _diff_label(c))
        ax.set_xticks(range(3), [RULE_NAME[r] for r in RULES], fontsize=8.5, color=INK)
        ax.set_title(f"basis: {BASIS_NAME[b]}", fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel(YLAB, fontsize=8.5, color=INK2)
    axes[0].set_ylim(-0.07, 0.44)
    hs = [Patch(facecolor=INK2, edgecolor=INK2, label="mean ablation (main)"),
          Patch(facecolor=SURFACE, edgecolor=INK2, hatch="///", label="resample ablation")]
    fig.legend(handles=hs, loc="lower center", ncol=2, fontsize=8, frameon=False, labelcolor=INK)
    _title(fig, "D7 · Ablation strategy: mean vs resample (added after the run)",
           "Gemma 2 2B, truth, 50% depth. Brackets: mean minus resample, shown where reliable (≥ 0.05, CI excludes 0).")
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main(run_dir: Path, out_dir: Path) -> None:
    idx, tests = _load(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overview(idx, out_dir / "overview.png")
    d1(idx, tests, out_dir / "d1_basis.png")
    d2(idx, tests, out_dir / "d2_rule.png")
    d3(idx, tests, out_dir / "d3_task.png")
    d4(idx, tests, out_dir / "d4_model.png")
    d5(idx, tests, out_dir / "d5_depth.png")
    d6(idx, tests, out_dir / "d6_sae_width.png")
    p7 = run_dir / "analyze" / "post_freeze" / "d7_strategy.json"
    if p7.exists():                                   # written by pilot.post_freeze_d7
        d7(idx, json.loads(p7.read_text()), out_dir / "d7_strategy.png")
    print(f"figures -> {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
