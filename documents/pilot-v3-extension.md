# Pilot v3 extension: MLP neurons, units from any depth or layer, a third model, D3 without the entry check

Status: **post-freeze, exploratory.** Written on 1 December 2026, before any real result of the extension exists.
It never changes the v3 verdict (PARTIALLY SUPPORTED). It uses the frozen analysis code and thresholds unchanged.

## 1. What it adds

| Addition | What it asks | Tests |
|---|---|---|
| **MLP neurons** as a fourth basis | Does a fourth idea of "a unit" change the answers of D1–D7? | D1–D5, D7 with four bases |
| **D8 · any depth** | If units may come from any of the five depth-test layers, does the damage, or the best method, change? | D8 (new) |
| **D9 · any layer** | The same with every layer of the model (PCA, raw dims, MLP neurons). | D9 (new) |
| **Gemma-2-9B** as a third model | Does the best method change between three models? Between two sizes of the same model family? | D4 with three models |
| **D3 without the entry check** | Answerability and toxicity were dropped because Gemma scored AUROC 0.72 and 0.76 (the check asked for 0.85). Do they change D3? | D3 with five tasks |

Everything runs on top of the finished confirmatory run, which is never edited. Only the new cells are computed;
the analysis reads both runs together.

## 2. MLP neurons

- **The unit.** One neuron of a decoder layer's MLP: one input of `down_proj`, that is `act(gate_proj(x)) * up_proj(x)`.
  Gemma 2 2B has 9,216 per layer, Gemma 2 9B 14,336, Qwen3-1.7B-Base 6,144.
- **Where it is switched off.** At the neuron itself, before `down_proj` (a hook on its input). This matters for
  Gemma 2, which normalises the MLP output before adding it back. Editing the residual stream along `down_proj`
  columns, as v1 did, would not equal switching the neuron off.
- **Layer.** "MLP neurons at depth L" are the neurons inside decoder layer L, whose output is the residual state
  the other bases use at L.
- **Selection rules: unchanged.** The readout is the neuron's value (mean over the question tokens). Attribution uses
  the gradient at the neuron (dS/dm). The L1 probe sees all neurons (the 8,192 prefilter stays an SAE-only rule).
  Random picks are uniform over all neurons.
- **Mean and resample ablation** as for every basis. Resample values come from the same reservoir tokens as the
  residual bases.
- **Sink rule.** A token is never edited when the residual stream entering layer L is an attention sink (norm above
  10× the median of layer L − 1). As in v3, no question token is a sink in practice.

## 3. D8 · units from any depth

- **Settings:** D5's (Gemma 2 2B, truth, mean ablation, budgets 1–500, Ē), with all four bases.
- **The pool:** for each basis, the units of all five depth-test layers (7, 10, 13, 16, 20) together: 5 × 2,304 raw
  dims, 5 × 2,304 PCA axes (each layer's own PCA), 5 × 65,536 SAE latents (each layer's own SAE), 5 × 9,216 neurons.
- **Picking:** every rule ranks the whole pool. |d| and attribution are on the same scale at every layer; the L1
  probe sees the concatenated standardised readouts (SAE: prefiltered to 8,192 latents by |d|, as in v3).
  The random baseline draws from the whole pool (SAE: latents active on ≥ 1% of tokens at their own layer).
- **Switching off:** the picked units are switched off at their own layers, all in one forward pass.
- **Rules (frozen δ, α, bootstrap):**
  - *D8 holds* if, for at least one of the 12 methods, Ē(any depth) − Ē(50% depth) is reliable (|difference| ≥ 0.05,
    95% CI excludes 0, survives the BH correction within the 12).
  - *Reversal:* a method pair whose order reverses reliably between any depth and 50% depth.
  - *Descriptive only:* reversal against each other depth; any depth against each method's best single depth (the
    best depth is chosen on the same data, which favours it); how many picked units come from each layer.

## 4. D9 · units from any layer

- **Settings:** as D8, but the pool is **every layer** of Gemma 2 2B (layers 0–25) and the bases are PCA, raw dims and
  MLP neurons (9 methods). Pools: 26 × 2,304 = 59,904 raw dims, 59,904 PCA axes, 26 × 9,216 = 239,616 neurons.
- **Why no SAE:** as asked. Also, the v3 run checked SAE quality only at the five depth-test layers, and 21 more
  65k SAEs would be about 25 GB more to download, check and hold in memory.
- **What the base run lacks, computed the v3 way:** sink thresholds and a PCA fit at the 21 layers outside the depth
  test. The same code, prompts and per-layer seeds as v3, so each new layer gets what v3 would have computed for it.
- **Picking and switching off:** as D8 (the L1 probe sees all 59,904 or 239,616 standardised readouts, no prefilter).
- **Rules:** *D9 holds* if, for at least one of the 9 methods, Ē(all layers) − Ē(50% depth) is reliable. Also
  reported: Ē(all layers) − Ē(the five depth-test layers, D8) per method (does going beyond five layers matter?),
  reversals against 50% depth and against D8, the best single depth, and which layers the picked units come from.

## 5. D4 with Gemma-2-9B

- **The model:** `google/gemma-2-9b` (base; gated like Gemma 2B: accept its license on huggingface.co with the
  account behind `HF_TOKEN`). 42 layers; 50% depth is layer 21. Tokenizer identical to Gemma 2B, so the v3 data and
  prompts carry over unchanged.
- **The SAEs:** Gemma Scope 9B, residual stream, layer 21. It comes in **16k and 131k** widths only (no 65k).
  - The main SAE basis is the **131,072-feature SAE**, the closest counterpart of Gemma 2B's 65,536.
  - The **16,384-feature SAE also runs**, as a second SAE basis (`sae_x`), exactly as Gemma 2B's 16k file did for D6.
    It is also the fallback if the 131k file fails the quality check (then there is no second width).
  - L0 closest to 100, as in v3. The input scaling is measured (raw vs rescaled, higher FVE kept), as the v3 smoke test
    did for the other SAEs.
- **Steps:** the frozen v3 per-model code, unchanged: entry check on every task, sink thresholds, SAE quality check
  (FVE ≥ 0.70, loss increase ≤ 10%), then selection on truth with all four bases. One extra selection pass adds the
  16k SAE (the frozen code computes the second width only for Gemma 2B). If truth fails its entry check, the model gets
  no D4 cell (and the report says so). The D4 cell: truth, 50% depth, the four bases plus the 16k SAE, anchors.
- **Reported:** D4 over all three models (the extension's D4), and also: the frozen pair with MLP; all three models
  with the frozen three bases; SAE only; bases native to each model (PCA, raw dims, MLP); **Gemma 2B vs 9B** (same
  family, tokenizer and SAE release); and **Gemma 2B vs 9B with both models' 16k SAE** in place of their main SAEs.
  The last one matches everything except model size: same task, prompts, depth, rules, budgets, SAE release and SAE
  width. It is the cleanest test of model size.
- **D6 on 9B:** with both widths in its cell, the SAE-width test (131k vs 16k under each rule) also runs on 9B.
- **D1 and D2 on the other models, for free:** each D4 cell has the reference cell's design (one setting, every
  basis × rule plus random, the same budgets), so D1 (basis) and D2 (rule) are also computed inside the Gemma-2-9B
  and Qwen cells, from the same interventions. Same rules as the frozen D1 and D2 (18 and 12 comparisons with MLP).
  D6 (SAE width) and D7 (resample) stay Gemma-2B-only: the other cells have one SAE width and mean ablation.
- **Caveat: in the SAE basis, "model" also means "SAE".** Each model's main SAE has a different width (65k, 131k; Qwen
  32k) and, for Qwen, a different release and training method. D6 showed that width alone moves Ē reliably. So if an
  SAE method ranks differently on two models, the SAE may be the cause, not the model. Two versions of D4 remove this:
  - *native bases* (PCA, raw dims, MLP neurons): units the model itself defines, with no separately trained
    dictionary, so nothing about the unit was chosen differently per model;
  - *16k SAEs* (Gemma 2B vs 9B only): the SAE basis is kept, but with the same width and release on both models.
  What remains different in the native version is the number of units per layer (2,304 vs 3,584 raw dims; 9,216 vs
  14,336 neurons), so the fixed budgets (1–500 units) are a slightly smaller share of 9B's units.

## 6. D3 without the entry check

Answerability and toxicity run at Gemma's reference depth (layer 13) with every basis, the anchors and the same
budgets as the other tasks, on the confirmatory run's data and prompts. Two caveats go with every result:

- The clean model separates the classes poorly (AUROC 0.72 and 0.76), so the possible damage is smaller.
- This looks like a real limit of these small base models, not a data bug. Two checks of toxicity on Qwen (which
  scores the same 0.76) ruled out the obvious causes: comments where raters barely agreed are not the problem
  (clear-cut toxic comments score 0.76 too), and a prefix with typical-length, clear-cut examples does not help
  (0.755). The tasks run as they are.

D3 is reported three ways: four bases × five tasks (the extension's D3), three bases × five tasks (what the frozen D3
would have been without the entry check), and four bases × the three frozen tasks.

## 7. What runs

| Block | Cells | Bases | Interventions |
|---|---|---|---|
| X1 | reference (Gemma 2B, truth, 50%) | MLP | 24 |
| X2 | D8: any depth (Gemma 2B, truth, 5 layers pooled) | all four | 96 |
| X3 | D9: any layer (Gemma 2B, truth, 26 layers pooled) | PCA, raw dims, MLP | 72 |
| X4 | D4: Gemma-2-9B (truth, 50%) | all four + 16k SAE + anchors | 124 |
| X5 | D3: answerability, toxicity (Gemma 2B, 50%) | all four + anchors | 200 |
| X6 | sentiment, IOI (Gemma 2B, 50%) | MLP | 48 |
| X7 | depths 25%, 40%, 60%, 75% (Gemma 2B, truth) | MLP | 96 |
| X8 | Qwen (truth, 50%) | MLP | 24 |
| X9 | resample ablation (Gemma 2B, truth, 50%) | MLP | 24 |
| X10 | controls: cross-task and readout groups (truth, sentiment, IOI) | MLP | 78 |
| | | **Total** | **786** |

**Machinery checks**, before any result (any failure stops the run), on every model: neurons set to their own value
change nothing; neurons set to values captured in a separate pass change nothing; the hook path equals an independent
hook that zeroes the same neurons; the gradient capture matches the frozen one and the chain rule through
`down_proj`. On Gemma 2B also: edits at several layers in one pass change nothing when they should and equal a direct
edit at the same layer; units at all 26 layers (MLP neurons of layer 0 included) change nothing when set to their own
value; clean scores equal the confirmatory run's. Every new fast-path start layer is checked against the full
forward pass first.

## 8. Running time (GB10)

Based on the confirmatory run's measured time per intervention. On Gemma 2B truth it falls with the layer: 2.08 s
from layer 7, 1.61 s from layer 13, 1.03 s from layer 20, about 0.63 s plus 0.08 s per layer run after the edit. A
D9 edit can touch layer 0, so the whole model runs: about 2.8 s. Answerability and toxicity were never ablated in v3:
their times are scaled from the measured tasks by prompt length (it predicts the plan's own estimates closely).
Gemma-2-9B is scaled by its per-layer size (2.5× Gemma 2B's).

| Part | Interventions | Seconds each | Time |
|---|---|---|---|
| X1 MLP, reference | 24 | 1.7 | 1 min |
| X2 D8 any depth | 96 | ~2.1 | 4 min |
| X3 D9 any layer | 72 | ~2.9, + new fast-path caches | 5 min |
| X4 Gemma-2-9B | 124 | ~5 (estimate) | 11 min |
| X5 answerability, toxicity | 200 | ~10.5 / ~7.5 (estimate) | 30 min |
| X6–X10 the rest (MLP) | 270 | 1.1–2.6 | 8 min |
| **Ablation** (+7% overhead, as measured in v3) | **786** | | **~63 min** |
| D9 thresholds and 21 PCA fits | | | 3 min |
| Gemma-2-9B entry and SAE checks; its selection (incl. the 16k SAE pass) | | | 8 min |
| Machinery checks (three models) | | | 3 min |
| Selection for Gemma 2B and Qwen (incl. the 26-layer pass and the L1 probe over 239,616 neurons) | | | 5 min |
| Analysis | | | 2 min |
| **Full extension (step 2)** | | | **~1 h 25 min** |

Before that, step 1 (the smoke extension: real models, 16 examples per split) takes about 10–15 minutes, plus the
one-time download of Gemma-2-9B (~18.5 GB) and its two SAE files (~4.3 GB): 5–10 minutes at 50–100 MB/s.
**End to end: about 1 h 50 min to 2 h.** Of the new parts, D9 adds about 10 minutes and Gemma-2-9B about
25 minutes plus the download (its 16k SAE: about 3 of those). Answerability and toxicity are the slowest part (long prompts). Peak memory is about
50 GB (three models loaded, nine SAEs), within the 100 GB cap.

## 9. How to run, and outputs

```
export HF_TOKEN=hf_...             # with the Gemma 2B and Gemma 2 9B licenses accepted on huggingface.co
bash run_v3_extend.sh              # smoke extension, then the full extension, in the background
bash run_v3_extend.sh --smoke-only # only check that everything works
bash run_v3_extend.sh --status
```

| File (in `runs/v3/extend/<id>/`) | Contents |
|---|---|
| `report_v3_extend.md` | Every test and table above |
| `analyze/ext_tests.json`, `analyze/ext_methods.json` | All comparisons; Ē, CI and cost per method and setting |
| `checks/checks.json` | The machinery checks |
| `models/gemma-2-9b/gate/gate.json` | Gemma-2-9B's entry checks and SAE quality |
| `ablate/chunks/...` | The new interventions (D8 under `Lany/`, D9 under `Lall/`) |

Code: `src/pilot/extend_v3.py` (stages), `src/pilot/post_freeze_ext.py` (analysis and report),
`config/v3_extend.yaml` (blocks, the new model, checks). Engine support for MLP neurons and edits at several layers is
in `bases.py`, `sites.py`, `engine_v3.py`, `prep_v3.py` and `ablate_v3.py`; the frozen pipeline's results are
unchanged (checked by rerunning the v3 dev-tiny smoke run with the old and new code).
