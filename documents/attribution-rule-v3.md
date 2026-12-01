# The `attrib` selection rule (pilot v3): how it works and how to rebuild it

This note describes the causal-attribution selection rule used in pilot v3, so it can be rebuilt in another
codebase. It covers what the rule computes, how it gets every number from one forward and one backward pass, the
choices that have to match the ablation code, and checks to run on a new build.

## 1. What the rule does, in one paragraph

For each unit (an SAE latent, a PCA component, or a raw residual dimension) at layer L, the rule estimates how
much **mean-ablating that unit alone** would change the task score. It uses a first-order Taylor estimate:
activation change × gradient. The estimate is signed by the example's label, so a negative value means "pushes
the model toward the wrong answer". Units are then ranked from most negative to least, and a budget of k units
takes the first k. This is attribution patching (AtP), adapted to the exact mean-ablation edit used later.

## 2. Definitions

| Symbol | Meaning |
|---|---|
| `x_t ∈ R^d` | residual-stream output of decoder layer L at token t (the forward-hook output of `layers[L]`) |
| `r(x) ∈ R^n` | the basis readout: n unit activations at one token |
| `W ∈ R^{n×d}` | the basis write directions; row `w_i` is unit i's direction |
| `v ∈ R^n` | the mean-ablation value: the mean of `r` over all kept tokens of all discovery examples, both classes pooled |
| `S(x)` | task score at the last token: `log p(pos) − log p(neg)` (equal to the logit difference) |
| `g_t = ∂S/∂x_t` | gradient of S with respect to the layer-L output at token t |
| `y_x ∈ {0,1}` | the example's label. S is oriented so class 1 should have high S and class 0 low S |
| `s_x = 2·y_x − 1` | label sign, +1 or −1 |

The three bases:

| Basis | Readout `r(x)` | Direction `w_i` |
|---|---|---|
| `dims` | `x` | one-hot vector `e_i` |
| `pca` | `(x − μ) Uᵀ` (U rows orthonormal, fitted per layer) | `U[i]` |
| `sae` | `encode(x)` (JumpReLU or TopK; the SAE may divide x by a `norm_factor` internally) | `W_dec[i] · norm_factor` |

## 3. The edit the rule predicts

Mean ablation of a unit set K changes every kept token like this (see `SiteHook._apply` in
[sites.py](../src/pilot/sites.py)):

```
x_t  ←  x_t + Σ_{i∈K} (v_i − r_i(x_t)) · w_i
```

The edit moves the residual along the unit's direction only. For an SAE this means the SAE's reconstruction
error is left untouched: the edit is not "encode, change a latent, decode".

## 4. The formula

Predicted change in S on example x from ablating unit i alone (first-order):

```
c_{x,i} = Σ_t (v_i − r_i(x_t)) · (w_i · g_t)
```

The sum runs over the example's **kept tokens** (section 6). It is a sum, not a mean, so longer prompts count
for more.

Label-signed score, averaged over discovery examples:

```
A_i = mean_x [ s_x · c_{x,i} ]
```

Ranking: sort `A` ascending (stable sort), so the most negative A comes first. In the code, the score is `−A`.
Negative `A_i` means that ablating unit i is predicted to move S toward the wrong class: down on class-1 examples
and up on class-0 examples.

## 5. One pass, no second pass for `v`

`v` is the mean over all discovery tokens, so it is only known after every example has been processed. To avoid a
second backward pass, split `c` into two sums that do not need `v`, accumulate them during the pass, and combine
them at the end:

```
G_{x,i}  = Σ_t (w_i · g_t)
RG_{x,i} = Σ_t r_i(x_t) · (w_i · g_t)
c_{x,i}  = v_i · G_{x,i} − RG_{x,i}
```

During the pass, keep these per basis and per layer:

- `G`, `RG`: `[n_examples, n_units]` float32 (per-example sums)
- `pool`: `[n_units]`, sum of `r` over all kept tokens; `cnt`: number of kept tokens. Then `v = pool / cnt`.
- `rsum`: `[n_examples, n_units]`, used by the readout rules (meandiff, l1probe), which share the same pass.

Projecting the gradient onto the basis is `gw = g @ Wᵀ`: for dims `g` itself, for PCA `g @ Uᵀ`, for SAE
`g @ (W_dec · norm_factor)ᵀ`.

## 6. Which tokens count (must match the ablation exactly)

1. **Query tokens only.** In v3 each prompt is a shared few-shot prefix plus a per-example query. The prefix
   key/value cache is computed once under `no_grad`, so gradients only flow through query tokens. Readouts,
   attribution and ablation all use query tokens only. If your setup has no shared prefix, use every real prompt
   token except the first (BOS/position 0), as v3 does for full prompts.
2. **Padding is excluded** (left-padded batches; mask by real length).
3. **Attention sinks are excluded.** A token whose residual norm at layer L is above `sink_threshold` is skipped
   by the readout statistics, by attribution and by the ablation hook. In v3, `sink_threshold` = 10 × the median
   residual norm at layer L (`sink_norm_multiple: 10`), measured beforehand and stored in `prep/norms.json`.
4. **The same `v`** goes into attribution and into the ablation hook (`prep["means"][basis]["prompt"]`).

If the token set or `v` differs between attribution and ablation, the rule predicts a different edit from the one
that is measured, and the comparison against the readout rules is no longer fair.

## 7. Getting gradients at several layers from one backward pass

`GradCapture` in [sites.py](../src/pilot/sites.py) registers a forward hook on each needed layer:

- **Lowest needed layer:** replace its output with `h.detach().requires_grad_(True)` and register a tensor hook
  to store its gradient. The backward pass stops there, so no work is spent on earlier layers.
- **Higher layers:** keep the graph and register a tensor hook on the output to store its gradient.

Each stored gradient is the total derivative of S with respect to that layer's output, through every later layer.
One backward pass therefore serves every layer, every basis and all three selection rules.

The batch loss is `S(batch).sum()`. Examples in a batch do not interact, so each token's gradient is that
example's own `∂S/∂x_t`. Cast `x` and `g` to float32 before projecting (the model runs in bf16). Freeze the model
parameters (`requires_grad=False`) so the backward pass only builds activation gradients.

## 8. Discovery resamples

The ranking is computed on stratified subsets of the discovery set: for each resample r, draw `round(0.8 × n_c)`
examples per class without replacement, seeded by `(seed, model, task, "discovery-resample-v3", r)`. `A` for that
subset is the signed mean of `c` over the subset's rows, while `v` still comes from all discovery examples. The v3
main config uses one resample (`discovery_resamples: 1`, `discovery_resample_frac: 0.8`). More resamples let you
measure ranking stability (top-k Jaccard).

`A_full`, the signed mean over all discovery examples, is also saved. The analysis uses it as "attribution
accuracy": the Spearman correlation between `Σ_{i∈group} A_full_i` and the damage measured when a random readout
group is ablated (S1).

## 9. Output and how it is used

- A full ordering of the n units, saved as `L{L}_orders.npz` under the key `{basis}|attrib|{r}|-1`. The `-1` slot
  is the random-draw index, which this rule does not use.
- Ablation takes the first k units for each budget k in `[1, 5, 20, 100, 200, 500]` and mean-ablates them
  together. Attribution is computed per unit; the rule assumes their effects add up when ablated as a group.
- The cross-task control ablates task A's top-k `attrib` units while measuring on task B.

## 10. Reference implementation (framework-neutral PyTorch sketch)

```python
import torch

def attrib_pass(model, layers, L, basis, batches, score_fn, keep_mask_fn, sink_thr, n_ex):
    """basis.read(x)->[N,n], basis.W -> [n,d] (directions, incl. any SAE norm_factor).
    batches yield (inputs, ex_idx[B]); keep_mask_fn(inputs)->[B,T] bool (query, non-pad)."""
    n = basis.W.shape[0]
    dev = basis.W.device
    G = torch.zeros(n_ex, n, device=dev)
    RG = torch.zeros(n_ex, n, device=dev)
    pool = torch.zeros(n, device=dev)
    cnt = 0
    for inputs, ex in batches:
        store = {}
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h.detach().requires_grad_(True)            # leaf: backward stops here
            store["x"] = h
            h.register_hook(lambda g: store.__setitem__("g", g))
            return (h, *out[1:]) if isinstance(out, tuple) else h
        hd = layers[L].register_forward_hook(hook)
        try:
            with torch.enable_grad():
                logits = model(**inputs).logits[:, -1, :].float()
                score_fn(logits, ex).sum().backward()      # S = logp(pos) - logp(neg)
        finally:
            hd.remove()
        x, g = store["x"].detach().float(), store["g"].float()
        keep = keep_mask_fn(inputs) & (x.norm(dim=-1) <= sink_thr)
        bi, ti = keep.nonzero(as_tuple=True)
        rows = torch.as_tensor(ex, device=dev)[bi]
        for i in range(0, bi.numel(), 2048):               # chunk for wide SAEs
            xs, gs, rw = x[bi[i:i+2048], ti[i:i+2048]], g[bi[i:i+2048], ti[i:i+2048]], rows[i:i+2048]
            r = basis.read(xs)                             # [N, n]
            gw = gs @ basis.W.T                            # [N, n]  = w_i · g_t
            G.index_add_(0, rw, gw)
            RG.index_add_(0, rw, r * gw)
            pool += r.sum(0)
        cnt += bi.numel()
    v = pool / max(cnt, 1)                                 # mean-ablation value; reuse it in the ablation hook
    C = v.unsqueeze(0) * G - RG                            # [n_ex, n] predicted ΔS per example, per unit
    return C, v

def rank_attrib(C, y, subset=None):
    s = (2.0 * y.float() - 1.0)                            # label sign
    if subset is not None:
        C, s = C[subset], s[subset]
    A = (s.unsqueeze(1) * C).mean(0)
    order = torch.argsort(A, stable=True)                  # most negative first
    return order, A
```

To do several layers in one pass, use the scheme in section 7: detach only at the lowest layer and use tensor
hooks on the higher ones.

## 11. Checks to run on a new build

1. **Finite-difference check.** On a small model and a few examples, ablate one unit with the real ablation hook
   and compare the measured ΔS with `c_{x,i}`. Across units they should agree in sign and correlate strongly.
   Matching gets worse for units with large `|v_i − r_i|`, which is expected for a first-order estimate.
2. **Same edit.** Check that the attribution pass and the ablation hook use the same `W` (including the SAE
   `norm_factor`), the same `v` and the same kept-token mask.
3. **Label sign.** On a cell with a strong effect, the top `attrib` units ablated at k=20 should lower accuracy more
   than random units. If they do less damage than random, the sign of `s_x` or of S is flipped.
4. **Shuffled labels** (v2 control S4a). Recompute `A` with permuted labels from the same `C` (no new backward
   pass). The selected units should do roughly random-level damage.
5. **Attribution accuracy.** Spearman between summed `A_full` over random unit groups and their measured damage
   should be clearly positive.

## 12. Where each piece lives in this repo

| Piece | Location |
|---|---|
| Forward + backward pass, accumulators | `_task_pass` in [prep_v3.py](../src/pilot/prep_v3.py) |
| `c = v·G − RG`, signed mean, resamples, `A_full` | `_rank_layer` in [prep_v3.py](../src/pilot/prep_v3.py) |
| Ranking (stable ascending sort) | `rank_attrib` in [selection.py](../src/pilot/selection.py) |
| Gradient projection onto a basis | `_proj_grad` in [prep_v2.py](../src/pilot/prep_v2.py) |
| Multi-layer gradient capture | `GradCapture` in [sites.py](../src/pilot/sites.py) |
| Task score S | `score_fn` in [engine_v3.py](../src/pilot/engine_v3.py), `truth_scores` in [metrics.py](../src/pilot/metrics.py) |
| Bases (readouts and directions) | [bases.py](../src/pilot/bases.py), SAE `encode`/`directions` in [sae_v3.py](../src/pilot/sae_v3.py) |
| The ablation edit being predicted | `SiteHook._apply` in [sites.py](../src/pilot/sites.py) |
| Config values | [config/v3.yaml](../config/v3.yaml): `sink_norm_multiple`, `cell.discovery_resamples`, `discovery_resample_frac`, `cell.budgets`, `batching.grad_batch_tokens` |
