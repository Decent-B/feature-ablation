"""v3 extension unit tests: the pooled basis, the MLP-neuron site hook (identity, equals an independent zeroing hook,
sink rule on the layer input), edits at several layers in one pass, and the gradient capture at the MLP site
(matches GradCapture, the chain rule through down_proj and a finite difference)."""

import numpy as np
import torch

from pilot import bases as BZ
from pilot import models as M
from pilot import sites as ST

TOKS = [[5, 6, 7, 8, 9], [10, 11, 12]]


def _batch():
    b = M.make_batches(TOKS, 0, "cpu", 8, 10**6)[0]
    pm, pos, _, _ = ST.role_masks(b)
    return b, pm, pos


def _logits(model, b, hook=None):
    layers = M.decoder_layers(model)
    h = ST.attach_any(layers, 0, hook) if hook is not None else None
    try:
        with torch.no_grad():
            return model(input_ids=b.input_ids, attention_mask=b.attention_mask, position_ids=b.position_ids,
                         use_cache=False).logits.float()
    finally:
        if h is not None:
            h.remove()


def _mlp_hook(f, idx, values, L, thr=1e9):
    nb = BZ.NeuronBasis(f, "cpu")
    idx = torch.as_tensor(idx)
    return ST.MLPSiteHook(nb.directions(idx), nb.reader(idx), thr, "S1", values, L)


def test_pooled_basis_split_and_layer_of():
    pb = BZ.PooledBasis("dims", [(2, BZ.DimsBasis(4, "cpu")), (5, BZ.DimsBasis(3, "cpu"))])
    assert pb.n_units == 7 and pb.offsets.tolist() == [0, 4, 7]
    parts = pb.split([0, 5, 3, 6])
    assert [(L, loc.tolist(), sel.tolist()) for L, _, loc, sel in parts] == [(2, [0, 3], [0, 2]), (5, [1, 2], [1, 3])]
    assert pb.layer_of([0, 3, 4, 6]).tolist() == [2, 2, 5, 5]


def test_mlp_hook_identity_and_equals_independent_zeroing(tiny_qwen):
    f = tiny_qwen.config.intermediate_size
    b, pm, pos = _batch()
    clean = _logits(tiny_qwen, b)
    hook = _mlp_hook(f, np.arange(f), ST.IdentityValues(), L=1)
    hook.set_batch(torch.arange(2), pm, pos)
    assert torch.equal(_logits(tiny_qwen, b, hook), clean)
    idx = torch.tensor([1, 7, 30])
    hook = _mlp_hook(f, idx, ST.MeanValues(torch.zeros(3)), L=1)
    hook.set_batch(torch.arange(2), pm, pos)
    via_hook = _logits(tiny_qwen, b, hook)

    def zero(module, a):
        x = a[0].clone()
        x[..., idx] = torch.where(pm.unsqueeze(-1), torch.zeros_like(x[..., idx]), x[..., idx])
        return (x,)
    hh = M.decoder_layers(tiny_qwen)[1].mlp.down_proj.register_forward_pre_hook(zero)
    try:
        manual = _logits(tiny_qwen, b)
    finally:
        hh.remove()
    assert (manual - clean).abs().max() > 1e-4                     # the ablation does something
    assert torch.allclose(via_hook, manual, atol=1e-5)
    assert hook.n_edit[ST.PROMPT] == int(pm.sum())


def test_mlp_hook_sink_rule_uses_layer_input(tiny_qwen):
    f = tiny_qwen.config.intermediate_size
    b, pm, pos = _batch()
    clean = _logits(tiny_qwen, b)
    hook = _mlp_hook(f, np.arange(5), ST.MeanValues(torch.zeros(5)), L=1, thr=0.0)   # every token is a "sink"
    hook.set_batch(torch.arange(2), pm, pos)
    assert torch.equal(_logits(tiny_qwen, b, hook), clean)
    assert hook.n_sink[ST.PROMPT] == int(pm.sum()) and hook.n_edit[ST.PROMPT] == 0


def test_hook_group_several_layers(tiny_qwen):
    f, d = tiny_qwen.config.intermediate_size, tiny_qwen.config.hidden_size
    b, pm, pos = _batch()
    clean = _logits(tiny_qwen, b)
    db = BZ.DimsBasis(d, "cpu")
    it = torch.arange(d)
    g = ST.HookGroup([(2, ST.SiteHook(db.directions(it), db.reader(it), 1e9, "S1", ST.IdentityValues())),
                      (0, _mlp_hook(f, np.arange(f), ST.IdentityValues(), L=0))])
    assert g.start_layer == -1
    g.set_batch(torch.arange(2), pm, pos)
    assert torch.allclose(_logits(tiny_qwen, b, g), clean, atol=1e-6)
    i4 = torch.arange(4)
    g = ST.HookGroup([(2, ST.SiteHook(db.directions(i4), db.reader(i4), 1e9, "S1", ST.MeanValues(torch.zeros(4)))),
                      (1, _mlp_hook(f, [3, 9], ST.MeanValues(torch.zeros(2)), L=1))])
    g.set_batch(torch.arange(2), pm, pos)
    both = _logits(tiny_qwen, b, g)
    assert (both - clean).abs().max() > 1e-4 and g.n_edit[ST.PROMPT] == 2 * int(pm.sum())


def test_site_grad_capture_matches_gradcapture_chain_rule_and_finite_difference(tiny_qwen):
    layers = M.decoder_layers(tiny_qwen)
    b, _, _ = _batch()

    def score(extra=None):
        h = layers[1].mlp.down_proj.register_forward_pre_hook(extra) if extra else None
        try:
            return M.last_logits(tiny_qwen, b)[:, 3].sum()
        finally:
            if h is not None:
                h.remove()

    def run(cap):
        try:
            with torch.enable_grad():
                score().backward()
        finally:
            cap.remove()
        return cap
    g0 = run(ST.GradCapture(layers, [1, 2]))
    store = {}

    def keep_out_grad(mod, a, out):                 # must return None (a forward hook's return replaces the output)
        out.register_hook(lambda g: store.__setitem__("out", g))
    h = layers[1].mlp.down_proj.register_forward_hook(keep_out_grad)
    try:
        g1 = run(ST.SiteGradCapture(layers, [1, 2], [1]))
    finally:
        h.remove()
    for L in (1, 2):
        assert torch.allclose(g1.g[L], g0.g[L], atol=1e-6)            # residual gradients unchanged by the MLP leaf
    assert torch.allclose(g1.mg[1], store["out"] @ layers[1].mlp.down_proj.weight, atol=1e-6)
    eps, row, col, j = 1e-3, 0, 3, 11                                 # finite difference at one neuron, one token

    def bump(sign):
        def f(module, a):
            x = a[0].clone()
            x[row, col, j] += sign * eps
            return (x,)
        return f
    with torch.no_grad():
        fd = (score(bump(1)) - score(bump(-1))) / (2 * eps)
    assert abs(float(fd) - float(g1.mg[1][row, col, j])) < 1e-3 * max(1.0, abs(float(fd)))
