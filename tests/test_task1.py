import itertools, torch, pytest
from task1 import awq, owl, prune, quant
from task1.mixed import dp_allocate
from task1.model_io import Snapshot, eligible, sparse_bytes


@pytest.mark.parametrize("b", [2, 3, 4, 8])
def test_pack_roundtrip_and_bytes(b):
    W = torch.randn(64, 384)
    q, s, z = quant.quantize(W, b)
    p = quant.pack(q, s, z, b)
    q2, s2, z2 = quant.unpack(p, b, W.shape)
    assert torch.equal(q, q2) and torch.equal(s, s2) and torch.equal(z, z2)
    assert sum(v.numel() for v in p.values()) == quant.packed_bytes(W.shape, b)
    err = (quant.dequant(q, s, z).float() - W).abs().reshape(64, 3, 128).amax(-1)
    # rounding the integer zero-point shifts the grid by up to s/2, so the bound is one full step
    assert torch.all(err <= s.float() + 4e-3)


def test_int8_better_than_int4():
    W = torch.randn(32, 256)
    assert (quant.fake_quant(W, 8).float() - W).norm() < (quant.fake_quant(W, 4).float() - W).norm()


def test_row_mask_exact_and_deterministic():
    sc = torch.rand(10, 16); sc[0] = 1.0   # ties in row 0
    keep = prune.row_mask(sc, 37)
    assert int((~keep).sum()) == 37
    assert torch.equal(keep, prune.row_mask(sc, 37))
    # pruned entries are the lowest-score ones within each row
    for r in range(10):
        if (~keep[r]).any() and keep[r].any():
            assert sc[r][~keep[r]].max() <= sc[r][keep[r]].min()


def test_2of4():
    keep = prune.mask_2of4(torch.rand(8, 32))
    assert torch.all(keep.reshape(8, 8, 4).sum(-1) == 2)


def test_allocate_zeros_exact():
    z = prune.allocate_zeros([10.4, 20.3, 30.3], 61)
    assert sum(z) == 61


def test_owl_allocate_bounds_and_mean():
    lod = torch.rand(28).tolist()
    for S, lam in [(0.5, 0.12), (0.75, 0.12), (0.75, 0.04)]:
        s = owl.allocate(lod, S, lam)
        assert abs(sum(s) / 28 - S) < 1e-9 and min(s) >= 0.10 - 1e-12 and max(s) <= 0.85 + 1e-12
    s = owl.allocate([0.0] * 27 + [1.0], 0.75, 0.12)
    assert s[-1] < s[0]   # higher outlier ratio gets lower sparsity


def test_dp_matches_bruteforce():
    torch.manual_seed(0)
    bits = [2, 3, 4, 8]
    delta = [{b: float(torch.rand(1)) / b for b in bits} for _ in range(5)]
    bb = [{b: 1000 * b + 37 * l for b in bits} for l in range(5)]
    budget, fixed = 4096 * 6 + 500, 300
    choice, cost, total = dp_allocate(delta, bb, budget, fixed)
    best = min((sum(delta[l][c[l]] for l in range(5)), c) for c in itertools.product(bits, repeat=5)
               if fixed + sum(bb[l][c[l]] for l in range(5)) <= budget)
    assert abs(cost - best[0]) < 1e-12 and total <= budget


def test_dp_keeps_allocation_that_fits_exactly():
    delta = [{3: 1.0, 4: 0.0} for _ in range(3)]
    bb = [{3: 3000, 4: 4097} for _ in range(3)]
    choice, cost, total = dp_allocate(delta, bb, 300 + 3 * 4097, 300)
    assert choice == [4, 4, 4] and cost == 0.0 and total == 300 + 3 * 4097


def test_sparse_bytes():
    assert sparse_bytes((10, 13), 50) == 17 + 100


def _tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=97, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).eval()


def test_awq_fold_preserves_outputs_and_snapshot_restores():
    m = _tiny_qwen()
    with torch.no_grad():   # random-init norms are 1; perturb so folding is non-trivial
        for p in m.parameters():
            if p.dim() == 1: p.add_(torch.rand_like(p))
    snap = Snapshot(m)
    ids = torch.randint(0, 97, (2, 16))
    ref = m(input_ids=ids).logits
    L = len(m.model.layers)
    g = torch.Generator().manual_seed(1)
    scales = {li: {k: {"scale": torch.rand(d, generator=g) + 0.5} for k, d in
                   (("qkv", 128), ("o", 128), ("gu", 128), ("d", 256))} for li in range(L)}
    eff = awq.apply(m, scales, [None] * L)
    assert (m(input_ids=ids).logits - ref).abs().max() < 1e-4
    # effective weights in the original input space equal the original weights when nothing is rounded
    for i, n, mod in eligible(m):
        assert torch.allclose(eff[(i, n)].float(), snap.elig[(i, n)].float(), atol=2e-3)
    snap.restore(m); snap.assert_fresh(m)
    assert torch.equal(m(input_ids=ids).logits, ref)
