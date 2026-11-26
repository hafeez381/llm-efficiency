import torch

from task2 import attention as A
from task2.mqar_data import train_batch
from task2.mqar_eval import state_table
from task2.mqar_model import Model, build_mask, delta_scan
from task2.mqar_train import lr_at


def test_tiled_matches_dense_and_gradients():
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 2, 90, 8, generator=g, dtype=torch.float64).float() for _ in range(3))
    for tile in (16, 32, 64):
        assert (A.tiled(q, k, v, tile) - A.dense(q, k, v)).abs().max() < 1e-5
    a, b = (t.clone().requires_grad_(True) for t in (k, k))
    A.dense(q, a, v).sum().backward(); A.tiled(q, b, v, 16).sum().backward()
    assert (a.grad - b.grad).abs().max() < 1e-4


def test_pair_counts_match_masks():
    t = state_table()["pairs_per_head"]
    assert int(build_mask("dense", 256, "cpu")[0].sum()) == t["dense"] == 32896
    assert int(build_mask("window", 256, "cpu")[0].sum()) == t["window"] == 14368
    assert int(build_mask("dilated", 256, "cpu")[2].sum()) == t["dilated_head"] == 8320
    assert not build_mask("dilated", 64, "cpu").triu(1).any()          # never attends to the future


def test_delta_scan_matches_loop_and_is_causal():
    torch.manual_seed(0)
    pq, pk, v = (torch.randn(2, 2, 7, d) for d in (5, 5, 3))
    beta = torch.rand(2, 2, 7, 1)
    S = torch.zeros(2, 2, 5, 3); want = []
    for t in range(7):
        err = v[:, :, t] - torch.einsum("bhfd,bhf->bhd", S, pk[:, :, t])
        S = S + beta[:, :, t, :, None] * torch.einsum("bhf,bhd->bhfd", pk[:, :, t], err)
        want.append(torch.einsum("bhfd,bhf->bhd", S, pq[:, :, t]))
    assert torch.allclose(delta_scan(pq, pk, v, beta), torch.stack(want, 2), atol=1e-5)


def test_models_causal_and_parameter_counts():
    tok = torch.randint(2, 256, (2, 40))
    tok2 = tok.clone(); tok2[:, 30:] = 5
    counts = {}
    for kind in ("dense", "window", "dilated", "linear", "delta"):
        torch.manual_seed(0)
        m = Model(kind).eval()
        counts[kind] = sum(p.numel() for p in m.parameters())
        assert torch.allclose(m(tok)[:, :30], m(tok2)[:, :30], atol=1e-5), kind
    assert len({counts[k] for k in ("dense", "window", "dilated", "linear")}) == 1
    assert counts["delta"] - counts["linear"] == 1032


def test_schedule_and_batches():
    assert abs(lr_at(199) - 8e-4) < 1e-12 and abs(lr_at(4499) - 0.15 * 8e-4) < 1e-12
    a, b = train_batch(6304, 4, "mixed", 3, batch=2), train_batch(6304, 4, "mixed", 3, batch=2)
    assert torch.equal(a["tokens"], b["tokens"])
    assert not torch.equal(a["tokens"], train_batch(6305, 4, "mixed", 3, batch=2)["tokens"])


def test_kv_budget_table_and_allocations():
    from task2 import kv_methods as M
    nd = 28 * 2 * 128
    assert M.budget_int4(2048, nd) == 16_515_072 and M.budget_int4(4096, nd) == 33_030_144
    assert M.max_keep(M.budget_int4(2048, nd), nd, True) == 575 and M.max_keep(M.budget_int4(4096, nd), nd, True) == 1151
    assert M.hybrid_n16(2048, nd, M.budget_int4(2048, nd)) == 256
    for L in (1987, 2048, 4001):
        B = M.budget_int4(L, nd)
        for indexed in (True, False):
            n = M.max_keep(B, nd, indexed)
            assert M.eviction_bytes(n, nd, 2 * n if indexed else 4) <= B < M.eviction_bytes(n + 1, nd, 2 * n + 2 if indexed else 4)
        n16 = M.hybrid_n16(L, nd, B)
        assert M.hybrid_bytes(n16, L, nd) <= B < M.hybrid_bytes(n16 + 64, L, nd)


def test_kv_compress_bytes_and_pack_roundtrip():
    from task2 import kv_methods as M
    torch.manual_seed(0)
    L, nd = 520, 2 * 2 * 128
    K = [torch.randn(1, 2, L, 128).half() for _ in range(2)]
    V = [torch.randn(1, 2, L, 128).half() for _ in range(2)]
    scores = torch.rand(L)
    for method in M.METHODS:
        k, v, info = M.compress(method, K, V, scores, nd)
        if method != "fp16":
            assert info["bytes"] <= info["budget"], method
        if method.startswith("int4") or method == "hybrid":
            assert 0 < info["recon_rel"]["K"] < 1 and 0 < info["recon_rel"]["V"] < 1
        if method.startswith("int4"):
            assert info["bytes"] == info["budget"]
            assert torch.equal(k[0][:, :, 512:], K[0][:, :, 512:])        # trailing residual stays FP16
            assert torch.equal(k[0][:, :, :512], M.fake(K[0][:, :, :512], 4, method == "int4_cw"))
    for bits in (2, 4):
        for cw in (True, False):
            x = torch.randn(1, 2, 128, 128).half()
            assert torch.equal(M.unpack(M.pack(x, bits, cw)), M.fake(x, bits, cw))
    kept = M.question_aware(scores, 100)
    assert len(kept) == 100 and kept[:8].tolist() == list(range(8)) and kept[-64:].tolist() == list(range(L - 64, L))


def test_tiled_stays_finite_when_fp16_scores_would_overflow():
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 1, 48, 64, generator=g) for _ in range(3))
    q, k, v = (q * 100).half(), (k * 100).half(), v.half()       # |q.k| / sqrt(d) exceeds the FP16 maximum
    out = A.tiled(q, k, v, 16)
    assert torch.isfinite(out).all()
    assert (out.float() - A.dense(q.float(), k.float(), v.float())).abs().max() < 2e-2
