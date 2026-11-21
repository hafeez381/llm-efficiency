import json, numpy as np, pytest
from common import bootstrap, guards, io, timing


def test_bootstrap_point_and_interval():
    a, b = np.arange(100.0), np.arange(100.0) - 1.0
    r = bootstrap.paired(bootstrap.mean_stat(a), bootstrap.mean_stat(b), 100, resamples=500)
    assert r["diff"] == pytest.approx(1.0) and r["ci95"][0] == pytest.approx(1.0) and r["ci95"][1] == pytest.approx(1.0)


def test_ppl_stat_pools_tokens():
    f = bootstrap.ppl_stat([10.0, 30.0], [10, 10])
    assert f(np.array([0, 1])) == pytest.approx(np.exp(2.0))  # pooled, not mean of exp(1), exp(3)


def test_guards_raise():
    with pytest.raises(guards.GuardError):
        guards.assert_budget("x", 11, 10)
    with pytest.raises(guards.GuardError):
        guards.assert_disjoint("x", [1, 2], [2, 3])
    with pytest.raises(guards.GuardError):
        guards.assert_no_keys("policy", {"code": 1, "tokens": []}, ["code"])
    guards.assert_budget("x", 10, 10)


def test_locked_course_file():
    guards.assert_locked_data("data/mqar/mqar_test.jsonl.gz")


def test_jsonl_roundtrip(tmp_path):
    p = tmp_path / "a.jsonl.gz"
    io.write_jsonl(p, [{"a": 1}, {"b": 2}])
    assert io.read_jsonl(p) == [{"a": 1}, {"b": 2}]


def test_timer_counts_reps():
    assert len(timing.time_fn(lambda: None, warmup=1, reps=4)) == 4
