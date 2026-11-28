"""Task 3 tests that need no language model: the sampler on tabular models, grading, schedule, data guards."""
import torch

from task3.common import assert_no_eval_in_training, eval_prompts, train_prompts
from task3.distill import hand_kl, kl_sum, schedule
from task3.quality import grade
from task3.specdec import TableLM, generate
from task3.toy import run

EOS_SYM = 2


def lm(rows):
    return TableLM(torch.tensor(rows, dtype=torch.float64))


def test_chi2_gate_small():
    good, bad = run(20_000, "positive"), run(20_000, "target")
    assert good["p"] >= 0.01 and bad["p"] < 0.01 and good["min_expected"] >= 10 / 5


def test_one_token_rounds_when_target_never_takes_the_proposal():
    tgt = lm([[0, 1, 0, 0]] * 4)                     # target always emits 1
    dr = lm([[1, 0, 0, 0]] * 4)                      # draft always proposes 0, accepted with probability 0
    rounds = []
    out, st = generate(tgt, [3], 6, 0, draft=dr, gamma=4, rounds=rounds)
    assert out == [1] * 6 and all(r["accepted"] == 0 and r["examined"] == 1 and r["emitted"] == 1 for r in rounds if r["proposed"])
    assert st["examined"] == sum(1 for r in rounds if r["proposed"]) and st["proposed"] > st["examined"]


def test_full_acceptance_adds_bonus_and_respects_cap():
    t = [[0.2, 0.3, 0.5, 0]] * 4
    rounds = []
    out, st = generate(lm(t), [3], 7, 1, draft=lm(t), gamma=4, rounds=rounds)
    assert len(out) == 7 and st["accepted"] == st["proposed"]
    assert rounds[0]["emitted"] == 5                 # 4 accepted + bonus
    assert rounds[1]["proposed"] == 1 and rounds[1]["cap_cut"]  # 2 tokens left: gamma cut to 1, then bonus


def test_eos_inside_proposal_stops_and_is_not_examined_further():
    t = [[0, 0, 1.0, 0]] * 4                         # both models emit EOS immediately
    rounds = []
    out, st = generate(lm(t), [3], 10, 2, draft=lm(t), gamma=4, eos=(EOS_SYM,), rounds=rounds)
    assert out == [EOS_SYM] and st["eos"] and not st["truncated"]
    assert rounds[0]["proposed"] == 1 and rounds[0]["examined"] == 1


def test_target_only_is_plain_sampling():
    out, st = generate(lm([[0.1, 0.9, 0, 0]] * 4), [3], 5, 3)
    assert len(out) == 5 and st["target_passes"] == 5 and st["proposed"] == 0


def test_kl_matches_hand_and_is_nonnegative():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(5, 50, generator=g), torch.randn(5, 50, generator=g)
    assert (kl_sum(a, b).double() - hand_kl(a, b)).abs().max() < 1e-4 and kl_sum(a, b).min() >= 0


def test_schedule_and_data_guards():
    tr = train_prompts()
    assert_no_eval_in_training(tr)
    p = schedule(6304, tr)
    assert len(p["math"]) == 500 and len(p["short"]) == 300 and p != schedule(6305, tr)
    ev = eval_prompts()
    assert [x["domain"] for x in ev].count("math") == 60 and {x["domain"] for x in ev} == {"math", "familiar", "shifted"}


def test_grading_s16():
    m = dict(kind="math", answer="... #### 1,200")
    assert grade(m, "so the total is 1200.", "eos")["correct"]
    assert grade(m, "no number here", "cap")["unextractable"]
    s = dict(kind="short", answer="May")
    assert grade(s, "may", "eos")["compliant"] and grade(s, "The month is May.", "eos")["correct"]
    c = dict(kind="short", answer="PK")
    assert not grade(c, "pk", "eos")["correct"] and grade(c, "PK", "eos")["compliant"]
