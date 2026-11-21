"""Locked Task 1 data: calibration, development, perplexity windows, HellaSwag (lm-eval format, S4)."""
import re
from common.guards import assert_locked_data, assert_same
from common.io import read_jsonl, sha256_obj

P = "data/public_locked/"


def calibration():
    rows = read_jsonl(assert_locked_data(P + "c4_calibration_locked.jsonl.gz"))
    assert_same("calibration sequences", (len(rows), {len(r["token_ids"]) for r in rows}), (128, {512}))
    return [r["token_ids"] for r in rows]


def development():
    rows = read_jsonl(assert_locked_data(P + "c4_development_locked.jsonl.gz"))
    assert_same("development sequences", (len(rows), {len(r["token_ids"]) for r in rows}), (32, {512}))
    return [r["token_ids"] for r in rows]


def windows(suite):
    f = {"wikitext2": "wikitext2_test_windows_locked.jsonl.gz", "c4val": "c4_validation_windows_locked.jsonl.gz"}[suite]
    rows = read_jsonl(assert_locked_data(P + f))
    assert_same(f"{suite} scored tokens", sum(r["scored_tokens"] for r in rows), 50_000)
    return rows


def calib_sha():
    """assert_calibration_ids: every probe records this hash of the token IDs it used."""
    return sha256_obj(calibration())


def _pre(text):
    # lm-evaluation-harness hellaswag v1.0 preprocess
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def hellaswag(n=2000):
    rows = read_jsonl(assert_locked_data(P + "hellaswag_val_locked.jsonl.gz"))
    assert_same("hellaswag examples", len(rows), 2000)
    rows = sorted(rows, key=lambda r: r["order"])[:n]   # first 512 = diagnostic subset
    out = []
    for r in rows:
        d = r["example"]
        ctx = _pre(d["activity_label"] + ": " + d["ctx_a"] + " " + d["ctx_b"].capitalize())
        out.append({"order": r["order"], "ctx": ctx, "endings": [_pre(e) for e in d["endings"]], "label": int(d["label"])})
    return out

FORMAT = {
    "task": "hellaswag (lm-evaluation-harness v1.0 preprocessing), zero-shot",
    "context": "preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize())",
    "continuation": "' ' + preprocess(ending); scored tokens = tok(ctx + cont) minus tok(ctx)",
    "acc": "argmax sum log p(continuation)",
    "acc_norm": "argmax sum log p(continuation) / len(preprocess(ending)) in characters",
}
