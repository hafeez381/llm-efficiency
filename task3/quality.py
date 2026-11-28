"""C29: standalone accuracy of each draft as a model (S16), temperature 1, caps 512 (math) and 32 (short), 2 reps."""
import argparse, json, pathlib, re

import torch

from common.io import write_json
from .common import DRAFTS, QUALITY_CAP, chat_ids, eval_prompts, load_tokenizer
from .distill import batch_generate
from .drafts import merged

MONTHS = {m.lower() for m in ("January February March April May June July August September October November December").split()}
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def gold_math(answer):
    return float(answer.split("####")[-1].strip().replace(",", ""))


def grade(x, text, term):
    """S16 grading. Returns correct, unextractable (math), compliant (short) and truncated flags."""
    if x["kind"] == "math":
        nums = NUM.findall(text)
        pred = float(nums[-1].replace(",", "")) if nums else None
        return dict(correct=pred is not None and abs(pred - gold_math(x["answer"])) < 1e-6, unextractable=pred is None,
                    truncated=term == "cap", compliant=None)
    s, ans = text.strip(), x["answer"]
    fold = ans.lower() in MONTHS
    norm = (lambda t: t.lower()) if fold else (lambda t: t)
    words = re.findall(r"[A-Za-z0-9]+", s)
    return dict(correct=norm(s) == norm(ans) or norm(ans) in map(norm, words), compliant=norm(s) == norm(ans),
                unextractable=None, truncated=term == "cap")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/task3/quality")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    prompts = eval_prompts()
    if a.limit:
        prompts = prompts[:a.limit] + prompts[60:60 + a.limit]
    items = [dict(id=x["id"], kind=x["kind"], ids=chat_ids(tok, x["prompt"])) for x in prompts]
    rows = []
    for k, d in enumerate(DRAFTS):
        model, _ = merged(d)
        for rep in (0, 1):
            gen = batch_generate(model, tok, items, 7_000 + 100 * k + rep, batch=30, caps=QUALITY_CAP)
            for x in prompts:
                ids, term = gen[x["id"]]
                text = tok.decode(ids, skip_special_tokens=True)
                rows.append(dict(draft=d, rep=rep, id=x["id"], domain=x["domain"], tokens=len(ids), termination=term,
                                 text=text, **grade(x, text, term)))
        del model; torch.cuda.empty_cache()
        print("quality", d, flush=True)
    with open(out / "quality.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_json(out / "quality_meta.json", dict(caps=QUALITY_CAP, reps=2, n=len(rows)))


if __name__ == "__main__":
    main()
