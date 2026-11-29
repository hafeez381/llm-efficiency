# Compression, Context Memory and Speculative Decoding in Small Language Models

Three efficiency studies on Qwen2.5 models on one NVIDIA T4. Task 1 prunes and quantizes Qwen2.5-1.5B with magnitude, Wanda and outlier-weighted (OWL) sparsity, round-to-nearest and activation-aware (AWQ) quantization, and a layer-wise bit allocation solved by dynamic programming. Task 2 compares exact and tiled attention, trains small dense, window, dilated, linear and delta-rule Transformers on multi-query associative recall, and compresses the key-value cache of Qwen2.5-1.5B-Instruct by eviction, INT4 quantization and an FP16/INT2 hybrid at a matched byte budget. Task 3 implements exact speculative sampling and distills Qwen2.5-0.5B-Instruct drafts against Qwen2.5-1.5B-Instruct with off-policy and on-policy forward-KL LoRA training.

| Task | Comparison | Result |
|---|---|---|
| Pruning | WikiText-2 perplexity at 50% sparsity, Wanda vs magnitude | 25.50 vs 127.80 |
| Quantization | WikiText-2 perplexity at INT3, AWQ vs round-to-nearest | 25.64 vs 40.53 |
| Quantization | Stored model at INT4 vs FP16, with unchanged peak GPU memory | 1,147.8 vs 3,087.4 MB (3.73 GB peak) |
| Recall | Test accuracy at 16 pairs, delta rule vs linear attention | 100.0% vs 6.3% |
| KV cache | Exact match at the INT4 byte budget, question-aware eviction vs sink-plus-recent | 100.0% vs 33.3% |
| KV cache | Exact match, INT4 channel-wise vs token-wise keys | 100.0% vs 0.0% |
| Speculative | Pearson chi-squared test of the sampler on 100,000 sequences | p = 0.097 |
| Speculative | Measured speedup over target-only sampling at gamma = 2 / gamma = 4 | 0.95-1.01 / 0.91-0.95 |

Perplexity is the exponential of the mean token NLL over 50,000 scored tokens. Exact match is over 180 ledger prompts of 2.6k to 5.2k tokens. Speedup is the mean per-prompt ratio of target-only to speculative time over 120 held-out prompts.

## Setup

```bash
uv sync                               # Python 3.12, pinned by uv.lock
uv run pytest -q                      # 35 unit tests (CPU only)
scripts/setup_data.sh --public        # course data release at a pinned commit, checksummed
```

The real runs used PyTorch 2.11.0 with CUDA 13.0, Transformers 4.57.1, huggingface_hub 0.36.2 and PEFT 0.17.1. Training and benchmark entry points take `--mode {smoke,full}`, where `smoke` runs a few examples to check the pipeline and `full` is the real run (the Task 3 scripts default to `full`). The Task 3 bank, alignment and quality scripts take `--limit N` for the same check. The seed is 6304, with 6305 as the second distillation seed.

## Compute

Every GPU run used a Kaggle T4 (16 GB) script kernel. `scripts/kaggle_task{1,2,3}.sh <stage>` bundles the code and course data as a private Kaggle dataset and pushes one kernel that runs that stage through `launchers/kaggle_task{1,2,3}_run.py`. Each kernel writes `results/task{N}/` and `results/env/`, which are downloaded with `kaggle kernels output` and committed. Distilled LoRA adapters are written to `results/task3/train/<run>/adapter/`, and their weights are not committed.

```bash
scripts/kaggle_task1.sh A                       # one stage per kernel
kaggle kernels status abdul381/pa4-t1-stage-a
kaggle kernels output abdul381/pa4-t1-stage-a -p outputs/kaggle/t1_a
```

## Reproducing the results

Run the stages in order. Each later stage reads the results of the earlier ones.

### Task 1: pruning and quantization

```bash
python -m task1.run --stage A --mode full --out results/task1   # FP16, P1/P2, Q1/Q2, P3 dev grid, Q3 probes and allocation
python -m task1.run --stage B --mode full --out results/task1   # P3, Q3 and the 2:4 mask from the frozen allocation
python -m task1.run --stage T --mode full --out results/task1   # prefill and decode timing of every condition in one session
python -m task1.analyze                                         # tables and figures in results/task1/analysis
```

### Task 2: attention and KV-cache compression

```bash
python -m task2.bench_attn --mode full --out results/task2/attn            # dense, tiled and SDPA error, time and memory
python -m task2.mqar_eval --what sweep --mode full --out results/task2/mqar
python -m task2.mqar_train --group b1b2 --mode full --out results/task2/mqar # dense, window, dilated and linear models
python -m task2.mqar_train --group b3 --mode full --out results/task2/mqar   # delta-rule intervention
python -m task2.mqar_eval --what test --mode full --out results/task2/mqar
python -m task2.kv_run --mode full --out results/task2/kv                    # eviction, INT4 and hybrid caches on 180 prompts
python -m task2.kv_bench --mode full --out results/task2/kv                  # pack, unpack and decode-step timing at batch 1 and 8
python -m task2.analyze
```

### Task 3: draft distillation and speculative decoding

```bash
python -m task3.toy                                       # chi-squared test of the sampler and its negative control (CPU)
scripts/setup_data.sh --prefix-banks                      # course prefix banks (GPU)
python -m task3.course_banks
python -m task3.banks --what exact_spec                   # target bank via the exact sampler, plus real-model sampler checks
for m in off_policy on_policy; do for s in 6304 6305; do
  python -m task3.distill --method $m --seed $s           # 40,000 target-scored tokens per run
done; done
python -m task3.banks --what teacher_pure                 # target-only bank at temperature 1
python -m task3.banks --what students                     # each merged student's own samples
python -m task3.align --course-bank results/task3/banks/course_prefix_banks_locked.jsonl.gz
python -m task3.bench --gamma 2
python -m task3.bench --gamma 4                           # also the unmerged adapter and the merge check
python -m task3.quality                                   # each draft sampled alone
python -m task3.analyze
```

## Attribution

- **Course data release** (https://github.com/AbDu11aHHH/atml-pa4-datasets): the fixed dataset selections, the prefix-bank script and the model revision lock, fetched by `scripts/setup_data.sh` and used as distributed. `task3/course_banks.py` runs that bank script with a seeding shim for Transformers 4.57.1.
- **Libraries**: PyTorch, Transformers, huggingface_hub, Datasets, PEFT, NumPy, SciPy and Matplotlib.
- **Models and data**: Qwen2.5-1.5B, Qwen2.5-1.5B-Instruct and Qwen2.5-0.5B-Instruct (Qwen license), WikiText-2, C4, HellaSwag and GSM8K through the course release.

No code was copied from public implementations. Code was written with LLM assistance.

## References

- Sun et al., A Simple and Effective Pruning Approach for Large Language Models (Wanda), 2024.
- Yin et al., Outlier Weighed Layerwise Sparsity (OWL), 2024.
- Lin et al., AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration, 2024.
- Dao et al., FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness, 2022.
- Arora et al., Zoology: Measuring and Improving Recall in Efficient Language Models, 2023.
- Schlag et al., Linear Transformers Are Secretly Fast Weight Programmers, 2021.
- Li et al., SnapKV: LLM Knows What You Are Looking for Before Generation, 2024.
- Liu et al., KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache, 2024.
- Leviathan et al., Fast Inference from Transformers via Speculative Decoding, 2023.
- Agarwal et al., On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes, 2024.
- Zhou et al., DistillSpec: Improving Speculative Decoding via Knowledge Distillation, 2024.
