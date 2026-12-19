# Block-pattern ablation: does the diagonal matter?

Suggested by our professor: test DiaBlo with block patterns other than the diagonal. Tracking issue:
[#1](https://github.com/Mrazakos/DiaBlo/issues/1). Branch: `ablation-patterns`.

## Question

DiaBlo fine-tunes N diagonal blocks of each weight matrix. Is the **diagonal placement** what matters, or would any
placement with the same number of trainable weights work as well? The diagonal has three properties, and each pattern
below removes one or more of them:

1. **Coverage:** every input chunk and every output chunk is touched exactly once.
2. **Alignment:** input chunk *i* maps to output chunk *i*.
3. **Block structure:** the trainable weights form dense blocks, not scattered entries.

## Patterns

Picture each weight matrix as a G × G grid of chunks (G = N = 64 unless noted). A pattern is the list of grid cells that
get a trainable block. Every pattern has the same budget as N diagonal blocks: `in·out/N` trainable weights per matrix,
28,901,376 in total on Llama3.2-3B (q k v up down), the same as A64.

| `--pattern` | Blocks | Coverage | Alignment | Blocks | Run | Issue |
|---|---|---|---|---|---|---|
| `diagonal` | (k, k), k = 0..N−1: the paper's DiaBlo | full | yes | yes | A64 (done, 84.45), A64s1 | [#8](https://github.com/Mrazakos/DiaBlo/issues/8) |
| `permuted` | (k, π(k)), π a random permutation per module | full | no | yes | Xperm | [#3](https://github.com/Mrazakos/DiaBlo/issues/3) |
| `random` | N random distinct cells of the N × N grid | partial (~63%) | no | yes | Xrand | [#4](https://github.com/Mrazakos/DiaBlo/issues/4) |
| `banded` | 2N × 2N grid, (k, k) and (k, k+1 mod 2N): 4N blocks of ¼ the size | full, 2× per chunk | mostly | smaller | Xband | [#5](https://github.com/Mrazakos/DiaBlo/issues/5) |
| `rows` | one random output chunk receives a block from every input chunk | all inputs, 1/N of outputs | no | yes | Xrows | [#6](https://github.com/Mrazakos/DiaBlo/issues/6) |
| `cols` | one random input chunk feeds a block into every output chunk | 1/N of inputs, all outputs | no | yes | Xcols | [#6](https://github.com/Mrazakos/DiaBlo/issues/6) |
| `sparse` | `in·out/N` single weights at random (not implemented yet) | ~full | no | no | Xsparse | [#7](https://github.com/Mrazakos/DiaBlo/issues/7) |

Fixed setup (A64's recipe, so each run is paired question-by-question with A64): Llama3.2-3B, Commonsense-170k,
q k v up down, lr 1e-4, 3 epochs, batch 2 × 8 accumulation (effective 16), max length 256, fp16 base + fp32 adapter,
dropout 0.05, seed 42, RTX 2080 Ti. A64s1 is A64 with seed 1; it measures how much the seed alone moves the score.
Cost: about 16.5 GPU-h per run.

### Exact setup (checked against `report/data/*_run_config.json`)

Identical in every run:

- Model: Llama3.2-3B (`meta-llama/Llama-3.2-3B`), fp16 base, frozen; adapter weights in fp32.
- Method: DiaBlo, N = 64 blocks on q, k, v, up, down (140 modules); 28,901,376 trainable parameters (0.89% of 3.24B),
  the same for every pattern.
- Data: Commonsense-170k, 170,300 training examples + 120 validation, max length 256 tokens.
- Training: 3 epochs = 31,932 steps; batch 2 × 8 accumulation (effective 16); lr 1e-4, linear schedule, 100 warmup
  steps, weight decay 0, adapter dropout 0.05; no gradient checkpointing.
- Hardware: one RTX 2080 Ti (11 GB), peak memory about 9.8 GB.
- Evaluation: the 8 commonsense test sets (22,419 questions), beam search 4, training prompt, accuracy averaged over
  the 8 tasks (REPORT.md section 2).
- Comparison: question by question against A64, paired bootstrap 95% CI (1000 resamples) and McNemar.

What differs between runs (node, s/step and GPU-h are in the cost table below):

| Run | Pattern | Seed | Environment |
|---|---|---|---|
| A64 | diagonal | 42 | A |
| A64s1 | diagonal | 1 | B |
| Xperm | permuted | 42 | A |
| Xrand | random | 42 | A |
| Xband | banded | 42 | A |
| Xrows | rows | 42 | B |
| Xcols | cols | 42 | B |

The seed drives the training randomness (data order, dropout); random placements are fixed separately by
`pattern_seed` = 0. Environment A is the original one (versions not recorded); environment B is torch 2.14.1,
transformers 5.27.0, datasets 5.2.0, peft 0.22.0 with `USE_HUB_KERNELS=0`.

## How it works (`diablo/block_linear.py`)

- `block_positions(pattern, G, pattern_seed, key)` returns two index lists, `in_idx` and `out_idx`: block *k* maps
  input chunk `in_idx[k]` to output chunk `out_idx[k]`.
- Forward pass for non-diagonal patterns: split the input into G chunks, select the chunks in `in_idx`, multiply each by
  its block (`block_A` has shape `(K, in/G, out/G)`), and add each result into output chunk `out_idx[k]`. The
  `diagonal` pattern keeps the original einsum code, so A64 and the other finished runs load and evaluate exactly as
  before.
- **Positions are not saved in `adapter.chkpt`.** They are rebuilt deterministically from (pattern, `--pattern_seed`,
  layer index, module name), so every module gets its own random pattern and train, eval and merge always agree.
  To catch mistakes, `run_config.json` stores `pattern_checksum`. Evaluation and `merge.py` stop with
  "Block pattern mismatch" when the rebuilt positions differ. `run_config.json` also stores
  `pattern_coverage_in` / `pattern_coverage_out` (fraction of chunks touched, averaged over modules).
- `delta_weight()` gives the dense update, used by merging.
- Tests: `tests/test_patterns.py` checks every pattern (identity at init, merge = forward, budget, only its own
  positions change, deterministic and unique positions, gradcheck, old checkpoints load). `tests/e2e_tiny.py` trains,
  resumes, merges and evaluates a `random`-pattern run, and checks that a wrong `--pattern` is rejected.

## How to run

### On the cluster (the normal way)

The runs are defined in `scripts/slurm/runs.sh` (`PATTERN` and `PSEED` fields; `BENCH_AS=A64` reuses A64's batch layout
and time estimate). On deep21, from the repo root, on branch `ablation-patterns`:

```bash
sbatch scripts/slurm/pattern_check.sbatch        # once, ~15 GPU-min: tests, tiny e2e, 20 real steps per pattern
grep PATTERNCHECK logs/pattern-check-*.out       # s/step and memory per pattern (diagonal = A64's code path)

bash scripts/slurm/submit_all.sh Xperm Xrand     # specific runs
bash scripts/slurm/submit_all.sh pattern         # the whole group: Xperm Xrand Xband Xrows Xcols A64s1
squeue --me
```

Each run is a chain of three 24 h segments, so it takes 3 of the 10 queue slots per user; queue at most 3 runs at a time.
Running the command again is safe: finished and queued runs are skipped, and unfinished ones resume.
Outputs, as for A64:

- `~/diablo/results-Llama3.2-3B/<ID>/`: `adapter.chkpt`, `run_config.json` (pattern, checksum, coverage), `train_stats.json`
- `~/diablo/eval-Llama3.2-3B/<ID>/summary.json`: the 8 task accuracies, plus one JSONL per task with each answer

### Directly (one-off runs, debugging)

```bash
python train.py --model_name Llama3.2-3B --task commonsense_new --method diablo --num_blocks 64 \
    --pattern banded --pattern_seed 0 --lr 1e-4 --max_epochs 3 --per_device_batch_size 2 \
    --gradient_accumulation_steps 8 --max_length 256 --precision fp16 --target_modules qkvud \
    --output_dir results --run_name my_banded

# eval and merge must use the same --pattern / --pattern_seed (merge.py reads them from run_config.json)
python evaluate_commonsense.py --model_name Llama3.2-3B --method diablo --num_blocks 64 \
    --pattern banded --pattern_seed 0 --adapter_path results/my_banded/adapter.chkpt \
    --precision fp16 --output_dir eval/my_banded
python merge.py --run_dir results/my_banded --output_dir merged/my_banded
```

`--num_blocks` still sets the budget for every pattern. `--pattern` only applies to `--method diablo`.

### Adding a variant or a new pattern

- **New variant** (another seed for a random pattern, another N or LR): add an ID to the pattern case in `runs.sh`,
  for example `Xrand2) PATTERN=random; PSEED=1 ;;`, add it to the `case` line, and submit it with `submit_all.sh Xrand2`.
- **New pattern shape:** add a branch to `block_positions()` that returns `(in_idx, out_idx)`, and add the name to
  `BLOCK_PATTERNS`. The tests loop over `BLOCK_PATTERNS`, so they cover it automatically; run
  `python -m pytest -q tests`. If its budget is not `in·out/N`, change the grid in `_init_blocks()` (as `banded` does).

## Pre-flight (job 11333, 2080 Ti, 20 steps, A64 layout)

| Pattern | Trainable | s/step | Peak GB | Coverage in / out |
|---|---|---|---|---|
| diagonal | 28,901,376 | 1.86 | 9.84 | 1 / 1 |
| permuted | 28,901,376 | 2.06 | 9.77 | 1 / 1 |
| random | 28,901,376 | 2.10 | 9.77 | 0.64 / 0.65 |
| banded | 28,901,376 | 2.20 | 9.77 | 1 / 1 |
| rows | 28,901,376 | 2.09 | 9.77 | 1 / 0.016 |
| cols | 28,901,376 | 2.07 | 9.77 | 0.016 / 1 |

The first attempt (job 11332) ran out of memory on `banded`: plain autograd kept the gathered input for backward.
`_BlockPatternFn` now keeps only the input, as the diagonal path does.

## Results

Filled in by [#9](https://github.com/Mrazakos/DiaBlo/issues/9). Each pattern is compared with A64 on the same questions
(paired bootstrap 95% CI and McNemar, as in REPORT.md section 3.2), and the differences are read against the seed noise
floor A64 − A64s1.

| Run | Pattern | Avg | Δ vs A64 (95% CI) | McNemar z (A64-only right / X-only right) | Status |
|---|---|---|---|---|---|
| A64 | diagonal | 84.45 | – | – | done |
| A64s1 | diagonal, seed 1 | 83.59 | −0.86 (−1.33 to −0.37) | 2.76 (764 / 660) | done |
| Xperm | permuted | 83.86 | −0.59 (−1.07 to −0.10) | 1.21 (684 / 640) | done |
| Xrand | random | 83.93 | −0.52 (−0.99 to −0.05) | 1.90 (711 / 641) | done |
| Xband | banded | 84.23 | −0.21 (−0.59 to +0.20) | 0.63 (467 / 448) | done |
| Xrows | rows | 82.41 | −2.04 (−2.64 to −1.45) | 6.90 (1122 / 818) | done |
| Xcols | cols | 83.64 | −0.81 (−1.32 to −0.26) | 3.76 (870 / 720) | done |
| Xsparse | sparse | | | | not implemented |

A64s1, Xrows and Xcols ran in environment B (torch 2.14.1, transformers 5.27.0, datasets 5.2.0, peft 0.22.0, `USE_HUB_KERNELS=0`, see `scripts/slurm/env.sh`); A64, Xperm, Xrand and Xband ran in the original environment A, whose package versions are not recorded in the repo. So A64 − A64s1 mixes the seed effect with any library-version effect; Xrows and Xcols can also be read against A64s1 (same environment): `python scripts/paired_vs_a64.py report/eval/Xrows --base report/eval/A64s1`.

Per task (same column order as REPORT.md 3.2):

| Run | BoolQ | PIQA | SIQA | HellaS. | WinoG. | ARC-e | ARC-c | OBQA | **Avg** |
|---|---|---|---|---|---|---|---|---|---|
| A64 | 74.50 | 87.54 | 80.76 | 92.77 | 86.03 | 89.56 | 79.44 | 85.00 | **84.45** |
| A64s1 | 72.94 | 86.89 | 81.01 | 92.75 | 85.16 | 89.60 | 77.39 | 83.00 | **83.59** |
| Xperm | 73.73 | 86.51 | 80.04 | 93.10 | 84.93 | 89.73 | 79.27 | 83.60 | **83.86** |
| Xrand | 73.24 | 87.87 | 80.19 | 92.79 | 85.56 | 89.73 | 77.65 | 84.40 | **83.93** |
| Xband | 73.55 | 87.49 | 80.91 | 92.95 | 86.11 | 89.35 | 79.52 | 84.00 | **84.23** |
| Xrows | 72.94 | 86.40 | 79.02 | 91.94 | 84.29 | 88.30 | 76.02 | 80.40 | **82.41** |
| Xcols | 73.06 | 85.53 | 79.68 | 92.53 | 86.66 | 88.89 | 78.75 | 84.00 | **83.64** |

Cost (2080 Ti, `train_stats.json` and Slurm elapsed time, training + eval):

| Run | Node | s/step | Peak GB | GPU-h |
|---|---|---|---|---|
| A64 | deep1 | 1.733 | 9.88 | 16.53 |
| A64s1 | deep23 | 1.566 | 9.88 | 14.90 |
| Xperm | deep23 | 1.791 | 9.84 | 17.04 |
| Xrand | deep29 | 1.466 | 9.84 | 14.11 |
| Xband | deep29 | 1.614 | 9.84 | 15.63 |
| Xrows | deep23 | 1.794 | 9.84 | 17.11 |
| Xcols | deep23 | 1.781 | 9.84 | 16.89 |

Speed depends mostly on the node (see REPORT.md 3.3), so these numbers don't measure the 11–18% pattern overhead the
pre-flight found on a single node.

**Interim reading (before the noise floor):** every pattern lands within 0.6 points of the diagonal. The
question-level CIs for Xperm and Xrand just exclude zero, but the pooled McNemar tests do not (z < 1.96). The two tests
weight tasks differently: the macro average counts each task equally, so small sets such as OBQA (500 questions) weigh
as much as HellaSwag (10,042), while McNemar pools all questions. Neither test includes training-seed variance. A64s1
(#8) gives that, and these differences have to be read against it.
