# Status

Read with PLAN.md at the start of every session. Update before ending one.

## Modules

| # | Module | State | Notes |
|---|---|---|---|
| M0 | Environment and first contact | Environment done; exercise open | Learner: `first_contact.py` and `NOTES.md` |
| M1 | Tiny transformer from scratch | Skeleton ready; learner's work open | Learner: `model.py`, `train.py`, two training runs, `NOTES.md` |
| M2 | Tokenisation for code | Skeleton ready; learner's work open | Learner: `bpe.py`, measurements, `NOTES.md` with two decisions. Step 7 needs M1 |
| M3 | Inference internals | Skeleton ready; learner's work open | Learner: `inference.py`, `quant.py`, two measurement runs, `NOTES.md`. Needs M1's ideas |
| M4 | Evaluation harness | Skeleton ready; learner's work open | Learner: `metrics.py`, `verdict.py`, five pilot runs, `NOTES.md`. Pilot dataset built and frozen |
| M5 | Baselines | In progress (assistant's part) | Done: decompiler input format (frozen), five models downloaded, one run config per model, draft exercises (`analysis.py`, 23 tests). Not done: load checks, the baseline runs, the analysis script, brief and notes. Also picks the M8 teacher candidate |
| M6 | Data pipeline at scale | Not started | |
| M7 | First fine-tune | Not started | |
| M8 | Distillation (four arms, local open-weight teacher) | Not started | |
| M9 | Ablations, quantisation and write-up | Not started | |

## Next action

Learner, in order:

1. `modules/m00_env/first_contact.py` (six functions, about an hour) and
   `modules/m00_env/NOTES.md`.
2. Module 1, following `modules/m01_tiny_transformer/BRIEF.md`: steps 1 to 8
   in `model.py` and `train.py`, then the two training runs (step 9), then
   `NOTES.md`.

3. Module 2, following `modules/m02_tokenisation/BRIEF.md`: steps 1 to 6
   can be done before Module 1; step 7 needs the Module 1 model.
4. Module 3, following `modules/m03_inference/BRIEF.md`: steps 1 to 6 in
   `inference.py` and `quant.py`, then the two measurement runs (step 7),
   then `NOTES.md`.

5. Module 4, following `modules/m04_eval/BRIEF.md`: steps 1 to 6 in
   `metrics.py` and `verdict.py`, then the five pilot runs (step 7), then
   `NOTES.md`. Steps 1 to 4 need nothing from earlier modules.

Assistant, when asked: review the learner's code (explain, do not rewrite),
give hints on a named step. When the learner has made the two Module 2
decisions (listing style, sequence budget): record them in PLAN.md section
13 and update assumption A4. If the style is not the default: remake the
pilot items (`./lab python -m asmlab.data.pilot --items` after changing the
style in `asmlab/data/pilot.py`), update the hashes in
`configs/datasets.yaml`, and re-run the baselines.

Modules 0 to 4 are built. Nothing the learner has to write has been
attempted yet. Module 5 (baselines) is mostly running things, not new
exercises. The owner's answers (2026-12-07): download the five suggested
models; no frontier model through an API for now.

Assistant, next, in this order (stopped here on 2026-12-07 at the owner's
request, before step 1):

1. Load check for each new model in a reference copy: chat template (Qwen3
   needs `enable_thinking: false`, set in its config but not yet seen
   working), first tokens of the two verdict words in each tokenizer
   (Phi-4-mini has a different tokenizer), peak VRAM on the longest
   prompts in the `both` format. Adjust `batch_tokens` in the configs.
   The 14B at 4-bit is expected to be tight in 12 GiB.
2. The baseline runs, in a reference copy (the real repository cannot
   score a run until the learner has written `metrics.py` and
   `verdict.py`): `./lab python -m asmlab.evalkit.run
   configs/eval/m05_*.yaml`. Each config runs the three input formats with
   the model loaded once. Reference numbers go in this file.
3. `modules/m05_baselines/analyse.py` (supplied code: per run, AUROC with
   an interval over functions, accuracy at a threshold chosen on other
   functions, calibration error; paired comparison of input formats),
   `BRIEF.md`, `NOTES.md`, and the run checks.

Still open from before: the Module 2 listing style, since every baseline
on assembly is re-run if it changes.

The most useful next step is still the learner doing the exercises: M6
onward depends on how they went.

To review or re-verify without a solution in the repository: copy the
repository to a scratch directory, fill in the TODOs there, and run the
tests in the copy with `ASMLAB_DATA` pointed somewhere else so reference
results never land in the learner's run directory.

## Environment facts (measured 2026-12-06)

| Item | Value |
|---|---|
| WSL distro | Debian 12 (bookworm), WSL2, user `dejadk` |
| GPU in WSL | RTX 3060, 12 GiB, driver 581.29 |
| RAM visible to WSL | 31 GB (default half of 64; raise in `.wslconfig` if needed) |
| Python | 3.12.16, managed by uv 0.13.13 (installed with pipx) |
| PyTorch | 2.15.0+cu132, CUDA available |
| Unicorn / Capstone | 2.1.4 / 5.0.7 |
| ARM GCC | arm-none-eabi-gcc 12.2.1, with newlib |
| Clang | 14.0.6 |
| transformers / accelerate / bitsandbytes | 5.26.0 / 1.16.0 / 0.50.2 |
| Module 3 model | Qwen2.5-Coder-0.5B-Instruct, in `~/.cache/huggingface` (988 MB) |
| Module 5 models | Qwen2.5-Coder 1.5B (2.9 GiB), 7B (15), 14B (28), Qwen3-4B (7.6), Phi-4-mini-instruct (7.2), same cache, about 60 GiB together. The WSL disk is a file on the C drive; 871 GB free after the download |
| Ghidra | 12.0.4, the owner's Windows install (path in `configs/tools.yaml`), started from WSL through `cmd.exe`. Java 21 is on Windows only; WSL has none |
| Ghidra work directory | `C:\Users\Julian\AppData\Local\asm-lab\ghidra` (Windows side; holds the decompile cache; separate from the owner's own Ghidra projects) |
| Environment path | `~/.venvs/asm-lab` |
| Data path | `~/asm-lab-data` |

System packages were installed with apt as the distro's root user:
`gcc-arm-none-eabi libnewlib-arm-none-eabi clang llvm`.

## Test state

- `modules/m00_env/tests/test_env.py`: 33 passed. Eight build configurations
  (Thumb-2 and A32, GCC and Clang, O0 and O2) compile, disassemble, and match
  a native run under emulation; GPU forward and backward pass works.
- `modules/m00_env/tests/test_first_contact.py`: 6 failing by design until
  the learner fills in the exercise. Verified passable with a reference
  solution that is not in the repository.

- `modules/m01_tiny_transformer/tests`: 45 failing by design and 3 skipped
  (the two training-run checks and the optional AdamW stretch) until the
  learner does the work. Verified with a reference solution in a scratch
  copy, since deleted: 48 passed, stable over three runs.

- `modules/m02_tokenisation/tests`: 18 failing by design and 1 skipped (the
  BPE training-run check). Verified with a reference solution in a scratch
  copy, since deleted: all pass.
- `modules/m00_env/tests/test_env.py` is now 41 tests (literal-pool check
  added), all passing.
- `modules/m03_inference/tests`: 43 failing by design and 3 skipped (the
  measurement-run checks). Verified with a reference solution in a scratch
  copy, since deleted: 46 passed.
- `modules/m04_eval/tests`: 16 passing (the pilot dataset checks, supplied
  code, three of them on the decompiler text), 47 failing by design, 6
  skipped (the run checks). Verified with a reference solution in a scratch
  copy, since deleted: 69 passed after the pilot runs.
- `modules/m05_baselines/tests`: 23 failing by design (thresholds, splits
  by function, bootstrap over functions, calibration). Verified with a
  reference solution in a scratch copy, since deleted: 23 passed. Draft:
  the module has no brief, notes or run checks yet.

## Module 4 reference measurements (this machine)

Pilot dataset, `~/asm-lab-data/data/pilot`, built in 4 min 40 s on 10
processes: 74 functions written, 74 kept; 378 variants tried, 269 kept, 29
never differed on any input, 80 unusable (fault, hang, or builds that
disagree). 1,076 T1 items, 592 T2 items. Hashes in `configs/datasets.yaml`.
Variants by kind: 128 operator, 115 constant, 26 boundary. T1 prompts with
the Qwen tokenizer: 189 to 2,229 tokens, median 485, 90th percentile 889.

T1 (reference metric code, seed 0):

| Run | Accuracy % | 95% interval | MCC | AUROC | 95% interval | Said EQUIVALENT % | Verdict mass |
|---|---|---|---|---|---|---|---|
| always-equivalent | 50.0 | 47.0 to 53.0 | 0.000 | 0.500 | 0.500 to 0.500 | 100.0 | |
| coin | 48.2 | 45.3 to 51.2 | -0.035 | 0.483 | 0.447 to 0.518 | 50.3 | |
| text-diff | 51.9 | 48.9 to 54.8 | +0.074 | 0.534 | 0.498 to 0.568 | 6.7 | |
| immediates | 54.6 | 51.7 to 57.6 | +0.093 | 0.565 | 0.532 to 0.600 | 47.4 | |
| qwen2.5-coder-0.5b | 50.0 | 47.0 to 53.0 | 0.000 | 0.543 | 0.509 to 0.578 | 100.0 | 0.85 |

T2: always answering 0 scores 11.0%; the most frequent answer scores
11.7%; qwen2.5-coder-0.5b scores 5.2% (3.7 to 7.3) with 29.9% parse
failures. The Qwen run takes about 100 s for both tasks.

What this says for later modules:

- The 0.5B model zero-shot is at chance on T1 (it answers EQUIVALENT every
  time, P between 0.65 and 0.84) and below the floor on T2. Any gain from
  fine-tuning will be easy to see; whether it is real understanding is what
  the controls and the held-out conditions are for.
- The `immediates` control (AUROC 0.565, 0.61 on constant variants) is the
  bar to beat, not 0.50. If M6 wants to lower it, add variants that keep
  the set of constants unchanged.
- "EQUIVALENT" starts with the single-letter token "E" in the Qwen
  tokenizer; "DIFFERENT" starts with "DIFF". Brief question 6 raises this.
  If the verdict words are changed, that is a new prompt version.
- Items from one function are correlated: 1,076 items, 74 functions. The
  intervals in the table treat items as independent and are too narrow. A
  cluster bootstrap over functions belongs in M6.

## Whole suite, nothing solved

182 failed, 57 passed, 13 skipped. The 57 are the Module 0 environment
tests (41) and the Module 4 dataset checks (16).

## Module 5 preparation: decompiler input format (reference, this machine)

Built with `./lab python -m asmlab.data.pilot --decompile`: 1,550 builds
(every build a T1 or T2 item shows), 6 Ghidra processes side by side,
about 6 minutes from nothing and 20 seconds when the cache is full. No
failures. 24 builds needed the return type declared. Output:
`~/asm-lab-data/data/pilot/decomp.jsonl`, hash in `configs/datasets.yaml`.
The T1 and T2 item files and their hashes are unchanged.

Of the 538 EQUIVALENT pairs, 30 decompile to identical text; of the 538
DIFFERENT pairs, none do (a dataset check enforces this).

T1 prompt length with the Qwen tokenizer; nothing exceeds the 4,096 limit:

| Input format | Median | 90th percentile | Longest |
|---|---|---|---|
| assembly | 485 | 889 | 2,229 |
| decompiler text | 382 | 680 | 1,618 |
| both | 776 | 1,417 | 3,491 |

T1 (reference metric code, seed 0; assembly rows repeated from Module 4):

| Run | Input | Accuracy % | MCC | AUROC | 95% interval | Said EQUIVALENT % | Verdict mass |
|---|---|---|---|---|---|---|---|
| text-diff | asm | 51.9 | +0.074 | 0.534 | 0.498 to 0.568 | 6.7 | |
| immediates | asm | 54.6 | +0.093 | 0.565 | 0.532 to 0.600 | 47.4 | |
| text-diff-decomp | decomp | 53.3 | +0.072 | 0.537 | 0.503 to 0.570 | 31.8 | |
| immediates-decomp | decomp | 57.2 | +0.161 | 0.619 | 0.583 to 0.653 | 71.6 | |
| qwen2.5-coder-0.5b | asm | 50.0 | 0.000 | 0.543 | 0.509 to 0.578 | 100.0 | 0.85 |
| qwen2.5-coder-0.5b-decomp | decomp | 50.0 | 0.000 | 0.559 | 0.524 to 0.591 | 100.0 | 0.86 |
| qwen2.5-coder-0.5b-both | both | 50.0 | 0.000 | 0.539 | 0.502 to 0.575 | 100.0 | 0.87 |

T2 exact match (most frequent answer scores 11.7%): assembly 5.2% with
29.9% parse failures; decompiler text 5.1% with 11.0%; both 6.6% with
11.5%. The three Qwen runs take about 4 minutes together.

What this says:

- The decompiler makes constants easier to compare: the `immediates`
  control rises from 0.565 to 0.619 (0.69 on constant variants). On
  decompiler text the bar to beat is 0.62, not 0.565.
- Text similarity stays near chance on decompiler text (0.537), so the
  decompiler does not give the answer away by tidying equivalent builds
  into the same text.
- The 0.5B model says EQUIVALENT to every item in all three formats.
  Showing it C instead of assembly does not help. The format comparison
  only becomes interesting with larger models.

Candidate models for the baselines (Hugging Face, all open to download
without a licence click-through; sizes are the full-precision download;
checked 2026-12-07; the list covers models known to the assistant, so
look for newer ones before deciding):

| Model | Licence | Download GiB | Fits 12 GiB VRAM |
|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct | Apache-2.0 | 2.9 | fp16 |
| Qwen2.5-Coder-3B-Instruct | Qwen research licence (non-commercial) | 5.7 | fp16 |
| Qwen2.5-Coder-7B-Instruct | Apache-2.0 | 14.2 | 4-bit |
| Qwen2.5-Coder-14B-Instruct | Apache-2.0 | 27.5 | 4-bit, tight |
| Qwen3-1.7B / 4B / 8B / 14B | Apache-2.0 | 3.8 / 7.5 / 15.3 / 27.5 | fp16 / fp16 / 4-bit / 4-bit, tight |
| Phi-4-mini-instruct | MIT | 7.1 | fp16 |
| SmolLM2-1.7B-Instruct | Apache-2.0 | 3.2 | fp16 |
| deepseek-coder-1.3b / 6.7b-instruct | DeepSeek licence | 2.5 / 12.6 | fp16 / 4-bit |
| granite-8b-code-instruct-4k | Apache-2.0 | 15.0 | 4-bit |
| llm4decompile-1.3b / 6.7b-v1.5 | MIT | 2.5 / 12.6 | fp16 / 4-bit |

Chosen by the owner and downloaded 2026-12-07: Qwen2.5-Coder 1.5B, 7B and
14B (same family as the Module 3 model at three sizes, so size is the only
thing that changes; the 7B or 14B is the Module 8 teacher candidate),
Qwen3-4B and Phi-4-mini (two other small models as student candidates).
Configs: `configs/eval/m05_*.yaml`. None has been loaded yet. Whether the
14B runs on long "both" prompts in 12 GiB is not measured.

## Module 3 reference measurements (this machine)

Model: Qwen2.5-Coder-0.5B-Instruct. Loss is on 30,000 characters of the
library corpus's validation text.

| Weights | Weights MiB | Peak VRAM MiB | Tokens/s | Loss per token | Loss per char |
|---|---|---|---|---|---|
| float32 | 1885 | 2501 | 24.4 | 1.616 | 1.009 |
| float16 | 942 | 1692 | 22.1 | 1.616 | 1.009 |
| bfloat16 | 942 | 1692 | 23.1 | 1.616 | 1.009 |
| 8-bit (bitsandbytes) | 601 | 1344 | 4.8 | 1.615 | 1.008 |
| 4-bit nf4 (bitsandbytes) | 430 | 1194 | 19.8 | 1.705 | 1.065 |

Key-value cache, 32 new tokens, float16: 1.2x faster at a 100-token prompt,
1.5x at 500, 3.3x at 2000; outputs identical. Test target: above 2x at the
longest prompt.

One forward pass: 256 tokens 0.05 s and 86 MiB extra; 1024 tokens 0.14 s
and 396 MiB; 4096 tokens 0.45 s and 1560 MiB.

Hand-written quantiser on the 168 linear weights in the 24 layers (72% of
parameters), loss per token against 1.616 unquantised:

| Bits | One scale per tensor | One scale per row |
|---|---|---|
| 8 | 1.649 | 1.614 |
| 6 | 1.879 | 1.647 |
| 5 | 7.020 | 1.674 |
| 4 | 18.740 | 1.907 |
| 3 | 15.683 | 7.497 |

Things the reference run showed that later modules should remember:

- Zero-shot, this model scores 1.01 nats per character on ARM assembly; the
  0.8M-parameter Module 1 model trained on the corpus scores 0.59.
- Asked yes/no whether a two-instruction function returns its argument
  unchanged, it answered "no" with probability about 0.74 for both
  `mov r0, r0; bx lr` and `adds r0, #1; bx lr`. Its verdict did not depend
  on the code. This is the failure the M4 harness must be able to detect
  (balanced classes, majority-class baseline).
- The model's shipped generation settings include a repetition penalty of
  1.05, applied silently by `generate`. Any harness code that uses the
  library's `generate` must set the generation settings explicitly.

## Module 2 reference measurements (this machine)

Tokens per instruction over the 4,295 library functions, by listing style:

| Tokenizer | default | hex immediates | no width suffix | branch labels | with addresses |
|---|---|---|---|---|---|
| characters | 15.75 | 16.59 | 15.46 | 15.81 | 20.50 |
| BPE trained on the corpus, 512 | 5.12 | 6.11 | 5.20 | 5.76 | 10.17 |
| BPE trained on the corpus, 2048 | 3.10 | 4.21 | 3.28 | 3.87 | 7.94 |
| GPT-2 | 10.35 | 11.28 | 10.06 | 10.38 | 12.99 |
| Qwen2.5-Coder | 10.04 | 10.82 | 9.89 | 10.05 | 13.82 |
| SmolLM2 | 11.11 | 11.90 | 10.82 | 11.21 | 14.47 |
| Phi-4-mini | 9.33 | 10.26 | 9.18 | 9.27 | 12.30 |
| DeepSeek-Coder | 10.98 | 11.77 | 10.68 | 11.07 | 14.55 |

With a real model's tokenizer the median function is about 190 tokens, the
90th percentile about 1,300, and about 87% of functions are short enough
for two to fit in 2048 tokens. This is library code, not the task's
functions; re-measure on Tier A in M6 and on decompiler text in M4.

Module 1 small model retrained on BPE tokens (reference, seed 0):

| Tokens | Loss per token | Chars per token | Loss per character | Time |
|---|---|---|---|---|
| characters | 0.593 | 1 | 0.593 | 90 s |
| BPE 512 | 1.445 | 2.96 | 0.488 | 87 s |
| BPE 2048 | 2.291 | 4.85 | 0.472 | 101 s |

Test target: BPE 512 below 0.56 per character.

The tokenizer list in `modules/m02_tokenisation/measure.py` is a starting
set from late 2024 and 2025 models. Refresh it with current candidates
when choosing base models in M5.

## Module 1 calibration (reference solution, this GPU, seed 0, fp32)

| Preset | Parameters | Time | VRAM | Best val | Final val | Final train | Target in tests |
|---|---|---|---|---|---|---|---|
| small | 0.8M | 89 s | about 1 GB | 0.592 | 0.592 | 0.593 | best val < 0.70 |
| medium | 10.8M | 22 min | 5 GB | 0.472 (step 2500) | 0.539 | 0.209 | best val < 0.52 |

The medium preset overfits the 4.2 MB corpus on purpose: validation loss
turns upward after step 2500 while training loss keeps falling. Question 5
in the brief is about this. Do not "fix" the preset.

Corpus: `~/asm-lab-data/data/libcorpus`, 4,295 functions (3,827 train, 468
val, split by function name), 58 distinct characters, built from newlib's
libc and libm for thumb/v7e-m, thumb/v6-m and arm/v5te.

## Known issues and things to carry forward

- Fixed: literal pools are now emitted as `.word` lines, using the ELF
  mapping symbols (`$t`, `$a`, `$d`).
- Fixed: one listing path. The library corpus and compiled functions both
  go through objdump (`asmlab/listing/objdump.py`) and
  `asmlab/listing/format.py`. The Capstone path in
  `asmlab/listing/disasm.py` is used only by the Module 0 tests.
- Literal-pool loads appear as `ldr r3, [pc, #40]` with the `.word` lines
  at the end of the function; the value is not shown inline as PLAN section
  7 first proposed. Same in the corpus and the task. Revisit with the M2
  style decision.
- Not built yet: T3 items, the API backend (only if the owner wants a
  frontier model in the baselines). llama.cpp is an M9 topic; larger
  models in M5 are loaded 4-bit through the Hugging Face backend
  (`four_bit: true` in a run config).
- Decompiler text: 16 of 1,550 builds carry Ghidra's "Removing unreachable
  block" warning comment above the signature. Left in: it is what Ghidra
  prints. 24 builds needed the return type declared (`return_forced` in
  `decomp.jsonl`).
- Changing `asmlab/listing/ghidra_scripts/AsmlabDecompile.java` changes
  the cache key of every build, so the next `--decompile` redoes all of
  them (about 6 minutes) and the `decomp` hash must be updated.
- The pilot is a development set of functions written for this project. It
  is not the frozen test set of PLAN section 6; that is M6.
- Clang at O2 turns `clamp_add` into `qadd; bx lr`. Useful reminder for the
  dataset: equivalent functions can differ enormously in length across
  compilers.
- The emulator creates a fresh machine per call. Fine now; revisit for speed
  in M6.
- Training is plain fp32 with no mixed precision or compilation, to keep the
  learner's code free of hidden machinery. Module 3 measures half precision
  at inference only; mixed-precision training is a Module 7 topic and would
  roughly halve the Module 1 medium run's time.
- `modules/m01_tiny_transformer/tests/helpers.py` is shared by later
  modules' "written by hand" tests (`names_used`, `attributes_used`).
- The library corpus is small. If a later module needs more Tier B text,
  add more multilib variants or libstdc++ in `asmlab/data/libcorpus.py`.
## Log

- 2026-12-06: Plan written (v1), then updated (v2): 32-bit ARM only, learner
  writes ML code only, repository at `C:\Users\Julian\git\learn-ml`.
- 2026-12-06: Module 0 environment built and verified. Exercise handed to
  the learner.
- 2026-12-06: Plan v3. Module 8 reworked into true distillation from a local
  open-weight teacher (four student arms); quantisation of the student added
  to Module 9. Reason: the learner's goal is compressing an open-weight model
  onto one task, which v2 did not really test.
- 2026-12-06: Module 1 skeleton built and verified: corpus builder, model
  and training skeletons, 48 tests in nine steps plus a stretch, brief with
  eight questions, targets calibrated on the GPU. Module 0 exercise not yet
  attempted by the learner.
- 2026-12-06: First commit (9909366): plan, environment, Modules 0 and 1.
- 2026-12-06: Module 2 skeleton built and verified: BPE exercise (18 tests),
  NumPy reference BPE, token measurement across five real tokenizers and
  five listing styles, BPE language-model experiment, brief with seven
  questions and two decisions. Literal-pool fix and listing styles added to
  `asmlab`. Committed as ee55158.
- 2026-12-06: Plan v4. Reframed as Phase 1 (Modules 0-9) of two toward the
  owner's end goal; section 12 is now a staged Phase 2 outline with gates.
- 2026-12-06: Module 3 skeleton built and verified: hand-written inference
  over Qwen2.5-Coder-0.5B-Instruct (logits, softmax, greedy, top-k and
  top-p sampling, key-value cache, answer probabilities), hand-written
  quantiser, 46 tests in seven steps, benchmark and quantisation-sweep
  scripts, an interactive `play` script, brief with nine questions.
  llama.cpp moved from M3 to M9. Committed as 181f48d.
- 2026-12-06: Module 4 skeleton built and verified: pilot dataset and its
  builder (source variants, 20-build matrix, emulation checked against a
  native run, buffer arguments), `asmlab/evalkit` (frozen-dataset loader,
  prompts, four controls, Hugging Face backend, runner, report with slices
  and paired comparison), metric and verdict exercises with 47 tests, 13
  dataset checks, 6 run checks, brief with nine questions. The real build
  gave the same hashes as an independent scratch build. Decompiler
  input, T3 and the other backends deferred (PLAN section 13). Committed
  as 0395061.
- 2026-12-07: Module 5 preparation. Decompiler text added as an input
  format using the owner's Windows Ghidra 12.0.4 from WSL (owner's
  choice; nothing installed): headless script and batch driver with a
  content-hash cache, 1,550 builds decompiled with no failures and frozen
  in `decomp.jsonl`, prompts for three input formats, the two surface
  controls on decompiler text, 4-bit loading in the Hugging Face backend,
  three new dataset checks. The 0.5B model was run in all three formats in
  a reference copy. Ghidra misread two `pop {pc}` returns as table jumps;
  fixed in the script and all builds decompiled again.
- 2026-12-07: Owner chose the five baseline models and no frontier model.
  Models downloaded. Runner can now run several input formats with the
  model loaded once (`input_formats:` in a config) and records peak VRAM;
  chat-template switches can be set per model (`chat_args:`). Draft
  Module 5 exercises written (`modules/m05_baselines/analysis.py`, 23
  tests). No model beyond the 0.5B has been loaded or run yet.
