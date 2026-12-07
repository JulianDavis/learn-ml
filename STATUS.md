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
| M5 | Baselines | Not started | Starts with: Ghidra install (needs the owner's OK, PLAN Q5), decompiler input format, llama.cpp and API backends. Also picks the M8 teacher candidate (7-14B, open weights) |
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
exercises, and it needs three decisions from the owner first:

- May Ghidra and a Java runtime be installed in WSL (PLAN Q5)?
- Which models to download for the baselines (several GB each), and
  whether a frontier model is called through an API (needs a key and falls
  under the $50 cap in PLAN section 3).
- The Module 2 listing style, since every baseline is re-run if it changes.

Do not start M5 without those. The useful next step is the learner doing
the exercises: M6 onward depends on how they went.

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
- `modules/m04_eval/tests`: 13 passing (the pilot dataset checks, supplied
  code), 47 failing by design, 6 skipped (the run checks). Verified with a
  reference solution in a scratch copy, since deleted: 66 passed after the
  five pilot runs.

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

159 failed, 54 passed, 13 skipped. The 54 are the Module 0 environment
tests (41) and the Module 4 dataset checks (13).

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
- Not built yet: decompiler input format (needs Ghidra), T3 items, the
  llama.cpp and API backends.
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
  input, T3 and the other backends deferred (PLAN section 13). Not yet
  committed.
