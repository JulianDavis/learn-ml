# Status

Read with PLAN.md at the start of every session. Update before ending one.

## Modules

| # | Module | State | Notes |
|---|---|---|---|
| M0 | Environment and first contact | Environment done; exercise open | Learner: `first_contact.py` and `NOTES.md` |
| M1 | Tiny transformer from scratch | Skeleton ready; learner's work open | Learner: `model.py`, `train.py`, two training runs, `NOTES.md` |
| M2 | Tokenisation for code | Skeleton ready; learner's work open | Learner: `bpe.py`, measurements, `NOTES.md` with two decisions. Step 7 needs M1 |
| M3 | Inference internals | Not started | |
| M4 | Evaluation harness | Not started | Install Ghidra here |
| M5 | Baselines | Not started | Also picks the M8 teacher candidate (7-14B, open weights) |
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

Assistant, when asked: review the learner's code (explain, do not rewrite),
give hints on a named step. When the learner has made the two Module 2
decisions (listing style, sequence budget): record them in PLAN.md section
13, update assumption A4, and apply the chosen style to the Capstone
listing path (`asmlab/listing/disasm.py`), which still prints absolute
branch targets. Then build Module 3 (inference internals), which needs a
small open model chosen and downloaded.

Do not build further ahead than Module 3 before the learner has worked
through Modules 0 and 1: the difficulty of later exercises should be set
from how those went.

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
- Two listing paths exist. The library corpus goes through objdump text and
  `asmlab/listing/format.py` (styles, function-relative branch targets).
  Linked ELFs go through Capstone in `asmlab/listing/disasm.py`, which still
  prints absolute branch targets and has no styles. Unify them after the
  learner's Module 2 decision, before M4.
- Clang at O2 turns `clamp_add` into `qadd; bx lr`. Useful reminder for the
  dataset: equivalent functions can differ enormously in length across
  compilers.
- The emulator creates a fresh machine per call. Fine now; revisit for speed
  in M6.
- Training is plain fp32 with no mixed precision or compilation, to keep the
  learner's code free of hidden machinery. Mixed precision is a Module 3 or
  Module 7 topic and would roughly halve the medium run's time.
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
  `asmlab`. Not yet committed.
- 2026-12-06: Plan v4. Reframed as Phase 1 (Modules 0-9) of two toward the
  owner's end goal; section 12 is now a staged Phase 2 outline with gates.
