# asm-lab: design plan

The goal is a local model that excels at reverse engineering, low-level and
embedded code, and review of binaries. Phase 1 (Modules 0-9) teaches LLM
fundamentals and proves the method on one narrow, measurable skill. Phase 2
(section 12) widens and scales it toward the goal.

- Status: v4, 2026-12-06 (32-bit ARM only; learner writes ML code only;
  Module 8 is true distillation from an open-weight teacher; plan framed as
  Phase 1 of two toward the end goal)
- Owner: Julian
- This file is the source of truth for future sessions. Progress lives in
  `STATUS.md` (created in Module 0). Decisions are appended to section 13.

---

## 1. How to use this document (read first in every session)

1. Read this file and `STATUS.md`.
2. Work on exactly one module per session unless told otherwise.
3. Follow the teaching contract in section 4. Do not write code the learner is
   meant to write.
4. Before ending a session: update `STATUS.md`, append any decision to
   section 13, and note anything that contradicts this plan in section 14.
5. If a measurement disagrees with an assumption here, the measurement wins.
   Fix the plan, do not work around it.

---

## 2. Goals and non-goals

### The goal

A model the owner can run and control that excels at reverse engineering,
low-level and embedded code comprehension, and review of binaries. Every
choice in this plan is judged by whether it moves toward that.

It is reached in two phases:

- Phase 1, Modules 0-9 (about four months): learn how these models work, and
  prove the whole method end to end on one narrow skill, reading a single
  32-bit ARM function and judging what it does. Small on purpose: on a 12 GB
  GPU, with everything still to learn, a narrow target is the only kind
  where a result can be trusted and a mistake is cheap.
- Phase 2, section 12: widen the skill, scale the model, and add tool use,
  reusing the Phase 1 harness, data pipeline and findings. This is where the
  model becomes useful for real work.

Phase 1 does not deliver the goal. It delivers what Phase 2 cannot start
without: an evaluation that can be trusted, a data pipeline with ground
truth, and measured answers on which training and distillation techniques
work in this domain.

What to expect at the end, stated plainly: a local specialist can match or
beat much larger general models on narrow, high-volume, well-defined
analysis, and it runs offline on material that cannot leave the building.
Open-ended reasoning across a whole unfamiliar binary is where the largest
general models are likely to stay ahead. Phase 2 measures where that line
falls instead of assuming it.

### Goals of Phase 1

- G1. Understand how LLMs work at the level of being able to implement a small
  one, run inference by hand, and explain a training curve.
- G2. Build a trustworthy, automated evaluation of "does the model understand
  what this assembly does".
- G3. Fine-tune a 1-3B open-weight model on a 12 GB GPU and measure the change
  against that evaluation.
- G4. Compress a larger open-weight model's ability on this task into a
  smaller one by distillation, and measure what each form of distillation
  buys: matching the teacher's output probabilities (possible only with open
  weights), training on its written explanations, and using the teacher in
  place of ground-truth labels altogether. Then measure what quantising the
  student costs.
- G5. Finish with a results table that says which techniques worked and which
  did not, including negative results.

### Not in Phase 1

- Multi-function and whole-binary reasoning (Phase 2, stage 1).
- Larger models than the local GPU can train (Phase 2, stage 2).
- Tool use, such as driving Ghidra (Phase 2, stage 3).
- Other architectures (Phase 2, stage 1).

### Not in either phase

- Cleaning up or rewriting decompiler output.
- Training a foundation model from scratch beyond the toy in Module 1.

---

## 3. Constraints and fixed facts

### Hardware

| Part | Value | Consequence |
|---|---|---|
| GPU | RTX 3060, 12 GB | 1-3B models train comfortably with QLoRA; 7-8B is tight |
| CPU | Xeon E5-1650 v4, 6c/12t | Corpus builds are slow but workable |
| RAM | 64 GB DDR4 ECC | Large models can spill to RAM for slow inference |
| Disk | 2 TB NVMe + 1 TB SATA SSD | Keep datasets and checkpoints on the NVMe |
| Board | ASUS X99-E WS, 40 PCIe lanes | A second GPU is a clean later upgrade |
| OS | Windows 10 build 19045, WSL2 Debian 12 | GPU passthrough works; WSL sees 31 GB RAM by default |

### Working assumptions

- A1. Target: 32-bit ARM only (confirmed 2026-12-06). Thumb-2 for Cortex-M4
  is the primary build; A32 (ARM mode, ARMv7-A) is a second instruction set
  used for the transfer experiment. No AArch64, no MIPS.
- A2. Unit of analysis: one function, no callers, no external context.
- A3. Integer-only functions at first. No floating point.
- A4. Sequence budget of about 2048 tokens per training example on a 3B model.
  Module 2 measures whether this is realistic.

### Budget caps (soft, revisit at each gate)

| Item | Cap |
|---|---|
| API calls for baselines (Module 5) | $50 |
| Teacher data (Module 8) | $0 if the teacher runs locally; $100 cap if an API teacher is used for explanations |
| Rented GPU time (Modules 8-9, optional) | $100 |
| Hardware | $0 until Module 7 shows VRAM is the limiting factor |

---

## 4. Teaching contract

The point is for the learner to understand deep learning, not for the
repository to fill up. The learner's time goes only to work that teaches
ML. Everything else is supplied.

| Kind of code | Who writes it |
|---|---|
| Core ML concepts: attention, training loop, sampling, LoRA wiring, the metric code | Learner, from a skeleton with failing tests |
| Domain code with no ML content: emulator harness, compile driver, disassembly handling | Assistant |
| Plumbing: CLI glue, config loading, file layout, dataset bookkeeping | Assistant |
| Reviews | Assistant reviews learner code; explains, does not silently rewrite |

Each module ships as:

- `BRIEF.md`: what it teaches, background reading, tasks, acceptance criteria,
  and three to five questions the learner answers in writing.
- A skeleton with failing tests. The module is done when the tests pass and
  the written answers are in `NOTES.md`.
- A short retrospective line in `STATUS.md`.

The learner is an experienced C developer and reverse engineer. Skip
explanations of assembly, calling conventions, compilers and emulation. Do not
skip explanations of linear algebra, optimisation, or ML tooling conventions.

---

## 5. Repository layout

```
learn-ml/              C:\Users\Julian\git\learn-ml, /mnt/c/... from WSL
  PLAN.md              this file
  STATUS.md            module status, dated log, current blockers
  pyproject.toml       one environment for everything (uv)
  lab                  wrapper: ./lab <command> runs it in the environment
  asmlab/              shared library, grows as modules complete
    listing/           disassembly and decompiler text normalisation
    exec/              emulator harness for running target functions
    build/             compile matrix driver
    data/              corpus, splits, pair construction
    evalkit/           tasks, prompts, backends, metrics, reports
    train/             fine-tuning entry points
  modules/
    m00_env/ ... m09_ablations/    BRIEF.md, skeleton, tests, NOTES.md
  configs/             YAML for builds, eval runs, training runs
  results/             results.jsonl and generated tables (committed)
  docs/teachers.md     licence and terms record for any teacher model

~/asm-lab-data/        inside WSL, not in the repository (ASMLAB_DATA)
  build/               compiler output
  data/                raw sources, datasets
  runs/                checkpoints, logs, raw model outputs
```

Rules:

- Everything runs inside WSL2 (Debian 12) through the `./lab` wrapper.
- Source lives on the Windows side so it can be edited from Windows. The
  Python environment (`~/.venvs/asm-lab`) and all bulky or build-heavy files
  (`~/asm-lab-data`) live on the Linux filesystem, because `/mnt/c` is slow.
- Every eval and training run is launched from a config file and writes one
  line to `results/results.jsonl` containing the config hash, git commit,
  dataset hash, seed and metrics. No result exists unless it is in that file.
- Frozen test sets are identified by content hash. Changing one is a decision
  that goes in section 13.

---

## 6. The measurable target

"Understands assembly" is measured through three tasks. All take a function
listing as input. The listing is one of: assembly only, decompiler output
only, or both.

### T1. Equivalence judgement (primary metric)

- Input: two listings, A and B.
- Output: `EQUIVALENT` or `DIFFERENT`.
- Positive pairs: the same source function built under two different
  configurations (compiler, optimisation level). Half of them use a variant
  as that source function, so that variants appear in both classes and
  "this listing looks like a variant" is not a clue.
- Negative pairs: the source function and a small semantic variant of it
  (operator swap, changed constant, shifted boundary, as in mutation testing),
  kept only if execution shows the two produce different results on at least
  one input.
- Both members of every pair, positive or negative, come from different build
  configurations. Otherwise a plain text diff solves the task.
- Balanced 50/50. Chance is 50%. Each negative pair has a positive twin on
  the same two build configurations, so build settings carry no information
  about the label.
- The bar to beat is not 50% but the best shallow control. On the pilot
  that is comparing the constants in the two listings: AUROC 0.565.
- Metrics: accuracy, Matthews correlation, and AUROC from the probability the
  model puts on each verdict token (Module 3 teaches how to read that).
- Reported per difficulty tier: by optimisation gap, by function length, by
  kind of variant.

### T2. Output prediction (secondary metric)

- Input: one listing plus concrete argument values.
- Output: the return value as an integer.
- Ground truth: executing the actual compiled target code in the emulator.
- Metric: exact match. Also report the "most frequent answer" baseline, since
  many functions return 0 or 1.
- Inputs are chosen to exercise different paths through the function, not
  sampled blindly.

### T3. Conformance to a description (transfer check, never trained on)

- Input: a one or two sentence description plus one listing.
- Output: `CONFORMS` or `DOES_NOT_CONFORM`, plus a one-line reason.
- Size: 100-200 items, each checked by hand.
- Purpose: to see whether gains on T1 and T2 carry over to something closer to
  real review work. Scored on the verdict; reasons are read, not scored.

### Splits and statistics

- Split by source project, never by function. Near-duplicate functions
  (same normalised source hash) are removed across splits.
- Train, dev and test. All tuning uses dev. Test is run rarely and on purpose.
- Test size target: 1000 items for T1 and 1000 for T2. At that size a 95%
  interval on accuracy is roughly plus or minus 3 points, so differences
  smaller than that are not findings.
- Held-out conditions for generalisation: one compiler and optimisation
  combination, and the second instruction set (A32), are excluded from
  training in at least one experiment.

### Output handling

- Fixed prompt template per task, versioned in `asmlab/evalkit/prompts/`.
- Strict parsing. An answer that does not parse counts as wrong and is
  reported separately as a parse-failure rate.

---

## 7. Ground truth pipeline

```
source projects
   -> function extraction and filtering        (asmlab/data)
   -> variants for negative pairs              (asmlab/data)
   -> compile matrix                           (asmlab/build)
   -> listings: disassembly, decompiler text   (asmlab/listing)
   -> execution and differential testing       (asmlab/exec)
   -> pair and item construction, splits       (asmlab/data)
   -> frozen datasets with content hashes
```

### Source corpus

Two tiers:

- Tier A, executable: self-contained functions whose arguments are integers
  or pointer-plus-length buffers, returning an integer, with no globals and no
  calls outside the translation unit. These feed T1 and T2.
- Tier B, broad: anything that compiles for the targets. Used for the toy
  model in Module 1 and the tokenisation measurements in Module 2.

Candidate sources to assess in Module 6 (check availability and licence
before use): existing executable-function datasets such as ExeBench and
AnghaBench, and permissively licensed embedded-relevant libraries such as
newlib or picolibc, musl, zlib, mbedTLS, littlefs, lwIP, libtommath, CMSIS.

### Compile matrix

| Axis | Values |
|---|---|
| Compiler | GCC, Clang |
| Optimisation | O0, O1, O2, Os, O3 |
| Target | Cortex-M4 Thumb-2, ARMv7-A A32 (both `arm-none-eabi`, soft float) |

### Listings

- Assembly from Capstone or objdump, normalised: no absolute addresses, local
  labels for branch targets, literal pool values shown inline. The exact
  format is decided in Module 2 from token counts.
- Decompiler text from Ghidra in headless mode: Ghidra's own output,
  unmodified apart from whitespace. Five things are set up in Ghidra first,
  because our single-function builds differ from a function inside a real
  image in ways that would hide what it computes (details at the top of
  `asmlab/listing/ghidra_scripts/AsmlabDecompile.java`): the function is
  renamed `func`; it gets the ordinary calling convention, not the
  program-entry one; code memory is treated as read-only so literal-pool
  constants show as values; if Ghidra infers no return value, a 32-bit
  one is declared and the function decompiled again; and every computed
  jump is marked as a return (these functions have no jump tables, and
  Ghidra otherwise misreads some `pop {pc}` returns as table jumps).
- Ghidra is the owner's existing Windows install, driven from WSL
  (`configs/tools.yaml`). No second install.

### Execution

- Function-level emulation with Unicorn: map the code, set up a stack, place
  arguments per the AAPCS, run to a sentinel return address, read the result.
- Instruction-count limit to catch non-termination.
- Cross-check against the same source compiled and run natively. Any function
  where the two disagree is discarded, since that signals undefined or
  implementation-defined behaviour.
- A variant is kept as a negative only if some input produces a different
  result. Variants that never differ are discarded, not relabelled as
  positives.

---

## 8. Evaluation harness design

- One interface, three backends: local Hugging Face model (built in M4),
  local llama.cpp server and remote OpenAI-compatible API (built in M5).
  Controls that are not models (always one answer, a coin, text similarity,
  shared constants) use the same interface and run with every dataset.
- A run is defined by: task, dataset hash, input format, prompt version,
  model identifier, decoding settings, seed.
- Raw model outputs are stored under `runs/` so any score can be re-derived.
- The report command produces a table from `results/results.jsonl` with
  confidence intervals. That table is the deliverable of Modules 5, 7, 8, 9.
- The metric code has its own unit tests with hand-computed expected values.

---

## 9. Modules

Time is part-time evenings. Total is roughly four months.

### M0. Environment (one evening)

- Build: WSL2 Debian, GPU visible in PyTorch, uv environment, ARM cross
  toolchains (GCC and Clang), Capstone, Unicorn, repository skeleton,
  `STATUS.md`. Ghidra is deferred to M4, the first module that needs it.
- Supplied by the assistant: all of it. The learner's part is a short first
  contact with PyTorch tensors and autograd.
- Done when: the M0 tests compile one C function for Thumb-2 and A32 with
  both compilers, disassemble it, run it in Unicorn with results matching a
  native run, and run one forward and backward pass on the GPU.

### M1. Tiny transformer from scratch (1-2 weeks)

- Teaches: tensors, embeddings, self-attention, residual stream, layer norm,
  cross-entropy loss, AdamW, the training loop.
- Build: a character-level decoder-only model in plain PyTorch, trained on
  disassembly of the toolchain's own newlib libraries (4.6 MB, three
  instruction sets, built by `asmlab/data/libcorpus.py` with no downloads).
  Two presets: small (0.8M parameters) and medium (about 10M).
- Learner writes: cross-entropy, layer norm, attention, the transformer
  block, the model's forward pass, generation, batching, the learning-rate
  schedule and the training loop. Optional stretch: AdamW by hand.
- Supplied: parameter declarations and initialisation, the corpus and
  character tokenizer, the command line, 46 tests in nine steps.
- Checks: loss at initialisation is close to ln(vocabulary size); the model
  can overfit a single batch; validation loss falls below a threshold set in
  the brief; sampled output looks like plausible assembly.
- Written questions cover: what the attention mask does, why the residual
  path matters, what the loss number means.

### M2. Tokenisation for code (a few evenings)

- Teaches: byte-pair encoding, why vocabulary shapes cost.
- Build: a BPE tokeniser by hand (learner); a measurement script comparing
  characters, the learner's BPE and the tokenisers of real models on the
  library corpus (supplied); the Module 1 model retrained on BPE tokens.
- Measure: tokens per instruction, tokens per function, share of functions
  fitting in 1024, 2048 and 4096 tokens alone and in pairs, and the effect
  of five listing styles (`asmlab/listing/format.py`).
- Not measured here: decompiler text, which waits for Ghidra in M4, and
  Tier A functions, which do not exist until M6. Re-run the measurement on
  both when they do.
- Output: a decision on listing format and on assumption A4, recorded in
  section 13.

### M3. Inference internals (1 week)

- Teaches: logits, softmax, temperature, top-p, the key-value cache,
  quantisation, context limits.
- Model: Qwen2.5-Coder-0.5B-Instruct (494M parameters, Apache 2.0, not
  gated). Small enough that every experiment takes seconds.
- Build: a generation loop written by hand over that model; greedy,
  temperature, top-k and top-p sampling; the key-value cache; reading the
  probability of specific answer tokens; a symmetric integer quantiser
  written by hand (one scale per tensor, one scale per row).
- Measure: memory, tokens per second and loss on assembly at float32,
  float16, bfloat16, 8-bit and 4-bit (the last two through bitsandbytes);
  cached versus uncached generation; cost of a forward pass as context
  grows; loss against bit width for the hand-written quantiser.
- Done when: the hand-written loop matches the library's greedy output token
  for token, and the measurements are run.
- Not here: llama.cpp and GGUF. They are a deployment format, taught in M9
  where the trained student is quantised.

### M4. Evaluation harness (2 weeks) -- the module the project depends on

- Build: the rest of `asmlab/exec` and `asmlab/listing` (buffer arguments,
  one objdump-based listing path), single-token source variants, a pilot
  dataset (74 functions, 269 variants, 20 builds each; 1,076 T1 items and
  592 T2 items), prompts, control models, a local Hugging Face backend, the
  runner, the results table.
- Learner writes: the metric code (accuracy, Matthews correlation, AUROC,
  Wilson and bootstrap intervals, the paired bootstrap) and the code that
  turns a batch of logits into verdict probabilities. The emulator, build
  and dataset code is supplied.
- Done when: the pilot runs end to end on one local model; a deliberately
  broken model (always answers `EQUIVALENT`) scores exactly chance; a text-diff
  heuristic scores near chance on T1, showing the task does not leak through
  surface features.
- Moved out: decompiler text as an input format (Ghidra headless) is built
  at the start of M5, where input formats are first compared; it needs
  Ghidra and a Java runtime installed. The llama.cpp and remote-API
  backends are also built in M5, when a model first needs them. T3 items
  are written before M7.

### M5. Baselines (a few evenings)

- Built first (done): decompiler text as an input format, frozen beside the
  pilot items; prompts for the three formats (assembly, decompiler text,
  both); the surface controls on decompiler text; 4-bit loading in the
  Hugging Face backend for the larger models.
- Run: six open models on the pilot, across the three input formats:
  Qwen2.5-Coder 0.5B, 1.5B, 7B and 14B (one family at four sizes), Qwen3-4B
  and Phi-4-mini. No frontier model for now (owner's decision, section 14).
- Include at least two open-weight models in the 7-14B range that fit on the
  GPU at 4-bit. The best of them is the teacher candidate for M8. They load
  through the Hugging Face backend with 4-bit weights (as in M3); no
  llama.cpp backend is needed here.
- Learner writes (planned, small): choosing the decision threshold on one
  half of the functions and reporting accuracy on the other half, since at
  a fixed 0.5 a biased model's accuracy says nothing; and a bootstrap that
  resamples functions, not items, since items from one function are
  correlated. Both answer weaknesses found in M4.
- Output: first results table, base model shortlist and teacher candidate
  with licences checked, and a go or no-go on the task. If every model is
  near ceiling the task is too easy. If even the largest model is near
  chance, either the task is hard zero-shot or the data is broken, and
  without a frontier model as a reference the two cannot be told apart
  from scores alone: read items by hand, and reconsider Q7.

### M6. Data pipeline at scale (2-3 weeks)

- Build: the full pipeline of section 7, project-level splits, deduplication,
  frozen dev and test sets with hashes, a training set an order of magnitude
  larger.
- Done when: dataset statistics are written up; the leak checks from M4 pass
  on the full test set; baselines from M5 are re-run on the frozen test set.

### M7. First fine-tune (1-2 weeks)

- Teaches: low-rank adaptation, 4-bit loading, learning-rate schedules,
  overfitting, reading training and validation curves.
- Build: QLoRA training with Hugging Face `transformers` and `peft`, kept
  explicit so nothing is hidden behind a wrapper.
- Starting point, to be tuned on dev: rank 16, alpha 32, learning rate 2e-4,
  4-bit weights, gradient checkpointing, sequence length from M2.
- Learner writes: the LoRA layer once by hand on the M1 model before using
  the library version.
- Done when: a fine-tuned model is scored on the frozen test set and the
  result, better or worse, is in the table.

### M8. Distillation (2-3 weeks)

- Teaches: knowledge distillation. Soft targets, temperature, the KL
  divergence loss, why a teacher's full probability distribution carries
  more than its top answer, and the difference between distilling from
  weights and distilling from text.
- Question: how much of a larger open-weight model's ability on this task
  can be moved into a 1-3B student, and by which route?

Teacher:

- An open-weight model in the 7-14B range, run 4-bit on the local GPU,
  chosen from the M5 baselines. Open weights are required: the soft-label
  arms need the teacher's logits, which no API gives in full.
- Licence gate before any teacher output is generated: the model's licence
  permits training on its outputs. Record model, licence, link and date in
  `docs/teachers.md`. The same gate applies to any API teacher.
- Quality gate: the teacher must beat the M7 student on the dev set. A
  teacher no better than the student has nothing to teach, and the
  experiment would be uninformative. If no local teacher passes, fine-tune
  the teacher first (QLoRA; rented GPU within the budget cap if 12 GB is not
  enough), and record that the teacher was itself trained on ground truth.

Students, all from the same base model, same training items, same number of
steps, scored on the same frozen test set:

| Arm | Trained on | What it tells you |
|---|---|---|
| A | Ground-truth labels only (the M7 model) | Baseline |
| B | Ground-truth labels plus teacher soft labels | Whether matching the teacher's probabilities adds anything to labels |
| C | Teacher soft labels only, no ground truth | What distillation gives when labels do not exist, which is the usual case outside this benchmark |
| D | Ground-truth labels plus teacher explanations | Whether written reasoning helps (the text-only route, the kind an API teacher allows) |

Mechanics:

- Soft labels for T1: run the teacher once over the training set and store
  its probability for each verdict token. The student's loss is the KL
  divergence to that distribution at temperature T, mixed with ordinary
  cross-entropy on the true label by a weight alpha. Arm C sets alpha so only
  the teacher term remains.
- Soft labels for T2 (optional): store the teacher's top-k token
  probabilities at each answer position and match those.
- Explanations for arm D: generate for training items; keep only
  explanations that end at the correct verdict.
- Temperature and alpha are tuned on dev, never on test.

Who writes what:

- Learner: the distillation loss (KL with temperature, the alpha mix), first
  as a small exercise on the M1 model with a slightly larger M1 model as its
  teacher, then in the real training loop.
- Assistant: teacher inference and the soft-label cache, explanation
  generation and filtering, run configs.

Done when: all four arms are in the results table with intervals, plus the
teacher's own score, so each student can be read as a fraction of the gap
between baseline and teacher.

### M9. Ablations and write-up (ongoing, then one week)

- Experiments, each one row in the table:
  - Input format: assembly, decompiler text, both.
  - Model size: about 1B versus about 3B; optionally one rented run at 7B+.
  - Training set size: 10%, 30%, 100%.
  - Generalisation: held-out build configuration; train on Thumb-2 and
    test on A32.
  - Single-task versus joint training on T1 and T2.
  - Quantisation as compression: the best student scored at full precision,
    8-bit and 4-bit, with size on disk, VRAM and tokens per second beside
    each score. Includes converting the student to GGUF and running it
    under llama.cpp (moved here from M3).
  - Size reduction achieved: best student versus teacher, as accuracy
    retained per parameter and per gigabyte.
- Output: `RESULTS.md` with the table, what worked, what did not, and what
  that implies for Phase 2: which stage gates are met, and a first draft of
  Phase 2's modules.

### Dependency order

M0 -> M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7 -> M8 -> M9.
M1-M3 are fundamentals and could be reordered. M4 must precede everything
after it. Nothing is trained for the capstone before M5's go decision.

---

## 10. Success criteria

Set now, before any training, so they cannot drift:

- S1. The harness passes its own sanity checks (constant-answer model at
  chance, text-diff heuristic near chance).
- S2. The fine-tuned model beats its own base model on frozen T1 by more than
  the confidence interval.
- S3. The gain shows up on T3, which was never trained on. If it does not, the
  model learned the benchmark and not the skill, and that is reported as such.
- S4. The final table states where the fine-tuned model stands against the
  frontier baseline, whatever the answer is.
- S5. The distillation arms are compared against the baseline student and
  the teacher on the same test set, and the write-up states which route
  helped, by how much, and what the quantised student retained. "Soft labels
  added nothing over ground truth" is a valid finding.
- S6. The learner can explain each technique used and why each result came
  out the way it did.

A negative result on S2 or S3 with a sound harness still counts as a
successful project.

---

## 11. Risks

| Risk | How it is handled |
|---|---|
| Train and test share code | Project-level splits, source-hash deduplication |
| Model learns compiler fingerprints, not behaviour | All pairs cross-configuration; held-out configuration and architecture experiments |
| Negative pairs detectable from surface features | Text-diff heuristic must score near chance (M4, M6) |
| Variants that do not change behaviour | Kept only when execution shows a difference |
| Undefined behaviour corrupts ground truth | Emulator versus native cross-check, discard on disagreement |
| Functions too long for 12 GB | M2 measures this early; length-bucketed reporting; rented GPU as fallback |
| Benchmark gains that do not transfer | T3 hand-checked set, never trained on |
| Small test set, noisy conclusions | 1000-item test sets, intervals on every number |
| Teacher licence problems | Gate and written record in `docs/teachers.md` before generation |
| Teacher too weak to teach | Quality gate in M8: teacher must beat the M7 student on dev, or be fine-tuned first |
| Free ground truth hides the value of distillation | Arm C trains with no ground truth at all, the realistic case |
| Phase 2 work pulled into Phase 1 before the method is proven | Section 2 lists what waits; section 12 has a gate for each stage |
| Tooling friction on Windows | Everything in WSL2 on the Linux filesystem |

---

## 12. Phase 2: from the capstone to the goal

An outline, not a schedule. It is detailed into modules once Phase 1's
results table exists, because those results decide the details: which
distillation route to scale, how much model size bought, whether skills
transferred beyond what was trained. Each stage has a gate, so money and
time go in only after the previous stage showed something.

### Stage 1: widen the skill

- More kinds of question about a function: describe what it does, say
  whether it matches a specification and why, recover names and types.
- More context: callers, callees, structure definitions, then several
  functions at once.
- More targets as needed: AArch64, MIPS.
- A private benchmark built from the owner's own past work: real functions,
  real questions, answers already known. This becomes the measure that
  matters, with the automatic benchmarks as supporting evidence.
- Gate to enter: Phase 1 success criteria S2 and S3 met, so the model
  learned the skill and not just the benchmark.

### Stage 2: scale the model

- Student in the 7-14B range, teacher at 30B or larger, using whichever
  distillation route won in Module 8.
- Continued pre-training on a large compiled corpus before task training.
- Hardware: a 24 GB card in the second PCIe slot, or rented GPUs by the hour.
  Rough order of cost: hundreds to low thousands of dollars.
- Gate to enter: Module 9 shows that model size is what limits accuracy, not
  data or method.

### Stage 3: tool use on whole binaries

- The model drives Ghidra in a loop: asks for decompilation, cross
  references and strings, and builds up an answer over many steps.
- Training data from recorded sessions of a stronger model doing the same,
  which is distillation of behaviour instead of single answers.
- Evaluated on whole-binary tasks from the private benchmark.
- Gate to enter: Stage 1 shows good multi-function comprehension. Tool use
  multiplies what the model already understands; it does not replace it.

### Stage 4: daily use

- Quantised model served locally and wired into the owner's working tools.
- Compared against the best general models on the private benchmark, task
  type by task type, so it is clear which work to hand to which model.
- Kept current by adding every case it gets wrong to the training set.

### What carries over from Phase 1 unchanged

The evaluation harness, the compile and emulation pipeline, the leak
controls, the results table and its discipline, and the training and
distillation code. Phase 2 adds tasks, data and scale to that machinery.

---

## 13. Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-06 | Capstone is comprehension (judge and predict), not decompiler cleanup | Learner's stated need; short outputs are cheaper to train and easier to score |
| 2026-12-06 | T1 equivalence is the primary metric | Closest automatically scorable form of judging correctness |
| 2026-12-06 | Local base model in the 1-3B range | 12 GB VRAM with long inputs |
| 2026-12-06 | Eval harness built and baselined before any capstone training | Without it no later experiment gives a real answer |
| 2026-12-06 | No hardware purchase until M7 | Unknown whether VRAM is the limiting factor |
| 2026-12-06 | 32-bit ARM only: Thumb-2 primary, A32 second; no AArch64 or MIPS | Learner's stated need. A32 replaces AArch64 as the transfer target |
| 2026-12-06 | Learner writes ML code only; emulator, build and disassembly code is supplied | Learner already knows that domain and wants the time spent on deep learning |
| 2026-12-06 | Repository at `C:\Users\Julian\git\learn-ml`; environment and data on the WSL filesystem | Learner's chosen location; `/mnt/c` is too slow for environments and builds |
| 2026-12-06 | Ghidra moved from M0 to M4 | Nothing before M4 uses it |
| 2026-12-06 | Existing Debian 12 WSL distro used, not a new Ubuntu one | Already installed with the GPU visible |
| 2026-12-06 | Literal pools are emitted as `.word` data using ELF mapping symbols | Fixes the Module 0 known issue; pool bytes were being disassembled as instructions |
| 2026-12-06 | Plan reframed as Phase 1 of two; section 12 expanded from a list of deferred ideas into a staged Phase 2 with gates | The end goal is the owner's actual goal, not background. v3 read as if the plan stopped short of it on purpose |
| 2026-12-06 | M8 reworked from "teacher explanations" into four-arm distillation with a local open-weight teacher; quantisation added to M9 as a compression experiment | Learner's original goal is compressing an open-weight model onto one task; v2 only specialised a small model and did not use the teacher's logits |
| 2026-12-06 | M3 model is Qwen2.5-Coder-0.5B-Instruct | Apache 2.0, not gated, 988 MB download, a code model, and its tokenizer is already one of the five measured in M2 |
| 2026-12-06 | M3 teaches quantisation with a hand-written quantiser plus bitsandbytes; llama.cpp and GGUF move to M9 | Writing the quantiser teaches what the bits cost; llama.cpp is a deployment tool and belongs with the trained student |
| 2026-12-06 | Code uses the installed transformers 5.26 names: `dtype=` when loading, `cache=` and `out.cache` for the key-value cache | `past_key_values` is deprecated in this version. Check the installed API before writing code against it in later modules |
| 2026-12-06 | Pilot dataset frozen: 74 hand-written functions, hashes in `configs/datasets.yaml`. Listings in the default style | M4 needs a checked dataset. The style is provisional until the M2 decision; changing it remakes the items without recompiling and changes the hashes |
| 2026-12-06 | T1 positives are half original-against-original and half variant-against-variant; every negative has a positive twin on the same build pair | Removes two shortcuts: spotting which listing is a variant, and reading the label from the build settings |
| 2026-12-06 | Both listings of a pilot T1 pair use the same instruction set | Thumb against A32 pairs are a separate difficulty; A32 stays the transfer condition of section 6 |
| 2026-12-06 | One listing path: objdump text for both the library corpus and compiled functions (`asmlab/listing/objdump.py`). The Capstone path stays only for the M0 tests | The model should see the same notation in the corpus it learned from and in the task |
| 2026-12-06 | Decompiler input format, llama.cpp and API backends moved from M4 to the start of M5; T3 items before M7 | None is needed to prove the harness. Ghidra needs an install the owner has not yet approved |
| 2026-12-06 | The shallow "shared constants" control (AUROC 0.565 on the pilot) is reported with every result | It is a legitimate but shallow strategy, and it sets the bar a model must clear |
| 2026-12-07 | Decompiler text comes from the owner's existing Windows Ghidra 12.0.4, started from WSL; nothing new installed | Owner's choice. The install already ships the Linux decompiler, but WSL has no Java 21 and Windows does |
| 2026-12-07 | Decompiler text is frozen in its own file (`decomp.jsonl`) and joined to the items at load time | Adding an input format must not change the frozen items or their hashes |
| 2026-12-07 | Five things are set in Ghidra before decompiling (section 7) | Without them the text lost return values, hid constants, or showed a return as a call through an unknown table, which would make items unanswerable from the text shown |
| 2026-12-07 | No llama.cpp backend in M5; 7-14B models load at 4-bit through the Hugging Face backend | The verdict is read from logits, which that backend already does. llama.cpp stays in M9 |
| 2026-12-07 | M5 baseline models: Qwen2.5-Coder 1.5B, 7B, 14B, Qwen3-4B, Phi-4-mini, beside the 0.5B from M3. No frontier model through an API for now | Owner's decision. One family at four sizes isolates the effect of size; two other small models are student candidates |

---

## 14. Open questions

- Q2. Is single-function scope acceptable for the capstone? (A2.)
- Q3. How many hours per week are realistic? The time estimates assume five
  to eight.
- Q4. Is the repository pushed anywhere?
- Q5. Answered 2026-12-07: no new install; the existing Windows Ghidra is
  driven from WSL.
- Q6. Answered 2026-12-07: Qwen2.5-Coder 1.5B, 7B and 14B, Qwen3-4B and
  Phi-4-mini (about 59 GiB), in the Hugging Face cache inside WSL, whose
  disk is on the C drive.
- Q7. Answered 2026-12-07: no frontier model for now. Open again at the
  end of M5 if the open models leave the go or no-go unclear.
