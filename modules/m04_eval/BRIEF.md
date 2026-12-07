# Module 4: the evaluation harness

Every later module ends in a number: this base model scores X, this
fine-tune scores Y, this distilled student keeps Z% of its teacher. This
module builds the thing that produces those numbers, and the habits that
stop them from lying to you. It is the module the project depends on.

You write two files:

- `metrics.py`: accuracy, Matthews correlation, AUROC, and two kinds of
  confidence interval.
- `verdict.py`: reading a model's verdict straight from its logits, for a
  batch of prompts.

Everything else is supplied: the pilot dataset and how its ground truth is
made, the prompts, the runner, the results table, and four "models" that
are not models at all but controls.

Time: about two weeks of evenings. Needs Module 3 (`answer_probabilities`
is the one-prompt version of what you write here).

## What is measured

Two tasks, both on 32-bit ARM listings (PLAN.md section 6):

- **T1, equivalence.** Two listings. Do the two functions return the same
  value for every input? Answer `EQUIVALENT` or `DIFFERENT`. Chance is 50%.
- **T2, output prediction.** One listing and concrete arguments. What does
  it return?

Look at some items exactly as a model sees them:

```bash
./lab python -m asmlab.data.pilot --show 2
```

### The pilot dataset

Already built, in `~/asm-lab-data/data/pilot/`. You know this domain, so
briefly (the long version is the docstring of `asmlab/data/pilot.py`):

- 74 small C functions (`asmlab/data/pilot_functions.c`), each compiled 20
  ways: Thumb-2 and A32, GCC and Clang, O0 O1 O2 Os O3.
- Each build is run on 48 inputs under emulation, and the host build is run
  natively. A function is kept only if all 21 agree everywhere.
- 269 variants, each one token away from its original (an operator, a
  comparison boundary, a constant). A variant is kept only if it agrees
  with itself across all 21 builds and differs from the original on at
  least one input. 29 candidates never differed on any input and were
  thrown away, not relabelled as equivalent; 80 faulted, hung or disagreed
  with themselves.
- T1: 1,076 items. Each DIFFERENT item is the original built one way
  against a variant built another way. Each has an EQUIVALENT twin on the
  same two build configurations.
- T2: 592 items, originals only, inputs chosen to cover each function's
  distinct results.

The files are frozen: `configs/datasets.yaml` records their hashes and the
harness refuses a file that differs.

`modules/m04_eval/tests/test_pilot.py` already passes. Read it before you
start. Each test there is a way a test set can be quietly useless, with the
check that this one is not.

## The steps

| Step | You write | Run |
|---|---|---|
| 1 | `confusion`, `accuracy`, `matthews`, `exact_match`, `majority_baseline` | `./lab pytest modules/m04_eval -k step1` |
| 2 | `auroc` | `-k step2` |
| 3 | `wilson_interval` | `-k step3` |
| 4 | `bootstrap_interval`, `paired_bootstrap` | `-k step4` |
| 5 | `first_token_ids`, `verdict_probabilities` | `-k step5` |
| 6 | `last_token_logits` | `-k step6` |
| 7 | Run the pilot | see below |

Steps 1 to 4 are in `metrics.py` and need no GPU. Steps 5 and 6 are in
`verdict.py`. The tests give expected values worked out by hand; do the
small ones on paper first.

### Step 7: run the pilot

The controls first. They take seconds and need only your metric code:

```bash
./lab python -m asmlab.evalkit.run configs/eval/pilot_controls_*.yaml
```

Then a real model, the one from Module 3 (about two minutes):

```bash
./lab python -m asmlab.evalkit.run configs/eval/pilot_qwen05.yaml
```

Then look:

```bash
./lab python -m asmlab.evalkit.report
./lab python -m asmlab.evalkit.report --by kind
./lab python -m asmlab.evalkit.report --compare qwen2.5-coder-0.5b coin
./lab pytest modules/m04_eval -k step7
```

Every run appends one line to `results/results.jsonl`, which is committed.
Raw outputs go to `~/asm-lab-data/runs/eval/`. A result that is not in
`results/results.jsonl` does not exist.

Reference results from this machine. For the controls your accuracy, MCC
and AUROC should match exactly; bootstrap intervals and the model's numbers
should be close.

T1, equivalence (1,076 items):

| Run | Accuracy % | 95% interval | MCC | AUROC | 95% interval | Said EQUIVALENT % | Verdict mass |
|---|---|---|---|---|---|---|---|
| always-equivalent | 50.0 | 47.0 to 53.0 | 0.000 | 0.500 | 0.500 to 0.500 | 100.0 | |
| coin | 48.2 | 45.3 to 51.2 | -0.035 | 0.483 | 0.447 to 0.518 | 50.3 | |
| text-diff | 51.9 | 48.9 to 54.8 | +0.074 | 0.534 | 0.498 to 0.568 | 6.7 | |
| immediates | 54.6 | 51.7 to 57.6 | +0.093 | 0.565 | 0.532 to 0.600 | 47.4 | |
| qwen2.5-coder-0.5b | 50.0 | 47.0 to 53.0 | 0.000 | 0.543 | 0.509 to 0.578 | 100.0 | 0.85 |

T1 accuracy % (AUROC) by kind of variant:

| Run | boundary (n=104) | constant (n=460) | operator (n=512) |
|---|---|---|---|
| text-diff | 50.0 (0.52) | 52.4 (0.53) | 51.8 (0.54) |
| immediates | 51.9 (0.54) | 57.8 (0.61) | 52.3 (0.53) |
| qwen2.5-coder-0.5b | 50.0 (0.51) | 50.0 (0.54) | 50.0 (0.56) |

T2, output prediction (592 items):

| Run | Exact match % | 95% interval | Most frequent answer % | Parse failures % |
|---|---|---|---|---|
| always-equivalent (answers 0) | 11.0 | 8.7 to 13.8 | 11.7 | 0.0 |
| qwen2.5-coder-0.5b | 5.2 | 3.7 to 7.3 | 11.7 | 29.9 |

The model's commonest T2 answers were `1000000000000000`, `0x10000000` and
`123456789`. Its T1 prompts ran from 189 to 2,229 tokens, median 485.

So the small model, untrained, knows nothing about this task. That is the
expected starting point, and the reason the rest of the course exists. The
point of this module is that you can now say so with numbers you trust.

## Done when

- `./lab pytest modules/m04_eval` passes, steps 1 to 7.
- `results/results.jsonl` holds the five runs above.
- `NOTES.md` has your answers.

## Questions (answer in NOTES.md)

1. The always-EQUIVALENT control and the real model both score accuracy
   50.0% and MCC 0. The model's AUROC is 0.543 and the control's is 0.500.
   Explain how one model can have all three numbers at once. (Look at "Said
   EQUIVALENT", and at the range of its P(EQUIVALENT): 0.65 to 0.84.) What
   single number would you change to turn that AUROC into accuracy, and why
   must it not be chosen on the items you then report on?
2. The coin scores 44.6% on the "one side O0" slice (`--by o0`, n=482).
   Work out the Wilson interval for that slice by hand. Is the slice
   broken? The report shows 12 slices per run: how often should you expect
   at least one of them to look this odd by luck alone?
3. The `immediates` control looks only at which constants appear in the
   two listings. It scores AUROC 0.565 overall and 0.61 on constant
   variants, better than the real model. Is that a flaw in the dataset or
   a legitimate, shallow strategy? Either way: what is the number a trained
   model has to beat before you believe it reads the code, 0.50 or
   something else?
4. Run `--compare qwen2.5-coder-0.5b coin`. The two runs' separate AUROC
   intervals overlap, yet the comparison calls the difference real. Why is
   "the intervals overlap" not the same as "no difference"? Then look at
   `test_step4_paired_bootstrap_sees_a_small_consistent_gain`: why does
   pairing help so much there, and so little against a coin? Which of the
   two cases does "fine-tuned model against its own base model" resemble?
5. The interval on accuracy is about 3 points either side. In Module 7 you
   will want to show that a fine-tuned model beats its base. Roughly how
   big must the gain be for this pilot to see it? Now the uncomfortable
   part: the 1,076 items come from only 74 functions, and items from the
   same function are not independent. Is the true uncertainty larger or
   smaller than the interval says? What should the bootstrap resample
   instead of items?
6. Print the tokens of the two verdict words:
   `tok.convert_ids_to_tokens(tok.encode("EQUIVALENT"))`, and the same for
   `"DIFFERENT"`. The harness compares only the first token of each. What
   could go wrong with the first one? The verdict mass is 0.85: what is the
   other 0.15? Propose a pair of verdict words that would be safer, and say
   why using them would mean a new prompt version and re-running every
   baseline.
7. On T2 the model scores 5.2%, below the 11.7% you get from always giving
   the most frequent answer, with 30% of its answers failing to parse.
   Given its commonest answers, what is it doing? `0x10000000` is a
   perfectly good number: why is counting it as a parse failure still the
   right call?
8. `last_token_logits` pads on the left. A causal model never lets a
   position see what comes after it. So with padding on the right, are the
   logits at each prompt's true last token still correct? If so, what
   would you have to change to use them, and what would you lose?
9. Two design choices in the dataset: every DIFFERENT item has an
   EQUIVALENT twin on the same pair of build configurations, and half of
   the EQUIVALENT items are a variant against itself, not an original
   against itself. For each, describe the shortcut a model could learn
   during training if the dataset did not do it.

## Not in this module yet

- **Decompiler text as input** was added after this module was written and
  is compared with assembly in Module 5. The exercises here use assembly
  only. If you want to look: `./lab python -m asmlab.data.pilot --show 3
  --format decomp` (or `both`), and the configs
  `configs/eval/pilot_qwen05_decomp.yaml` and `pilot_qwen05_both.yaml` run
  the same model on the same items in the other two formats.
- **T3, conformance to a description.** Hand-checked items; later.
- **The listing style** is the default from `asmlab/listing/format.py`,
  because the Module 2 decision is not made yet. If you choose another
  style, the items are remade without recompiling
  (`./lab python -m asmlab.data.pilot --items`), the hashes change, and the
  baselines are re-run.

## If you get stuck

Ask for a hint on a specific step. No solution file is in the repository.
