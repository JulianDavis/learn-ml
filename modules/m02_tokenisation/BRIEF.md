# Module 2: tokenisation for code

A model never sees text. It sees token ids. How text is cut into tokens
decides how much fits in the context window, how much each training step
costs, and how hard the patterns are to learn. For assembly this matters
more than usual, because the tokenizers of existing models were built for
English and source code, not for `ldr.w r3, [r4, #396]`.

You write byte-pair encoding (BPE) by hand, then use measurements to make
two decisions the rest of the project depends on.

Time: a few evenings. Steps 1 to 6 need nothing from Module 1. Step 7 needs
your finished Module 1 model.

## Background

- Andrej Karpathy, "Let's build the GPT Tokenizer" (video). It builds the
  same algorithm you are about to write.
- The Wikipedia article "Byte pair encoding". Its worked example
  (`aaabdaaabac`) is the first test.

## The idea, in C terms

BPE is a greedy dictionary compressor. Start with one token per byte. Find
the most frequent adjacent pair, give it a new id, replace it everywhere,
repeat. The list of merges, in order, is the tokenizer. Encoding replays
the merges on new text; decoding expands each id back to its bytes.

Nothing about it is neural. It is run once, before training, and frozen.

## Steps 1 to 5: write BPE

Everything is in `bpe.py`. Plain Python, no libraries.

| Step | You write | Run |
|---|---|---|
| 1 | `pair_counts` | `./lab pytest modules/m02_tokenisation -k step1` |
| 2 | `merge` | `-k step2` |
| 3 | `train` | `-k step3` |
| 4 | `vocab` | `-k step4` |
| 5 | `encode`, `decode` | `-k step5` |

`fast.py` is a supplied NumPy version of the same algorithm, used by the
experiments because yours will be slow on megabytes. The tests check that
the two agree exactly.

## Step 6: measure

```bash
./lab python -m modules.m02_tokenisation.measure
./lab python -m modules.m02_tokenisation.show_vocab
./lab python -m modules.m02_tokenisation.pieces "ldr.w r3, [r4, #396]"
```

`measure` tokenizes all 4,295 functions of the library corpus with several
tokenizers (characters, your BPE at two vocabulary sizes, and the tokenizers
of five real models), in five listing styles. The first run downloads a few
megabytes of tokenizer definitions and takes about two minutes.

It prints two tables. Reference values from this machine, for comparison
with what you get:

| Tokenizer | Tokens per instruction | Median function | Two functions fit in 2048 |
|---|---|---|---|
| characters | 15.8 | 306 | 80.6% |
| your BPE, 512 | 5.1 | 91 | 92.8% |
| your BPE, 2048 | 3.1 | 51 | 95.7% |
| Qwen2.5-Coder | 10.0 | 190 | 87.1% |
| Phi-4-mini | 9.3 | 180 | 88.0% |

The listing styles are in `asmlab/listing/format.py`:

| Style | Example |
|---|---|
| default | `bgt.n +0x4a` and `cmp.w r2, #308` |
| hex immediates | `cmp.w r2, #0x134` |
| no width suffix | `bgt +0x4a` |
| branch labels | `bgt.n L3`, with an `L3:` line at the target |
| with addresses | `6: bgt.n +0x4a` |

## Step 7: train on BPE tokens

```bash
./lab python -m modules.m02_tokenisation.bpe_lm
./lab python -m modules.m02_tokenisation.bpe_lm --vocab 2048
./lab pytest modules/m02_tokenisation -k step7
```

This trains your Module 1 small model, unchanged, on BPE tokens instead of
characters. Same size, same number of steps, same context length counted in
tokens. Reference results:

| Tokens | Loss per token | Characters per token | Loss per character | Time |
|---|---|---|---|---|
| characters (Module 1) | 0.593 | 1 | 0.593 | 90 s |
| BPE, 512 | 1.445 | 2.96 | 0.488 | 87 s |
| BPE, 2048 | 2.291 | 4.85 | 0.472 | 101 s |

Target: below 0.56 per character with the 512 vocabulary.

## Done when

- `./lab pytest modules/m02_tokenisation` passes (step 7 after Module 1).
- `NOTES.md` has your answers and the two decisions.

## Questions (answer in NOTES.md)

1. Run `show_vocab`. What kinds of thing are the first tokens learned? The
   last? One late token is `, #4294967295`. What value is that, and what
   does its existence tell you about how the corpus writes numbers?
2. In table 1, Qwen2.5-Coder needs about 10 tokens per instruction and your
   2048-entry BPE needs 3. Use `pieces` on a few instructions to see why.
   Your BPE is far more efficient, so why not simply use it with Qwen's
   weights?
3. In table 2, which style is cheapest for the real model tokenizers, and
   which is most expensive? Use `pieces` to find out why hex immediates
   cost more than decimal ones here. Would that still be true for a corpus
   full of addresses and bit masks?
4. Branch labels cost about the same as offsets. Which do you think is
   easier for a model to use, and why? Which would you rather read
   yourself? What information does the label style throw away?
5. In step 7 the loss per token went up from 0.59 to 1.45, yet the model
   is better. Explain, and show the arithmetic that makes the two numbers
   comparable.
6. The small BPE model (under 1M parameters, 90 s) matches the best
   validation loss of the 10.8M-parameter character model from Module 1
   (0.472). Where does the advantage come from? Think about what a context
   of 128 tokens covers in each case.
7. Time your `train` on 50, 100 and 200 KB of the corpus at vocabulary 512
   (`time.perf_counter`). How does it scale with the amount of text and the
   number of merges? Then read `fast.py`: where does its speed come from?

## Two decisions (write them and your reasons in NOTES.md)

These go into the plan's decision log and every later module uses them.

**Decision 1: the listing style.** Pick one style (or a combination) for
the listings the model will read in the real task. Weigh token cost against
what a reader needs. You are fine-tuning an existing model in Module 7, so
its tokenizer is fixed; judge by the real-model rows, not by your BPE.

**Decision 2: the sequence budget.** The primary task puts two functions in
one prompt. With the tokenizer cost you measured, how many instructions can
a function have under a budget of 2048 tokens, and what share of functions
is that? Is 2048 right for a 12 GB GPU, or should longer functions be
dropped, or the budget raised? (This is assumption A4 in the plan. One
caution: this corpus is library code. The task's functions may be longer or
shorter.)

## If you get stuck

Ask for a hint on a specific step. No solution file is in the repository.
