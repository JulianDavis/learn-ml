# Module 1: a tiny transformer from scratch

You write a GPT-style language model by hand, train it on real ARM
disassembly, and watch it produce plausible assembly. Nothing in later
modules is conceptually new after this: larger models are this model with
bigger numbers.

Time: one to two weeks of evenings.

## What you are building

A program that, given some text, predicts the next character. Trained on
4.2 MB of disassembled newlib (libc and libm for Thumb-2, Thumb-1 and A32),
it learns to continue this:

```
memchr: @ thumb/v7e-m
and.w r1, r1, #255
cmp r2, #16
```

One character is one token here (58 distinct characters). That is crude, and
Module 2 replaces it, but it keeps everything readable.

## The mental model, in C terms

The model is a pure function: `logits = f(tokens, weights)`. No hidden
state, no loops over time. Given T tokens it produces T predictions, one per
position, each a score for every possible next token.

- **Embedding.** A lookup table: token id to a vector of C floats. A second
  table maps the position (0, 1, 2, ...) to another vector. They are added.
- **Residual stream.** Think of a scratch buffer of C floats per position.
  Every layer reads the buffer and adds something to it. Nothing ever
  overwrites it. That is all "residual connection" means.
- **Attention.** The only place positions talk to each other. Each position
  builds a query ("what am I looking for"), every earlier position offers a
  key ("what I contain") and a value ("what I will hand over"). The dot
  product of query and key decides how much of each value gets copied. It is
  a soft, learned `memcpy` from earlier positions into the current one.
- **Causal mask.** A position may read only itself and earlier positions.
  This is what lets one pass over a sequence train T predictions at once
  without cheating.
- **MLP.** Per-position computation on what attention gathered. No
  communication between positions.
- **Layer norm.** Rescales each position's vector before a layer reads it,
  which keeps the numbers in a range where training behaves.
- **Unembedding.** The final vector at each position is compared against
  every token's embedding to produce the scores (logits).
- **Loss.** Cross-entropy: minus the log of the probability the model gave
  to the token that actually came next. A model that guesses uniformly over
  58 characters scores ln(58) = 4.06. Lower is better; 0 is perfect.

## Before you start

1. Finish the Module 0 exercise if you have not. `train_step` here is that
   same loop.
2. Watch Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled
   out". It builds this exact architecture. Watching it first is not
   cheating; typing along and then writing it again from the docstrings
   here is the intended path.
3. Optional: 3Blue1Brown's chapters on transformers and attention, for the
   pictures. "Attention Is All You Need" (arXiv 1706.03762) is the original
   paper; skim it afterwards, not before.

## The steps

Everything you write is in `model.py` and `train.py`, in functions marked
`TODO`. Each docstring says exactly what the function must do. The
parameters (layers) are declared for you; you write what happens to the
numbers.

| Step | You write | File | Run |
|---|---|---|---|
| 1 | `cross_entropy` | model.py | `./lab pytest modules/m01_tiny_transformer -k step1` |
| 2 | `LayerNorm.forward` | model.py | `-k step2` |
| 3 | `CausalSelfAttention.forward` | model.py | `-k step3` |
| 4 | `MLP.forward`, `Block.forward` | model.py | `-k step4` |
| 5 | `GPT.forward` | model.py | `-k step5` |
| 6 | `GPT.generate` | model.py | `-k step6` |
| 7 | `get_batch`, `lr_at`, `train_step` | train.py | `-k step7` |
| 8 | `estimate_loss`, `fit` | train.py | `-k step8` |
| 9 | Train the two presets | | see below |

Step 3 is the hard one. Budget an evening for it alone. Print shapes
constantly: `print(x.shape)` is the `printf` debugging of this field.

Rules: tensor operations, `nn.Linear`, `nn.Embedding`, `torch.softmax`,
`torch.logsumexp` and `F.gelu` are allowed. The library versions of what you
are building are not (`F.cross_entropy`, `nn.LayerNorm`,
`F.scaled_dot_product_attention`, and so on). The tests check.

### Step 9: train it

```bash
./lab python -m modules.m01_tiny_transformer.train --preset small
./lab python -m modules.m01_tiny_transformer.train --preset medium
./lab pytest modules/m01_tiny_transformer -k step9
```

| Preset | Size | Reference result on this GPU | Target (best val) |
|---|---|---|---|
| small | 0.8M parameters, 4 layers, context 128 | best val 0.592, about 90 s | < 0.70 |
| medium | 10.8M parameters, 6 layers, context 256 | best val 0.472, about 22 min, 5 GB of VRAM | < 0.52 |

The first line of output is the loss after a single tiny update. It should
be a little under 4.06 (the reference showed 3.89). If it is far from that,
stop and find out why before training further.

Watch the medium run closely. Its validation loss does not keep falling to
the end, and question 5 asks you why.

Then play with it:

```bash
./lab python -m modules.m01_tiny_transformer.sample --preset small
./lab python -m modules.m01_tiny_transformer.sample --prompt "strlen: @ arm/v5te" --temperature 0.5
```

You know ARM. Read the samples critically: what does the model get right
(syntax, register names, push/pop pairing, plausible branch offsets) and
what does it get wrong (does the code mean anything)?

## Done when

- `./lab pytest modules/m01_tiny_transformer` passes, steps 1 to 9 (the
  stretch test may stay skipped).
- `NOTES.md` has your answers.

## Questions (answer in NOTES.md)

Most need a small experiment. Break things on purpose, then put them back.

1. A uniform guess scores 4.06. Your trained small model scores about 0.6.
   Convert both to "average probability given to the correct next
   character". Why is assembly so much more predictable than English text
   would be?
2. Remove the causal mask and train the small preset for 500 steps
   (`--steps 500`). What happens to the training loss? What happens when you
   sample from that model? Explain both.
3. Remove the position embedding and train the small preset. How much worse
   is the validation loss? Why does the model still work at all?
4. Module 0, question 4: set every weight to zero at initialisation instead
   of small random numbers and train. What happens, and which gradients are
   exactly zero?
5. Compare the training and validation loss of the small and medium presets
   over time. Is either model overfitting? How can you tell from the
   numbers alone? At which step would you have stopped the medium run, and
   what could you change so that it does not happen?
6. Sample at temperature 0, 0.5, 1.0 and 1.5. Describe the difference in
   one sentence each. Why does temperature 0 tend to loop?
7. Work out the parameter count of the small preset by hand, layer by layer,
   and check it against `model.n_params()`. Where are most of the
   parameters?
8. In `test_train.py`, an untrained model asked to predict its own input
   (targets equal to inputs) scores noticeably better than ln(V). Why?
   (Hint: look at what `lm_head` shares with `wte`.)

## Stretch (optional)

Write the AdamW optimizer by hand in `stretch_adamw.py`. The docstring has
the algorithm. `./lab pytest modules/m01_tiny_transformer -k stretch`.

## If you get stuck

Ask for a hint on a specific step, or paste a failing test's output. There
is no solution file in the repository. After you finish, compare your code
with Karpathy's nanoGPT (`model.py` in github.com/karpathy/nanoGPT); it is
the same architecture.
