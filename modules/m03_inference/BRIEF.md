# Module 3: inference internals

You take a real 494M-parameter model and run it by hand: your own softmax,
your own generation loop, your own sampling, the key-value cache, and your
own quantiser. Then you measure what precision, caching and context length
cost on your GPU.

Two things come out of this that later modules depend on:

- `answer_probabilities`, the way the evaluation harness (Module 4) will
  read a model's verdict.
- A feel for memory: what the weights cost, what context costs, and what
  fewer bits cost. Module 7's fine-tuning lives or dies on these numbers.

Time: about a week of evenings. Needs Module 1 finished (the ideas, not the
code).

## The model

Qwen2.5-Coder-0.5B-Instruct: 494M parameters, Apache 2.0, already
downloaded (988 MB). Print it:

```bash
./lab python -m modules.m03_inference.common
```

It is the model you wrote in Module 1, 600 times larger: token embedding,
24 blocks of attention plus MLP on a residual stream, a final norm, an
output layer. The differences are refinements, and question 1 asks you to
find them.

## How you call it

```python
from modules.m03_inference.common import load_model, load_tokenizer
tok, model = load_tokenizer(), load_model()

ids = tok("int main(", return_tensors="pt").input_ids   # shape (1, T)
out = model(ids.to(model.device))
out.logits                                              # shape (1, T, 151936)
tok.decode(ids[0])                                      # back to text
```

`./lab python` gives you a REPL to try this in.

## The steps

Everything you write is in `inference.py` (steps 1 to 5) and `quant.py`
(step 6). The first test of a run takes a few seconds to load the model.

| Step | You write | Run |
|---|---|---|
| 1 | `next_token_logits`, `softmax` | `./lab pytest modules/m03_inference -k step1` |
| 2 | `greedy` | `-k step2` |
| 3 | `top_k_filter`, `top_p_filter`, `sample_token` | `-k step3` |
| 4 | `greedy_cached` | `-k step4` |
| 5 | `answer_probabilities` | `-k step5` |
| 6 | `quantize`, `quantize_rows`, `dequantize` | `-k step6` |
| 7 | Run the measurements | see below |

Step 2's test compares your output, token for token, with the library's
own `generate`. Step 4 is the conceptually new one: read its docstring
twice.

One trap the tests already handle, worth knowing about: the model ships
with default generation settings (sampling at temperature 0.7, top-p 0.8,
top-k 20, and a repetition penalty of 1.05). The library applies them
silently unless told otherwise, so "greedy" output from the library differs
from true greedy until the penalty is switched off.

After step 3, try your sampler on the real model:

```bash
./lab python -m modules.m03_inference.play "int popcount(uint32_t x) {"
./lab python -m modules.m03_inference.play --chat "What does the ARM instruction 'cbz r3, label' do?"
```

### Step 7: measure

```bash
./lab python -m modules.m03_inference.bench          # about 90 s
./lab python -m modules.m03_inference.quant_sweep    # about 60 s
./lab pytest modules/m03_inference -k step7
```

Reference results from this machine, to compare with yours.

One model, five ways of storing its weights (loss is on ARM assembly from
the library corpus):

| Weights | Weights MiB | Peak VRAM MiB | Tokens/s | Loss per token | Loss per char |
|---|---|---|---|---|---|
| float32 | 1885 | 2501 | 24 | 1.616 | 1.009 |
| float16 | 942 | 1692 | 22 | 1.616 | 1.009 |
| bfloat16 | 942 | 1692 | 23 | 1.616 | 1.009 |
| 8-bit (bitsandbytes) | 601 | 1344 | 5 | 1.615 | 1.008 |
| 4-bit nf4 (bitsandbytes) | 430 | 1194 | 20 | 1.705 | 1.065 |

32 new tokens, with and without the key-value cache:

| Prompt tokens | Uncached | Cached | Speedup |
|---|---|---|---|
| 100 | 1.7 s | 1.4 s | 1.2x |
| 500 | 2.2 s | 1.4 s | 1.5x |
| 2000 | 4.8 s | 1.5 s | 3.3x |

One forward pass as the context grows:

| Context tokens | Seconds | Extra VRAM MiB |
|---|---|---|
| 256 | 0.05 | 86 |
| 1024 | 0.14 | 396 |
| 4096 | 0.45 | 1560 |

Your quantiser applied to all 168 weight matrices in the 24 layers:

| Bits | One scale per tensor | One scale per row |
|---|---|---|
| original (32) | 1.616 | 1.616 |
| 8 | 1.649 | 1.614 |
| 6 | 1.879 | 1.647 |
| 5 | 7.020 | 1.674 |
| 4 | 18.740 | 1.907 |
| 3 | 15.683 | 7.497 |

## Done when

- `./lab pytest modules/m03_inference` passes, steps 1 to 7.
- `NOTES.md` has your answers.

## Questions (answer in NOTES.md)

1. Print the model and compare it with your Module 1 model. Name three
   things that differ and say what each replaces. (Look at the norm layers,
   at what is missing next to `embed_tokens`, and at the output sizes of
   `k_proj` and `v_proj` against `q_proj`.) What is the same?
2. Why would a model ship with a repetition penalty by default? Connect it
   to what you saw at temperature 0 in Module 1.
3. float32 and float16 give the same loss to three decimals, yet in the
   benchmark their greedy continuations differ after a few tokens. How can
   both be true?
4. Tokens per second barely changes between float32 and float16, and the
   small model manages only about 24 per second. Using the forward-pass
   table, what is this setup's bottleneck for a model this small? Why is
   the 8-bit variant five times slower when it does less arithmetic per
   weight?
5. The cache gives 1.2x at a 100-token prompt and 3.3x at 2000. Explain
   with the forward-pass table. Then work out how many bytes the cache
   holds for a 2000-token context in float16. (24 layers; each stores keys
   and values; `k_proj` tells you their width.)
6. Extra VRAM grows from 86 to 1560 MiB as the context goes from 256 to
   4096 tokens. Most of it is one tensor. Which one, and how big is it at
   4096 tokens? What does that mean for training, where the loss needs
   every position, and for your Module 2 sequence-budget decision?
7. With one scale per tensor the model breaks at 5 bits; with one scale per
   row it survives to 4. Why does the per-row scale help so much? Your
   per-row 4-bit scores 1.907 and the library's 4-bit "nf4" scores 1.705:
   look up what nf4 does differently.
8. This 494M-parameter model scores 1.01 per character on ARM assembly.
   Your 0.8M-parameter model from Module 1 scored 0.59, and 0.49 with BPE.
   What does that tell you, and what does it not tell you, about which
   model understands assembly better? What would you need to measure
   instead? (That measurement is Module 4.)
9. Use `answer_probabilities` on prompts of your own about ARM code, for
   example whether a two-instruction function returns its first argument
   unchanged, once for a snippet where the answer is yes and once where it
   is no. Does the probability move when the code changes, or does the
   model give much the same answer whatever it is shown? What would a
   score of 50% on a balanced yes/no test set mean for such a model?

## If you get stuck

Ask for a hint on a specific step. No solution file is in the repository.
