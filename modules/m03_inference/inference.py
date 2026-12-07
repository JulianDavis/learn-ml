"""Module 3: running a real model by hand.

In Module 1 you wrote generate() for your own model. Here you do the same
for a real 494M-parameter model, then add the pieces real inference uses:
nucleus sampling, the key-value cache, and reading the probability of a
specific answer.

Fill in each TODO, in order:

    ./lab pytest modules/m03_inference -k step1

Rules: you may call the model (`model(...)`) and use tensor operations. You
may not use `model.generate`, torch.softmax, F.softmax or the library's
logits processors. The tests check.

Conventions:
  - `ids` is a 1-D int64 tensor of token ids on the model's device.
    The model itself wants a batch: `ids[None]` has shape (1, T).
  - `model(input_ids).logits` has shape (1, T, V): for every position, a
    score for every vocabulary entry as the NEXT token.
  - Everything here is inference only. Use torch.no_grad() so no graph is
    recorded (the decorators are already in place).
"""

from __future__ import annotations

import torch


# --------------------------------------------------------------------------
# Step 1. Logits and probabilities.
# --------------------------------------------------------------------------

@torch.no_grad()
def next_token_logits(model, ids: torch.Tensor) -> torch.Tensor:
    """Scores for the token that follows `ids`.

    ids: (T,) -> returns (V,), as float32.

    Run the model on the whole sequence and keep the last position.
    Convert with .float(): later steps load the model in half precision, and
    the arithmetic on logits should not be done in 16 bits.
    """
    raise NotImplementedError  # TODO step 1


def softmax(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Turn scores into probabilities over the last dimension.

    p[i] = exp(z[i] / T) / sum_j exp(z[j] / T)

    Must stay finite for large scores: subtract the maximum before exp()
    (it cancels in the ratio). Entries of -infinity must come out as
    probability 0.
    """
    raise NotImplementedError  # TODO step 1


# --------------------------------------------------------------------------
# Step 2. Greedy generation, the slow way.
# --------------------------------------------------------------------------

@torch.no_grad()
def greedy(
    model, ids: torch.Tensor, max_new_tokens: int, eos_id: int | None = None
) -> torch.Tensor:
    """Extend `ids` by always taking the highest-scoring next token.

    Returns the whole sequence, prompt included: (T + number generated,).
    If eos_id is given and the model produces it, append it and stop.

    Use next_token_logits. This re-runs the model over the entire sequence
    for every new token, which is wasteful; step 4 fixes that.
    """
    raise NotImplementedError  # TODO step 2


# --------------------------------------------------------------------------
# Step 3. Sampling.
# --------------------------------------------------------------------------

def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k highest scores; set every other entry to -infinity.

    logits: (V,) -> (V,), a new tensor. If k >= V, nothing is removed.
    """
    raise NotImplementedError  # TODO step 3


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus filtering: keep the smallest set of most-probable tokens whose
    probabilities add up to at least p; set every other entry to -infinity.

    logits: (V,) -> (V,), a new tensor.

    Sort by probability, highest first, and take a running sum. A token is
    kept if the running sum BEFORE it is still below p. The most probable
    token is therefore always kept.

    Example, probabilities [0.5, 0.3, 0.15, 0.05]:
        p = 0.45 keeps one token, p = 0.6 keeps two, p = 0.9 keeps three.
    """
    raise NotImplementedError  # TODO step 3


def sample_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Choose the next token id from `logits` (V,). Returns a Python int.

    temperature == 0: the highest-scoring token, no randomness.
    Otherwise, in this order: divide by temperature, apply top_k_filter if
    top_k is set, apply top_p_filter if top_p is set, softmax, then draw one
    token with torch.multinomial (pass `generator` through).
    """
    raise NotImplementedError  # TODO step 3


# --------------------------------------------------------------------------
# Step 4. The key-value cache.
# --------------------------------------------------------------------------

@torch.no_grad()
def greedy_cached(
    model, ids: torch.Tensor, max_new_tokens: int, eos_id: int | None = None
) -> torch.Tensor:
    """Same result as greedy(), without re-running the whole sequence.

    Attention at a new position needs the keys and values of every earlier
    position, and those never change once computed (the model is causal).
    So keep them.

      out = model(input_ids, use_cache=True)
      out.cache               # the keys and values of every layer so far

      out = model(new_token[None, None], cache=out.cache, use_cache=True)

    (Older versions of the library, and most tutorials, call this
    `past_key_values`. The installed version renamed it to `cache`.)

    First call: the whole prompt. Every later call: only the one new token,
    plus the cache from the previous call. Each call's logits at the last
    position give the next token, exactly as before.
    """
    raise NotImplementedError  # TODO step 4


# --------------------------------------------------------------------------
# Step 5. The probability of an answer.
# --------------------------------------------------------------------------

@torch.no_grad()
def answer_probabilities(model, tok, prompt: str, answers: list[str]) -> dict[str, float]:
    """How likely is each candidate answer to come next after `prompt`?

    For each answer, take its FIRST token: tok.encode(answer)[0]. The first
    tokens must all be different (assert it). Look up the model's score for
    each of those tokens after the prompt, and turn just those scores into
    probabilities that add up to 1 (a softmax over the candidates only).

    Returns {answer: probability}.

    tok(prompt, return_tensors="pt").input_ids[0] gives the prompt's ids;
    move them to model.device.

    This is how the evaluation harness in Module 4 will read a verdict: not
    by generating text and parsing it, but by comparing the model's score
    for "EQUIVALENT" against its score for "DIFFERENT".
    """
    raise NotImplementedError  # TODO step 5
