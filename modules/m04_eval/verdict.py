"""Module 4: reading a verdict out of a model's logits. You write these.

The equivalence task has two possible answers. Instead of letting the model
generate text and parsing it, the harness runs the model once on the prompt
and compares the scores it gives to the two verdict words as the next
token. That is faster (one forward pass, no generation), it cannot fail to
parse, and it gives a probability instead of a bare yes or no, which is
what AUROC needs.

You wrote the one-prompt version of this in Module 3 (answer_probabilities).
What is new here is doing it for a batch of prompts of different lengths.

    ./lab pytest modules/m04_eval -k step5
"""

from __future__ import annotations

import torch

# --------------------------------------------------------------------- step 5


def first_token_ids(tok, words: list[str]) -> list[int]:
    """The id of the first token of each word: tok.encode(word)[0].

    A word like "EQUIVALENT" is several tokens. Only the first is compared,
    so the first tokens must all be different: raise ValueError if two words
    share one.
    """
    raise NotImplementedError  # TODO step 5


def verdict_probabilities(logits: torch.Tensor, ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """From next-token logits to verdict probabilities.

    logits: shape (B, V), one row of vocabulary scores per prompt.
    ids:    the K candidate token ids from first_token_ids.

    Returns (p, mass):

    p:    shape (B, K). The probability of each candidate GIVEN that the
          answer is one of the candidates: a softmax over just those K
          logits. Each row sums to 1.
    mass: shape (B,). The probability the model puts on the candidates
          taken together, out of the whole vocabulary: the sum, over the K
          ids, of the full softmax. If this is small, the model wanted to
          say something else entirely ("The", "Based", ...) and p is a
          forced choice between two options it did not favour.

    Work in log space (torch.log_softmax) so large logits do not overflow.
    """
    raise NotImplementedError  # TODO step 5


# --------------------------------------------------------------------- step 6


@torch.no_grad()
def last_token_logits(model, tok, prompts: list[str]) -> torch.Tensor:
    """Next-token logits after each prompt, for a batch of prompts.

    Returns a float32 tensor of shape (B, V) on the CPU.

    The prompts have different lengths, and a batch is one rectangular
    tensor, so the shorter ones are padded. Three things have to be right:

    1. Pad on the LEFT, so that the last position of every row is the real
       last token of its prompt. Set tok.padding_side = "left" before
       tokenising. (With padding on the right, the last position of a short
       prompt would be padding, and its logits would be nonsense.)

           enc = tok(prompts, return_tensors="pt", padding=True)

       enc.input_ids and enc.attention_mask both have shape (B, T).

    2. Pass the attention mask to the model, so that real tokens do not
       attend to the padding:  model(input_ids=..., attention_mask=...)

    3. Ask the model for the last position only: logits_to_keep=1. The
       output then has shape (B, 1, V). Without it the model computes
       logits for all T positions, a tensor of B * T * V numbers: for 8
       prompts of 2,000 tokens with this vocabulary that is 2.4 billion
       numbers, several gigabytes, to use 8 rows of it.

    Move the inputs to model.device. Convert the result with .float().cpu():
    the model may be running in half precision.
    """
    raise NotImplementedError  # TODO step 6
