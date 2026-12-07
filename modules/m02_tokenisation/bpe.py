"""Module 2: byte-pair encoding (BPE), written by hand.

BPE is how every current LLM turns text into tokens. It starts from raw
bytes (256 possible tokens) and repeatedly glues the most frequent adjacent
pair into a new token, until the vocabulary reaches a chosen size.

Fill in each TODO, in order. Plain Python lists and dicts; no libraries.

    ./lab pytest modules/m02_tokenisation -k step1

Conventions used by every function here:
  - Token ids 0..255 are the byte values. Text enters as UTF-8 bytes.
  - The n-th merge (counting from 0) creates token id 256 + n.
  - `merges` is the list of pairs in the order they were learned:
    merges[n] == (a, b) means "token 256 + n stands for a followed by b".
"""

from __future__ import annotations


# --------------------------------------------------------------------------
# Step 1.
# --------------------------------------------------------------------------

def pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    """Count every adjacent pair of tokens.

    [1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}

    Count every position, overlaps included: [7, 7, 7] has (7, 7) twice.
    Insert keys in order of first appearance (a plain dict filled left to
    right does this). Step 3 relies on that order to break ties.
    """
    raise NotImplementedError  # TODO step 1


# --------------------------------------------------------------------------
# Step 2.
# --------------------------------------------------------------------------

def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` with `new_id`. Returns a new list.

    merge([1, 2, 3, 1, 2], (1, 2), 9) -> [9, 3, 9]

    Scan left to right and do not reuse a token in two replacements:
    merge([5, 5, 5], (5, 5), 9) -> [9, 5]
    """
    raise NotImplementedError  # TODO step 2


# --------------------------------------------------------------------------
# Step 3. Training: learn the merges.
# --------------------------------------------------------------------------

def train(text: str, vocab_size: int) -> list[tuple[int, int]]:
    """Learn vocab_size - 256 merges from `text`.

    Start with ids = the UTF-8 bytes of text. Then repeat:
      1. Count the pairs.
      2. Take the most frequent. If several tie, take the one that appears
         first in the sequence (the first such key in pair_counts).
      3. Record it, and replace it everywhere with the next new token id.
    Stop when the vocabulary is full, or early if there are no pairs left.
    """
    raise NotImplementedError  # TODO step 3


# --------------------------------------------------------------------------
# Step 4. The vocabulary table.
# --------------------------------------------------------------------------

def vocab(merges: list[tuple[int, int]]) -> list[bytes]:
    """The bytes each token stands for, indexed by token id.

    Entries 0..255 are the single bytes. Entry 256 + n is the bytes of
    merges[n][0] followed by the bytes of merges[n][1].
    """
    raise NotImplementedError  # TODO step 4


# --------------------------------------------------------------------------
# Step 5. Using the tokenizer.
# --------------------------------------------------------------------------

def encode(text: str, merges: list[tuple[int, int]]) -> list[int]:
    """Text to token ids: start from the UTF-8 bytes, then apply every merge
    in the order it was learned."""
    raise NotImplementedError  # TODO step 5


def decode(ids: list[int], merges: list[tuple[int, int]]) -> str:
    """Token ids back to text. Join the bytes of each token and decode as
    UTF-8 with errors="replace" (a model can emit half a character)."""
    raise NotImplementedError  # TODO step 5
