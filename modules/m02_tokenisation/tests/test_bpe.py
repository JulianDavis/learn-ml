"""Module 2, steps 1 to 5: BPE by hand.

    ./lab pytest modules/m02_tokenisation -k step1
"""

import pytest

from asmlab import paths
from asmlab.data import libcorpus
from modules.m02_tokenisation import bpe
from modules.m02_tokenisation.fast import fast_encode, fast_train

# The worked example from the Wikipedia article on byte-pair encoding.
WIKI = "aaabdaaabac"
A, B, C, D = ord("a"), ord("b"), ord("c"), ord("d")
WIKI_MERGES = [(A, A), (256, A), (257, B)]


@pytest.fixture(scope="module")
def assembly() -> str:
    d = paths.data_dir("libcorpus")
    if not (d / "train.txt").exists():
        libcorpus.build(d)
    return (d / "train.txt").read_text()[:20_000]


# ---- step 1 ---------------------------------------------------------------

def test_step1_pair_counts():
    assert bpe.pair_counts([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}


def test_step1_pair_counts_overlaps_and_edges():
    assert bpe.pair_counts([7, 7, 7]) == {(7, 7): 2}
    assert bpe.pair_counts([7]) == {}
    assert bpe.pair_counts([]) == {}


def test_step1_pair_counts_keeps_first_appearance_order():
    assert list(bpe.pair_counts([3, 1, 2, 3, 1, 9])) == [(3, 1), (1, 2), (2, 3), (1, 9)]


# ---- step 2 ---------------------------------------------------------------

def test_step2_merge():
    assert bpe.merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]
    assert bpe.merge([1, 2, 3], (2, 3), 9) == [1, 9]
    assert bpe.merge([1, 2, 3], (3, 1), 9) == [1, 2, 3]


def test_step2_merge_does_not_reuse_a_token():
    assert bpe.merge([5, 5, 5], (5, 5), 9) == [9, 5]
    assert bpe.merge([5, 5, 5, 5], (5, 5), 9) == [9, 9]


def test_step2_merge_returns_a_new_list():
    ids = [1, 2, 3]
    out = bpe.merge(ids, (1, 2), 9)
    assert ids == [1, 2, 3] and out is not ids


# ---- step 3 ---------------------------------------------------------------

def test_step3_train_worked_example():
    # "aa" is most frequent -> 256. Then (256, a) and (a, b) tie at 2;
    # (256, a) appears first -> 257. Then (257, b) -> 258.
    assert bpe.train(WIKI, 259) == WIKI_MERGES


def test_step3_train_sizes():
    assert bpe.train(WIKI, 256) == []
    assert len(bpe.train("the quick brown fox jumps over the lazy dog " * 20, 300)) == 44


def test_step3_train_stops_when_nothing_is_left_to_merge():
    merges = bpe.train("ab", 300)
    assert merges == [(A, B)]


def test_step3_train_handles_non_ascii():
    merges = bpe.train("ééé", 258)  # é is the two bytes C3 A9
    assert merges[0] == (0xC3, 0xA9)


def test_step3_train_matches_the_fast_version(assembly):
    assert bpe.train(assembly, 300) == fast_train(assembly.encode(), 300)


# ---- step 4 ---------------------------------------------------------------

def test_step4_vocab():
    table = bpe.vocab(WIKI_MERGES)
    assert len(table) == 259
    assert table[A] == b"a" and table[0] == b"\x00" and table[255] == b"\xff"
    assert table[256] == b"aa"
    assert table[257] == b"aaa"
    assert table[258] == b"aaab"


# ---- step 5 ---------------------------------------------------------------

def test_step5_encode_worked_example():
    assert bpe.encode(WIKI, WIKI_MERGES) == [258, D, 258, A, C]
    assert bpe.encode(WIKI, []) == list(WIKI.encode())
    assert bpe.encode("", WIKI_MERGES) == []


def test_step5_decode_worked_example():
    assert bpe.decode([258, D, 258, A, C], WIKI_MERGES) == WIKI


def test_step5_round_trip(assembly):
    merges = fast_train(assembly.encode(), 400)
    for text in (assembly[:3000], "push {r4, lr}\n", "naïve café ✓", ""):
        assert bpe.decode(bpe.encode(text, merges), merges) == text


def test_step5_encode_matches_the_fast_version(assembly):
    merges = fast_train(assembly.encode(), 400)
    text = assembly[5000:9000]
    assert bpe.encode(text, merges) == fast_encode(text.encode(), merges).tolist()


def test_step5_decode_survives_half_a_character():
    assert bpe.decode([0xC3], []) == "�"


def test_step5_bpe_compresses_assembly(assembly):
    merges = fast_train(assembly.encode(), 512)
    held_out = assembly[-4000:]
    n = len(bpe.encode(held_out, merges))
    assert n < 0.5 * len(held_out.encode()), f"{n} tokens for {len(held_out)} bytes"
