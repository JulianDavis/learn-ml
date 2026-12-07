"""Module 4: the pilot dataset is what it claims to be. Supplied code and
data; these pass before you write anything. Read them: each one is a way a
test set can quietly be useless, and the check that it is not.
"""

import collections

import pytest

from asmlab.data import mutate, pilot
from asmlab.evalkit import datasets, models, prompts


@pytest.fixture(scope="module")
def t1():
    return datasets.load("pilot", "t1")[0]


@pytest.fixture(scope="module")
def t2():
    return datasets.load("pilot", "t2")[0]


def test_frozen_hashes_match(t1, t2):
    # datasets.load raises if a file differs from configs/datasets.yaml.
    assert len(t1) >= 400 and len(t2) >= 300


def test_t1_is_exactly_balanced(t1):
    counts = collections.Counter(item["label"] for item in t1)
    assert counts["EQUIVALENT"] == counts["DIFFERENT"] == len(t1) // 2


def test_t1_every_slice_by_kind_is_balanced(t1):
    for kind in mutate.KINDS:
        labels = collections.Counter(item["label"] for item in t1 if item["kind"] == kind)
        assert labels["EQUIVALENT"] == labels["DIFFERENT"] > 0, kind


def test_t1_both_sides_always_come_from_different_builds(t1):
    for item in t1:
        assert item["a"]["config"] != item["b"]["config"], item["id"]
        assert item["a"]["asm"] != item["b"]["asm"], item["id"]


def test_t1_build_settings_say_nothing_about_the_label(t1):
    # Every DIFFERENT item has an EQUIVALENT twin built with the same two configurations.
    def configs(label):
        return collections.Counter(
            frozenset((i["a"]["config"], i["b"]["config"])) for i in t1 if i["label"] == label
        )

    assert configs("EQUIVALENT") == configs("DIFFERENT")


def test_t1_variants_appear_in_both_classes(t1):
    def has_variant(item):
        return item["a"]["variant"] != "orig" or item["b"]["variant"] != "orig"

    equivalent = [i for i in t1 if i["label"] == "EQUIVALENT"]
    share = sum(has_variant(i) for i in equivalent) / len(equivalent)
    assert 0.3 < share < 0.7, "a model must not be able to win by spotting which listings are variants"
    for i in equivalent:
        assert i["a"]["variant"] == i["b"]["variant"]
    for i in t1:
        if i["label"] == "DIFFERENT":
            assert {i["a"]["variant"], i["b"]["variant"]} - {"orig"}, "one side is a variant"
            assert "orig" in (i["a"]["variant"], i["b"]["variant"]), "the other is the original"


def test_t1_side_a_is_not_always_the_original(t1):
    different = [i for i in t1 if i["label"] == "DIFFERENT"]
    share = sum(i["a"]["variant"] == "orig" for i in different) / len(different)
    assert 0.35 < share < 0.65


def test_listings_do_not_name_the_function(t1, t2):
    names = {item["function"] for item in t1}
    for item in t1[:200]:
        for side in ("a", "b"):
            assert item[side]["asm"].startswith("func: @ ")
            assert not any(f"{n}:" in item[side]["asm"] for n in names)
    assert all(item["asm"].startswith("func: @ ") for item in t2)


def test_surface_similarity_does_not_give_the_label_away(t1):
    """The leak check. If how alike two listings look predicted the label, a
    model could score well without understanding anything. Measured the
    plain way here, with no metric code needed: among each DIFFERENT item
    and its EQUIVALENT twin, how often is the EQUIVALENT one the more
    similar-looking pair? 50% means similarity tells you nothing."""
    by_twin = collections.defaultdict(dict)
    for item, out in zip(t1, models.TextDiff().judge(t1)):
        by_twin[item["id"].rsplit("-", 1)[0]][item["label"]] = out["p"]
    wins = sum((s["EQUIVALENT"] > s["DIFFERENT"]) + 0.5 * (s["EQUIVALENT"] == s["DIFFERENT"])
               for s in by_twin.values())
    assert 0.40 < wins / len(by_twin) < 0.60


def test_t2_answers_are_spread_out(t2):
    answers = collections.Counter(item["answer"] for item in t2)
    assert answers.most_common(1)[0][1] / len(t2) < 0.35
    assert len(answers) > 50


def test_t2_ground_truth_can_be_recomputed(t2, tmp_path):
    """Rebuild one function and run it again: the stored answer is what the code returns."""
    from asmlab.build.toolchain import BuildConfig, build
    from asmlab.exec.emu import Emulator, Image, to_signed32

    item = next(i for i in t2 if i["function"] == "gcd")
    spec = next(s for s in pilot.load_specs() if s.name == "gcd")
    src = tmp_path / "gcd.c"
    src.write_text("#include <stdint.h>\n\n" + spec.source)
    isa, cc, opt = item["config"].split("-")
    cfg = BuildConfig(isa, cc, opt)
    emu = Emulator(Image(build(src, cfg, tmp_path)), cfg.mclass)
    got = emu.call("f", *[a["value"] for a in item["args"]])
    assert (to_signed32(got) if item["signed"] else got) == item["answer"]


def test_decompiler_text_exists_for_every_function_shown():
    t1 = datasets.load("pilot", "t1", with_decomp=True)[0]
    t2 = datasets.load("pilot", "t2", with_decomp=True)[0]
    texts = [item[s]["decomp"] for item in t1 for s in ("a", "b")] + [item["decomp"] for item in t2]
    for text in texts:
        # Ghidra sometimes puts a warning comment above the signature.
        code = [line for line in text.splitlines() if line and not line.startswith("/*")]
        assert " func(" in code[0], "starts with the signature of a function named func"
        assert "return" in text, "the decompiler kept a return value"
        assert "DAT_" not in text, "constants are shown as values, not as references to data"
        assert "UNRECOVERED_JUMPTABLE" not in text, "every return was recognised as a return"


def test_decompiler_text_never_hides_a_difference():
    """The decompiler tidies code up. If it tidied two functions that behave
    differently into the same text, the DIFFERENT label would be unanswerable
    from that text. (Tidying two equivalent builds into the same text is
    fine, and is why this format may be easier.)"""
    t1 = datasets.load("pilot", "t1", with_decomp=True)[0]
    for item in t1:
        if item["label"] == "DIFFERENT":
            assert item["a"]["decomp"] != item["b"]["decomp"], item["id"]


def test_prompts_render_in_every_format():
    t1 = datasets.load("pilot", "t1", with_decomp=True)[0]
    t2 = datasets.load("pilot", "t2", with_decomp=True)[0]
    for fmt in prompts.FORMATS:
        text = prompts.render("t1", t1[0], fmt)
        assert (t1[0]["a"]["asm"] in text) == (fmt != "decomp")
        assert (t1[0]["a"]["decomp"] in text) == (fmt != "asm")
        text = prompts.render("t2", t2[0], fmt)
        assert (t2[0]["asm"] in text) == (fmt != "decomp")
        assert (t2[0]["decomp"] in text) == (fmt != "asm")
        # What is left once the code is taken out: the instructions and the arguments.
        frame = text.replace(t2[0]["decomp"], "").replace(t2[0]["asm"], "")
        assert ("r0 = " in frame) == (fmt == "asm")
        assert ("param_1 = " in frame) == (fmt == "decomp")
        assert ("r0 (param_1) = " in frame) == (fmt == "both")
        assert "{" not in frame, "an unfilled template field"


def test_prompts_render(t1, t2):
    text = prompts.render("t1", t1[0])
    assert t1[0]["a"]["asm"] in text and t1[0]["b"]["asm"] in text
    assert "EQUIVALENT" in text and "DIFFERENT" in text
    assert t1[0]["label"] not in text.replace("EQUIVALENT or DIFFERENT", "")
    text = prompts.render("t2", t2[0])
    assert t2[0]["asm"] in text and "r0 = " in text


def test_strict_answer_parsing():
    assert prompts.parse_int(" 42\n") == 42
    assert prompts.parse_int("-7") == -7
    for bad in ("42.", "The answer is 42", "0x2a", "4 2", "", "forty-two"):
        assert prompts.parse_int(bad) is None, bad
