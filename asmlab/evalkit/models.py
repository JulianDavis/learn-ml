"""Things that can be evaluated. Each has two methods:

    judge(items, input_format)   -> one dict per T1 item, with "p": the
                                    probability that the pair is EQUIVALENT
    predict(items, input_format) -> one string per T2 item: the raw answer text

input_format is "asm", "decomp" or "both" (asmlab/evalkit/prompts.py). The
two surface controls look at the decompiler text for "decomp" and at the
assembly otherwise.

Four of them are not models at all. They are the controls that tell you
whether the test itself can be trusted:

- always_equivalent  must score exactly chance, or the metric code is wrong
- coin               chance, with noise: shows how far luck alone moves a score
- text_diff          scores a pair by how similar the two listings look
- immediates         scores a pair by whether the same constants appear in both

If either of the last two scores well, the labels can be guessed from the
surface of the text and a high score from a real model would prove little.
"""

from __future__ import annotations

import difflib
import random
import re

from asmlab.evalkit import prompts


class AlwaysEquivalent:
    def judge(self, items: list[dict], input_format: str = "asm") -> list[dict]:
        return [{"p": 1.0} for _ in items]

    def predict(self, items: list[dict], input_format: str = "asm") -> list[str]:
        return ["0" for _ in items]


class Coin:
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def judge(self, items: list[dict], input_format: str = "asm") -> list[dict]:
        return [{"p": self.rng.random()} for _ in items]

    def predict(self, items: list[dict], input_format: str = "asm") -> list[str]:
        return [str(self.rng.randrange(0, 4)) for _ in items]


def _shown(side: dict, input_format: str) -> str:
    """The text a surface control looks at: decompiler text if the run uses
    it alone, otherwise the assembly."""
    return side["decomp"] if input_format == "decomp" else side["asm"]


def _lines(text: str) -> list[str]:
    return text.splitlines()[1:]  # without the header or signature line


class TextDiff:
    """Similarity of the two functions' text, line by line, as difflib sees it."""

    def judge(self, items: list[dict], input_format: str = "asm") -> list[dict]:
        out = []
        for item in items:
            a, b = _lines(_shown(item["a"], input_format)), _lines(_shown(item["b"], input_format))
            out.append({"p": difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()})
        return out

    def predict(self, items: list[dict], input_format: str = "asm") -> list[str]:
        return ["0" for _ in items]


_ASM_NUMBER = re.compile(r"#(-?\d+)|\.word 0x([0-9a-f]+)")
_C_NUMBER = re.compile(r"(?<![\w.])(-?)(0x[0-9a-f]+|\d+)\b")


def _constants(text: str, input_format: str) -> set[int]:
    out = set()
    if input_format == "decomp":
        for sign, digits in _C_NUMBER.findall(text):
            out.add((-int(digits, 0) if sign else int(digits, 0)) & 0xFFFFFFFF)
    else:
        for dec, word in _ASM_NUMBER.findall(text):
            out.add(int(dec) & 0xFFFFFFFF if dec else int(word, 16))
    return out


class Immediates:
    """Overlap of the constants that appear in the two functions' text."""

    def judge(self, items: list[dict], input_format: str = "asm") -> list[dict]:
        out = []
        for item in items:
            a = _constants(_shown(item["a"], input_format), input_format)
            b = _constants(_shown(item["b"], input_format), input_format)
            out.append({"p": len(a & b) / len(a | b) if a | b else 1.0})
        return out

    def predict(self, items: list[dict], input_format: str = "asm") -> list[str]:
        return ["0" for _ in items]


class HFModel:
    """A local Hugging Face causal language model.

    T1 is read from the logits with the learner's code in
    modules/m04_eval/verdict.py: no text is generated. T2 generates a short
    answer greedily.
    """

    def __init__(self, model_id: str, dtype: str = "float16", max_prompt_tokens: int = 4096,
                 batch_tokens: int = 12_000, max_new_tokens: int = 16, four_bit: bool = False,
                 chat_args: dict | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        # Extra arguments for the model's chat template. Some templates have
        # switches: Qwen3's `enable_thinking: false` makes the model answer at
        # once, where by default it would first write out its reasoning and
        # the token after the prompt would not be a verdict.
        self.chat_args = chat_args or {}
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        if four_bit:
            # 4-bit weights (Module 3, bitsandbytes nf4): how a 7B to 14B
            # model fits in 12 GB. Arithmetic still runs in `dtype`.
            from transformers import BitsAndBytesConfig

            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=getattr(torch, dtype))
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=quant, device_map={"": 0}).eval()
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype))
            self.model = self.model.to(device).eval()
        self.max_prompt_tokens = max_prompt_tokens
        self.batch_tokens = batch_tokens
        self.max_new_tokens = max_new_tokens

    def _wrap(self, text: str) -> str:
        """What the model actually receives: the prompt in its chat format."""
        if self.tok.chat_template is None:
            return text + "\nAnswer:"
        return self.tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, **self.chat_args
        )

    def peak_vram_mib(self) -> int | None:
        """Most GPU memory held at any moment since the model was loaded."""
        if not self.torch.cuda.is_available():
            return None
        return round(self.torch.cuda.max_memory_allocated() / 2**20)

    def _batches(self, texts: list[str]):
        """Yields (indexes, token counts): prompts of similar length together,
        longest first, each batch within the token budget. Prompts over the
        length limit are left out."""
        lengths = [len(self.tok(t).input_ids) for t in texts]
        order = sorted((i for i in range(len(texts)) if lengths[i] <= self.max_prompt_tokens),
                       key=lambda i: -lengths[i])
        batch: list[int] = []
        for i in order:
            if batch and lengths[batch[0]] * (len(batch) + 1) > self.batch_tokens:
                yield batch, lengths
                batch = []
            batch.append(i)
        if batch:
            yield batch, lengths

    def judge(self, items: list[dict], input_format: str = "asm") -> list[dict]:
        from modules.m04_eval import verdict

        ids = verdict.first_token_ids(self.tok, list(prompts.VERDICTS))
        texts = [self._wrap(prompts.render("t1", item, input_format)) for item in items]
        out: list[dict] = [{"p": 0.5, "mass": 0.0, "too_long": True} for _ in items]
        for batch, lengths in self._batches(texts):
            logits = verdict.last_token_logits(self.model, self.tok, [texts[i] for i in batch])
            p, mass = verdict.verdict_probabilities(logits, ids)
            for row, i in enumerate(batch):
                out[i] = {"p": float(p[row, 0]), "mass": float(mass[row]), "tokens": lengths[i]}
        return out

    def predict(self, items: list[dict], input_format: str = "asm") -> list[str]:
        torch = self.torch
        texts = [self._wrap(prompts.render("t2", item, input_format)) for item in items]
        out = ["" for _ in items]
        for batch, _ in self._batches(texts):
            enc = self.tok([texts[i] for i in batch], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                # Every decoding setting is spelled out: the model's shipped
                # defaults (sampling, repetition penalty) must not leak in.
                gen = self.model.generate(
                    **enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                    repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                    pad_token_id=self.tok.pad_token_id,
                )
            for row, i in enumerate(batch):
                out[i] = self.tok.decode(gen[row, enc.input_ids.shape[1]:], skip_special_tokens=True)
        return out


def make(spec: dict):
    """Build a model from the `model:` section of a run config."""
    spec = dict(spec)
    kind = spec.pop("kind")
    if kind == "always_equivalent":
        return AlwaysEquivalent()
    if kind == "coin":
        return Coin(**spec)
    if kind == "text_diff":
        return TextDiff()
    if kind == "immediates":
        return Immediates()
    if kind == "hf":
        return HFModel(spec.pop("id"), **spec)
    raise ValueError(f"unknown model kind {kind!r}")
