"""Talk to the model through your own sampling code. Supplied.

    ./lab python -m modules.m03_inference.play "int popcount(uint32_t x) {"
    ./lab python -m modules.m03_inference.play --chat "What does the ARM instruction 'cbz r3, label' do?"
    ./lab python -m modules.m03_inference.play --chat --temperature 1.5 "Explain what a literal pool is."

Uses your sample_token() from step 3, with the key-value cache. Without
--chat the text is continued as-is. With --chat it is wrapped in the
model's chat template first, which is how an instruction-tuned model
expects to be asked a question; the wrapped prompt is printed so you can
see what the model really receives.
"""

from __future__ import annotations

import argparse

import torch

from modules.m03_inference import inference as inf
from modules.m03_inference.common import load_model, load_tokenizer


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = load_tokenizer()
    model = load_model(torch.float16)
    text = args.prompt
    if args.chat:
        text = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}], tokenize=False, add_generation_prompt=True
        )
        print("--- what the model receives ---")
        print(text)
        print("--- its answer ---")
    else:
        print(text, end="")

    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    generator = torch.Generator().manual_seed(args.seed)
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    out = model(ids, use_cache=True)
    produced: list[int] = []
    shown = ""
    for _ in range(args.tokens):
        logits = out.logits[0, -1].float().cpu()
        token = inf.sample_token(logits, args.temperature, args.top_k, args.top_p, generator)
        if token in stop:
            break
        produced.append(token)
        decoded = tok.decode(produced)
        print(decoded[len(shown):], end="", flush=True)
        shown = decoded
        out = model(torch.tensor([[token]], device=model.device), cache=out.cache, use_cache=True)
    print()


if __name__ == "__main__":
    main()
