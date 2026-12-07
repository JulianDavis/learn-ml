"""Generate text from a trained Module 1 model. Supplied.

    ./lab python -m modules.m01_tiny_transformer.sample --preset small
    ./lab python -m modules.m01_tiny_transformer.sample --prompt "strlen: @ arm/v5te" --temperature 0.5
"""

from __future__ import annotations

import argparse

import torch

from asmlab import paths
from modules.m01_tiny_transformer.data import CharTokenizer
from modules.m01_tiny_transformer.model import GPT, Config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="small")
    ap.add_argument("--prompt", default="memcpy: @ thumb/v7e-m")
    ap.add_argument("--tokens", type=int, default=600)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(paths.runs_dir(f"m01/{args.preset}") / "model.pt", map_location=device)
    tok = CharTokenizer(saved["chars"])
    model = GPT(Config(**saved["cfg"])).to(device)
    model.load_state_dict(saved["state"])
    model.eval()

    ids = tok.encode(args.prompt + "\n").unsqueeze(0).to(device)
    out = model.generate(ids, args.tokens, temperature=args.temperature, top_k=args.top_k or None)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
