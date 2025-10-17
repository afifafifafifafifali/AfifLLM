import argparse
from pathlib import Path

import torch

from afif_llm.modeling.config import AfifLLMArgs
from afif_llm.modeling.transformer import Transformer
from afif_llm.data.tokenizer import CharTokenizer


def generate(model: Transformer, tokenizer: CharTokenizer, prompt: str, max_new_tokens: int = 100):
    model.eval()
    with torch.inference_mode():
        ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).cuda()
        start_pos = 0
        for _ in range(max_new_tokens):
            logits = model(ids[:, start_pos:], start_pos=start_pos)
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            ids = torch.cat([ids, next_id], dim=1)
            start_pos += 1
        return tokenizer.decode(ids[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--prompt", type=str, required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cuda")
    cfg = AfifLLMArgs(**ckpt["config"]) if isinstance(ckpt.get("config"), dict) else ckpt["config"]
    model = Transformer(cfg).cuda()
    model.load_state_dict(ckpt["model"], strict=True)

    # naive tokenizer for demo: build from prompt chars
    tokenizer = CharTokenizer([args.prompt])

    out = generate(model, tokenizer, args.prompt)
    print(out)


if __name__ == "__main__":
    main()
