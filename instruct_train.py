import argparse
from pathlib import Path
from typing import List
import json

import torch
from torch.utils.data import DataLoader

from afif_llm.modeling.config import AfifLLMArgs
from afif_llm.modeling.transformer import Transformer
from afif_llm.data.tokenizer import CharTokenizer


def load_sft_jsonl(path: Path):
    samples = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            prompt = obj.get("instruction", "")
            if sys := obj.get("system"):
                prompt = f"<|system|>\n{sys}\n<|user|>\n{prompt}\n<|assistant|>\n"
            else:
                prompt = f"<|user|>\n{prompt}\n<|assistant|>\n"
            answer = obj.get("output", obj.get("response", ""))
            samples.append((prompt, answer))
    return samples


def collate(batch, tokenizer: CharTokenizer, max_seq_len: int):
    xs, ys = [], []
    for prompt, answer in batch:
        ids = tokenizer.encode(prompt + answer)[:max_seq_len]
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        xs.append(x)
        ys.append(y)
    max_len = max(x.size(0) for x in xs)
    pad = tokenizer.pad_id
    x_pad = torch.full((len(xs), max_len), pad, dtype=torch.long)
    y_pad = torch.full((len(ys), max_len), pad, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        x_pad[i, : x.size(0)] = x
        y_pad[i, : y.size(0)] = y
    return x_pad, y_pad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="JSONL with instruction, response[, system]")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max_seq_len", type=int, default=512)
    ap.add_argument("--save", type=Path, default=Path("sft_checkpoint.pt"))
    args = ap.parse_args()

    pairs = load_sft_jsonl(args.data)
    texts: List[str] = [p + a for p, a in pairs]
    tokenizer = CharTokenizer(texts)

    cfg = AfifLLMArgs(
        dim=512,
        n_layers=4,
        n_heads=8,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.max_seq_len,
        max_batch_size=args.batch_size,
    )
    model = Transformer(cfg).cuda()

    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for _ in range(args.epochs):
        # simple python loop dataloader to keep dependencies minimal
        for i in range(0, len(pairs), args.batch_size):
            batch = pairs[i : i + args.batch_size]
            xb, yb = collate(batch, tokenizer, args.max_seq_len)
            xb, yb = xb.cuda(), yb.cuda()
            logits = model(xb, start_pos=0)
            loss = loss_fn(logits.view(-1, logits.size(-1)), yb.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, args.save)


if __name__ == "__main__":
    main()
