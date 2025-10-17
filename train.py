import argparse
from pathlib import Path
from typing import List

import torch
from torch.utils.data import DataLoader

from afif_llm.modeling.config import AfifLLMArgs
from afif_llm.modeling.transformer import Transformer
from afif_llm.data.tokenizer import CharTokenizer
from afif_llm.data.dataset import CausalTextDataset


def collate_batch(batch, pad_id: int):
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)
    x_pad = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    y_pad = torch.full((len(ys), max_len), pad_id, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        x_pad[i, : x.size(0)] = x
        y_pad[i, : y.size(0)] = y
    return x_pad, y_pad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="Path to a .txt file with one sample per line")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max_seq_len", type=int, default=256)
    p.add_argument("--save", type=Path, default=Path("checkpoint.pt"))
    args = p.parse_args()

    lines: List[str] = args.data.read_text(encoding="utf-8").splitlines()
    tokenizer = CharTokenizer(lines)

    cfg = AfifLLMArgs(
        dim=512,
        n_layers=4,
        n_heads=8,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.max_seq_len,
        max_batch_size=args.batch_size,
    )
    model = Transformer(cfg).cuda()

    ds = CausalTextDataset(lines, tokenizer, max_seq_len=args.max_seq_len)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate_batch(b, tokenizer.pad_id))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    model.train()
    global_pos = 0
    for epoch in range(args.epochs):
        for xb, yb in dl:
            xb, yb = xb.cuda(), yb.cuda()
            logits = model(xb, start_pos=0)
            loss = loss_fn(logits.view(-1, logits.size(-1)), yb.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            global_pos += xb.size(1)
        torch.save({"model": model.state_dict(), "config": cfg.__dict__}, args.save)


if __name__ == "__main__":
    main()
