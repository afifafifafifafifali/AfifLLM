from typing import List
import torch
from torch.utils.data import Dataset

class CausalTextDataset(Dataset):
    def __init__(self, lines: List[str], tokenizer, max_seq_len: int):
        self.max_seq_len = max_seq_len
        self.tokenizer = tokenizer
        self.samples = [torch.tensor(tokenizer.encode(line), dtype=torch.long)[:max_seq_len] for line in lines if line.strip()]
        # drop too short lines
        self.samples = [s for s in self.samples if len(s) > 1]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids = self.samples[idx]
        x = ids[:-1]
        y = ids[1:]
        return x, y
