from typing import List

class CharTokenizer:
    def __init__(self, texts: List[str]):
        vocab = sorted({ch for t in texts for ch in t})
        self.stoi = {ch: i + 1 for i, ch in enumerate(vocab)}  # reserve 0 for pad
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.pad_id = 0
        self.vocab_size = len(self.stoi) + 1

    def encode(self, text: str):
        return [self.stoi.get(ch, self.pad_id) for ch in text]

    def decode(self, ids: List[int]):
        return "".join(self.itos.get(i, "") for i in ids if i != self.pad_id)
