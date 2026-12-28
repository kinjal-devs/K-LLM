"""Small byte-level BPE tokenizer; intentionally written for readability."""
from collections import Counter
import json
from pathlib import Path

class BPETokenizer:
    PAD, BOS, EOS = 0, 1, 2
    BYTE_OFFSET = 3

    def __init__(self, merges=None):
        self.merges = [tuple(pair) for pair in (merges or [])]
        self._rebuild()

    def _rebuild(self):
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.vocab_size = self.BYTE_OFFSET + 256 + len(self.merges)
        self.special = {"<pad>": self.PAD, "<bos>": self.BOS, "<eos>": self.EOS}

    @classmethod
    def train(cls, text: str, vocab_size: int = 512, min_frequency: int = 2):
        """Learn frequent adjacent-byte merges from a raw UTF-8 corpus."""
        ids = list(text.encode("utf-8"))
        merges = []
        target_merges = max(0, vocab_size - 259)
        for _ in range(target_merges):
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            pair, frequency = counts.most_common(1)[0]
            if frequency < min_frequency:
                break
            new_id = 256 + len(merges)
            merged, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
            merges.append(pair)
        return cls(merges)

    def encode(self, text: str, add_bos=False, add_eos=False):
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            candidates = [(self.ranks[(a, b)], i) for i, (a, b) in enumerate(zip(ids, ids[1:])) if (a, b) in self.ranks]
            if not candidates:
                break
            _, index = min(candidates)
            pair = (ids[index], ids[index + 1])
            merged_id = 256 + self.ranks[pair]
            ids[index:index + 2] = [merged_id]
        ids = [self.BYTE_OFFSET + token for token in ids]
        if add_bos:
            ids.insert(0, self.BOS)
        if add_eos:
            ids.append(self.EOS)
        return ids

    def decode(self, ids):
        pieces = {self.BYTE_OFFSET + i: bytes([i]) for i in range(256)}
        for rank, (left, right) in enumerate(self.merges):
            pieces[self.BYTE_OFFSET + 256 + rank] = pieces[self.BYTE_OFFSET + left] + pieces[self.BYTE_OFFSET + right]
        raw = b"".join(pieces[token] for token in ids if token in pieces)
        return raw.decode("utf-8", errors="replace")

    def save(self, path):
        Path(path).write_text(json.dumps({"merges": self.merges}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["merges"])
