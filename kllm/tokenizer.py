"""Small byte-level BPE tokenizer with deterministic, validated training."""
from collections import Counter
import json
from pathlib import Path


class BPETokenizer:
    PAD, BOS, EOS = 0, 1, 2
    BYTE_OFFSET = 3
    BASE_VOCAB_SIZE = BYTE_OFFSET + 256

    def __init__(self, merges=None):
        self.merges = [tuple(pair) for pair in (merges or [])]
        self._rebuild()

    def _rebuild(self):
        for pair in self.merges:
            if len(pair) != 2 or any(not isinstance(token, int) for token in pair):
                raise ValueError("Every BPE merge must contain two integer token IDs.")
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        if len(self.ranks) != len(self.merges):
            raise ValueError("Tokenizer contains duplicate BPE merges.")
        self.vocab_size = self.BASE_VOCAB_SIZE + len(self.merges)
        self.special = {"<pad>": self.PAD, "<bos>": self.BOS, "<eos>": self.EOS}

    @classmethod
    def train(cls, text: str, vocab_size: int = 512, min_frequency: int = 2):
        """Learn frequent adjacent-byte merges from a raw UTF-8 corpus."""
        if not isinstance(text, str) or not text:
            raise ValueError("Tokenizer training text must be a non-empty string.")
        if vocab_size < cls.BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {cls.BASE_VOCAB_SIZE}.")
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1.")

        ids = list(text.encode("utf-8"))
        merges = []
        target_merges = vocab_size - cls.BASE_VOCAB_SIZE

        for _ in range(target_merges):
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            # Counter.most_common is stable for ties: first occurrence wins.
            pair, frequency = counts.most_common(1)[0]
            if frequency < min_frequency:
                break

            new_id = 256 + len(merges)
            merged = []
            i = 0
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
        if not isinstance(text, str):
            raise TypeError("encode() expects a string.")
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            best_rank = None
            best_index = None
            for index, pair in enumerate(zip(ids, ids[1:])):
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_index = rank, index
            if best_index is None:
                break
            merged_id = 256 + best_rank
            ids[best_index:best_index + 2] = [merged_id]

        ids = [self.BYTE_OFFSET + token for token in ids]
        if add_bos:
            ids.insert(0, self.BOS)
        if add_eos:
            ids.append(self.EOS)
        return ids

    def decode(self, ids):
        pieces = {self.BYTE_OFFSET + i: bytes([i]) for i in range(256)}
        for rank, (left, right) in enumerate(self.merges):
            left_piece = pieces.get(self.BYTE_OFFSET + left)
            right_piece = pieces.get(self.BYTE_OFFSET + right)
            if left_piece is None or right_piece is None:
                raise ValueError("Tokenizer merge refers to an unknown earlier token.")
            pieces[self.BYTE_OFFSET + 256 + rank] = left_piece + right_piece
        raw = b"".join(pieces[token] for token in ids if token in pieces)
        return raw.decode("utf-8", errors="replace")

    def save(self, path):
        Path(path).write_text(json.dumps({"merges": self.merges}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["merges"])
