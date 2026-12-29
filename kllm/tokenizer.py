"""Small byte-level BPE tokenizer with heap-based encoding."""
from collections import Counter
import heapq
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
        """Encode with a min-heap, preserving the original BPE merge order."""
        ids = list(text.encode("utf-8"))
        size = len(ids)
        if size:
            previous = [i - 1 for i in range(size)]
            following = [i + 1 if i + 1 < size else -1 for i in range(size)]
            active = [True] * size
            heap = []

            def push_pair(left):
                right = following[left]
                if right != -1:
                    pair = (ids[left], ids[right])
                    rank = self.ranks.get(pair)
                    if rank is not None:
                        heapq.heappush(heap, (rank, left, right))

            for i in range(size - 1):
                push_pair(i)

            while heap:
                rank, left, right = heapq.heappop(heap)
                if not active[left] or not active[right] or following[left] != right:
                    continue
                pair = (ids[left], ids[right])
                if self.ranks.get(pair) != rank:
                    continue

                ids[left] = 256 + rank
                active[right] = False
                after = following[right]
                following[left] = after
                if after != -1:
                    previous[after] = left

                before = previous[left]
                if before != -1:
                    push_pair(before)
                push_pair(left)

            encoded = []
            index = 0
            while index != -1:
                if active[index]:
                    encoded.append(self.BYTE_OFFSET + ids[index])
                index = following[index]
            ids = encoded
        else:
            ids = []

        if add_bos:
            ids.insert(0, self.BOS)
        if add_eos:
            ids.append(self.EOS)
        return ids

    def decode(self, ids):
        pieces = {self.BYTE_OFFSET + i: bytes([i]) for i in range(256)}
        for rank, (left, right) in enumerate(self.merges):
            pieces[self.BYTE_OFFSET + 256 + rank] = (
                pieces[self.BYTE_OFFSET + left] + pieces[self.BYTE_OFFSET + right]
            )
        raw = b"".join(pieces[token] for token in ids if token in pieces)
        return raw.decode("utf-8", errors="replace")

    def save(self, path):
        Path(path).write_text(json.dumps({"merges": self.merges}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["merges"])
