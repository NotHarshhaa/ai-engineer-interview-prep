"""Text tokenizers: a word-level baseline, then byte-level BPE."""

import re
from collections import Counter
from collections.abc import Iterable

Pair = tuple[int, int]


class WordTokenizer:
    """Maps lowercase words and punctuation to ids. Unseen tokens become ``<unk>``."""

    UNKNOWN = "<unk>"
    _PATTERN = re.compile(r"\w+|[^\w\s]")

    def __init__(self, corpus: Iterable[str]) -> None:
        counts = Counter(token for text in corpus for token in self.tokenize(text))
        # Most frequent first, then alphabetical, so ids are reproducible.
        ordered = sorted(counts, key=lambda token: (-counts[token], token))
        self.tokens = [self.UNKNOWN, *ordered]
        self._ids = {token: i for i, token in enumerate(self.tokens)}

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        return cls._PATTERN.findall(text.lower())

    def encode(self, text: str) -> list[int]:
        return [self._ids.get(token, 0) for token in self.tokenize(text)]

    def decode(self, ids: Iterable[int]) -> str:
        return " ".join(self.tokens[i] for i in ids)


class BPETokenizer:
    """Byte-level byte-pair encoding, the approach behind GPT-style tokenizers.

    Ids 0-255 are raw bytes, so any text can be encoded and decoded without loss.
    """

    # Splits into words with their leading space. Every character matches one branch.
    _PATTERN = re.compile(r"\s?\w+|\s?[^\w\s]+|\s+")

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.merges: dict[Pair, int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._cache: dict[str, list[int]] = {}

    def train(self, text: str, vocab_size: int) -> None:
        """Learn merges until the vocabulary is full or no pair occurs twice."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256, one id per byte")
        self._reset()

        # Work on each distinct word once, weighted by how often it occurs.
        word_counts = Counter(self._PATTERN.findall(text))
        words = [(list(word.encode()), count) for word, count in word_counts.items()]

        for new_id in range(256, vocab_size):
            pair_counts: Counter[Pair] = Counter()
            for ids, count in words:
                for pair in zip(ids, ids[1:]):
                    pair_counts[pair] += count
            if not pair_counts:
                break
            # On a tie, take the smallest pair so that training is deterministic.
            best = min(pair_counts, key=lambda pair: (-pair_counts[pair], pair))
            if pair_counts[best] < 2:
                break
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            words = [(_merge(ids, best, new_id), count) for ids, count in words]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in self._PATTERN.findall(text):
            if word not in self._cache:  # words repeat a lot, so this saves most of the work
                self._cache[word] = self._encode_word(word)
            ids.extend(self._cache[word])
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        # A slice of ids can end in the middle of a character, hence errors="replace".
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def _encode_word(self, word: str) -> list[int]:
        ids = list(word.encode())
        while len(ids) > 1:
            # Apply merges in the order they were learned: the lowest id first.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids


def _merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace each non-overlapping occurrence of ``pair`` with ``new_id``."""
    merged: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


if __name__ == "__main__":
    words = WordTokenizer(["the cat sat", "the dog sat"])
    print("word:", words.encode("The cat ran"), "->", words.decode(words.encode("The cat ran")))

    bpe = BPETokenizer()
    bpe.train("low lower lowest newer newest widest " * 20, vocab_size=280)
    ids = bpe.encode("lowest newest")
    print("bpe: ", [bpe.vocab[i].decode() for i in ids], "->", repr(bpe.decode(ids)))
