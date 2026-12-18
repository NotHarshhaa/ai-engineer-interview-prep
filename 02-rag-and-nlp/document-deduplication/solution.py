"""Document deduplication: exact by hash, near-duplicates by Jaccard and by MinHash LSH."""

import hashlib
import random
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence

_PRIME = (1 << 61) - 1


def normalize(text: str) -> str:
    """Ignore differences in case, whitespace and Unicode representation."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def remove_exact_duplicates(documents: Iterable[str]) -> list[str]:
    """Keep the first of each set of documents that are equal once normalized."""
    seen: set[bytes] = set()
    unique = []
    for document in documents:
        digest = hashlib.sha256(normalize(document).encode()).digest()
        if digest not in seen:
            seen.add(digest)
            unique.append(document)
    return unique


def shingles(text: str, size: int = 3) -> set[str]:
    """Return the set of ``size``-word sequences in the normalized text."""
    words = normalize(text).split()
    return {" ".join(words[i : i + size]) for i in range(max(1, len(words) - size + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    """Return |a ∩ b| / |a ∪ b|. Two empty sets are identical."""
    return len(a & b) / len(a | b) if a or b else 1.0


def remove_near_duplicates(documents: Sequence[str], threshold: float = 0.8) -> list[str]:
    """Exact O(n²) baseline: compare every document with each one already kept."""
    _validate(threshold)
    kept: list[tuple[str, set[str]]] = []
    for document in documents:
        candidate = shingles(document)
        if all(jaccard(candidate, other) < threshold for _, other in kept):
            kept.append((document, candidate))
    return [document for document, _ in kept]


def remove_near_duplicates_lsh(
    documents: Sequence[str],
    threshold: float = 0.8,
    bands: int = 32,
    rows: int = 4,
    seed: int = 0,
) -> list[str]:
    """Like ``remove_near_duplicates``, but only compares documents that share an LSH bucket.

    Candidates are checked with the real Jaccard score, so nothing is dropped wrongly.
    A duplicate can be missed, with probability ``(1 - s**rows) ** bands`` at similarity s.
    """
    _validate(threshold)
    rng = random.Random(seed)
    hash_params = [
        (rng.randrange(1, _PRIME), rng.randrange(_PRIME)) for _ in range(bands * rows)
    ]
    kept: list[tuple[str, set[str]]] = []
    buckets: defaultdict[tuple[int, ...], list[int]] = defaultdict(list)

    for document in documents:
        candidate = shingles(document)
        signature = _minhash(candidate, hash_params)
        keys = [(band, *signature[band * rows : (band + 1) * rows]) for band in range(bands)]
        matches = {index for key in keys for index in buckets.get(key, ())}
        if any(jaccard(candidate, kept[index][1]) >= threshold for index in matches):
            continue
        for key in keys:
            buckets[key].append(len(kept))
        kept.append((document, candidate))
    return [document for document, _ in kept]


def _minhash(items: set[str], hash_params: list[tuple[int, int]]) -> list[int]:
    """For each hash function keep the minimum. Two sets agree on it with P = Jaccard."""
    values = [
        int.from_bytes(hashlib.blake2b(item.encode(), digest_size=8).digest()) for item in items
    ]
    return [min((a * value + b) % _PRIME for value in values) for a, b in hash_params]


def _validate(threshold: float) -> None:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")


if __name__ == "__main__":
    print(remove_exact_duplicates(["Hello World", "hello   world", "Goodbye"]))
    base = "the quick brown fox jumps over the lazy dog near the quiet river bank at dawn"
    near = base + " today"
    print(len(remove_near_duplicates_lsh([base, near, "something else entirely here"])), "kept")
