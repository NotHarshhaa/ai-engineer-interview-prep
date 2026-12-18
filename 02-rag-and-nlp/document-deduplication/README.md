# 08. Remove Duplicate Documents Efficiently

## Problem statement

Remove repeated documents from a collection, keeping the first of each and the original order. Then also catch documents that are almost the same.

## Concept

- **Exact duplicates** have the same hash after normalization.
- **Near-duplicates** share most of their word sequences (shingles). Jaccard similarity measures that: `|A ∩ B| / |A ∪ B|`.
- **MinHash** compresses a shingle set into a short signature. The chance that two sets agree at one position equals their Jaccard similarity.
- **LSH** groups signatures into bands, so only documents that match on a whole band are compared.

## Approach

| Function | Finds | Method |
|---|---|---|
| `remove_exact_duplicates` | Same text, ignoring case and whitespace | Hash set |
| `remove_near_duplicates` | Jaccard ≥ threshold | Compare with every kept document |
| `remove_near_duplicates_lsh` | The same, with a small chance of a miss | MinHash + LSH, then verify |

## Example

```python
remove_exact_duplicates(["Hello World", "hello   world", "Goodbye"])
# ["Hello World", "Goodbye"]
```

## Complexity

For n documents with s shingles each and h hash functions:

| Function | Time | Extra space |
|---|---|---|
| Exact | O(total characters) | O(n) |
| Near, pairwise | O(n²·s) | O(n·s) |
| Near, LSH | O(n·s·h), plus checking candidates | O(n·(s + bands)) |

In pure Python the hashing is expensive, so LSH only pays off on larger collections.

## Edge cases

- Empty input returns `[]`, and several empty documents collapse to one.
- Documents shorter than one shingle are compared whole.
- A threshold outside `(0, 1]` raises `ValueError`.

## Interview follow-ups

1. **Why deduplicate before indexing for RAG?** Duplicates fill the top-k with the same text and waste embedding cost and context.
2. **How do `bands` and `rows` affect LSH?** More bands find more pairs, and more rows make each match stricter. The cut-off is near `(1/bands)^(1/rows)`, about 0.42 with the defaults.
3. **How do you catch paraphrases?** Shingles can't. Compare embeddings instead, at a higher cost and with a threshold you have to tune.
