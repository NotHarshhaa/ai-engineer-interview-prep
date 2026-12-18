# 06. Text Tokenizer

## Problem statement

Convert text to integer ids and back. Start with words, then implement the subword method LLMs use.

## Concept

A word vocabulary can't represent words it has never seen. **Byte-pair encoding (BPE)** starts from the 256 possible bytes and repeatedly merges the most frequent adjacent pair. Common words become one token, rare words split into pieces, and nothing is unrepresentable.

## Approach

- **Baseline** (`WordTokenizer`): split with a regex and look up ids. Unseen words become `<unk>`.
- **Subword** (`BPETokenizer`): split into words, learn merges from pair counts, then encode by applying the merges in the order they were learned.
- **Optimizations**: training handles each distinct word once, weighted by its count, and encoding caches the result per word.

## Example

```python
bpe = BPETokenizer()
bpe.train("low lower lowest " * 20, vocab_size=270)
bpe.decode(bpe.encode("lowest 🚀"))  # "lowest 🚀"
```

## Complexity

With M merges, U total length of the distinct words, and L the length of one word:

| Operation | Time |
|---|---|
| Train | O(N + M·U) for N characters of text |
| Encode an uncached word | O(L²) worst case |
| Encode a cached word | O(L) to look up and copy |

The cache is unbounded; use an LRU cache in a long-running service.

## Edge cases

- Empty text encodes to `[]`.
- Emoji and non-Latin text round-trip exactly, because BPE works on bytes.
- Training stops early when no pair occurs twice.
- Decoding a sequence cut in the middle of a character gives `�` instead of an error.

## Interview follow-ups

1. **Why do LLMs struggle to count letters?** They see token ids, not characters.
2. **BPE or WordPiece?** BPE merges the most frequent pair. WordPiece merges the pair that most increases the likelihood of the corpus.
3. **Why do some languages cost more tokens?** They are rarer in the training text, so fewer merges were learned for them.
4. **How would you speed up training?** Update only the pair counts affected by each merge and keep the pairs in a heap, rather than recounting.
