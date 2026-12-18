"""Sliding-window chunking: slicing a sequence, then a constant-memory stream version."""

from collections.abc import Iterable, Iterator, Sequence
from typing import TypeVar

T = TypeVar("T")


def _validate(chunk_size: int, overlap: int) -> None:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if not 0 <= overlap < chunk_size:
        # With overlap >= chunk_size the window would never move forward.
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")


def chunk_tokens(tokens: Sequence[T], chunk_size: int, overlap: int = 0) -> list[Sequence[T]]:
    """Split ``tokens`` into windows that share ``overlap`` tokens with the previous one."""
    _validate(chunk_size, overlap)
    chunks = []
    for start in range(0, len(tokens), chunk_size - overlap):
        chunks.append(tokens[start : start + chunk_size])
        if start + chunk_size >= len(tokens):
            break  # the end is covered; another window would only repeat the overlap
    return chunks


def stream_chunks(tokens: Iterable[T], chunk_size: int, overlap: int = 0) -> Iterator[list[T]]:
    """Same windows as ``chunk_tokens``, but holding only one chunk in memory."""
    _validate(chunk_size, overlap)  # here, not in the generator, so that it fails immediately
    return _stream(tokens, chunk_size, overlap)


def _stream(tokens: Iterable[T], chunk_size: int, overlap: int) -> Iterator[list[T]]:
    window: list[T] = []
    has_new_tokens = False
    for token in tokens:
        if len(window) == chunk_size:
            window = window[chunk_size - overlap :]
        window.append(token)
        has_new_tokens = True
        if len(window) == chunk_size:
            yield list(window)
            has_new_tokens = False
    if has_new_tokens:
        yield window


def chunk_text(text: str, chunk_size: int, overlap: int = 0) -> list[str]:
    """Chunk text by whitespace-separated words."""
    return [" ".join(chunk) for chunk in chunk_tokens(text.split(), chunk_size, overlap)]


if __name__ == "__main__":
    text = "Retrieval works best when chunks keep enough context to stand alone"
    for chunk in chunk_text(text, chunk_size=5, overlap=2):
        print(chunk)
