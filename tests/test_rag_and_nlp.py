import random

import numpy as np
import pytest
from helpers import load_solution
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

rag = load_solution("02-rag-and-nlp/rag-pipeline")
retrieval = load_solution("02-rag-and-nlp/top-k-retrieval")
tokenizer = load_solution("02-rag-and-nlp/text-tokenizer")
chunking = load_solution("02-rag-and-nlp/sliding-window-chunking")
dedup = load_solution("02-rag-and-nlp/document-deduplication")


# RAG pipeline

DOCUMENTS = [
    Document("FAISS is a library for vector search.", metadata={"source": "faiss.md"}),
    Document("Attention cost grows quadratically.", metadata={"source": "attention.md"}),
]


def test_rag_answers_from_the_right_document():
    pipeline = rag.RAGPipeline()
    assert pipeline.ingest(DOCUMENTS) == 2
    answer = pipeline.ask("What is FAISS?")
    assert answer.text == "FAISS is a library for vector search."
    assert answer.sources == ["faiss.md"]


def test_rag_passes_context_and_question_to_llm():
    prompts = []

    def llm(prompt):
        prompts.append(prompt.to_string())
        return AIMessage("injected")

    pipeline = rag.RAGPipeline(llm=RunnableLambda(llm))
    pipeline.ingest(DOCUMENTS)
    assert pipeline.ask("What is FAISS?").text == "injected"
    assert "FAISS is a library for vector search." in prompts[0]
    assert "What is FAISS?" in prompts[0]
    assert "quadratically" not in prompts[0]


def test_rag_declines_without_calling_llm():
    def llm(_):
        raise AssertionError("the LLM should not be called")

    pipeline = rag.RAGPipeline(llm=RunnableLambda(llm))
    assert pipeline.ask("Anything?") == rag.Answer(rag.NO_ANSWER, [])
    pipeline.ingest(DOCUMENTS)
    assert pipeline.ask("Who won the football match?") == rag.Answer(rag.NO_ANSWER, [])


def test_rag_lists_each_source_once():
    text = "\n\n".join(f"FAISS fact number {i} about indexing." for i in range(6))
    pipeline = rag.RAGPipeline(chunk_size=60, chunk_overlap=0)
    assert pipeline.ingest([Document(text, metadata={"source": "facts.md"})]) > 1
    assert len(pipeline.retrieve("FAISS fact")) > 1
    assert pipeline.ask("FAISS fact").sources == ["facts.md"]


def test_rag_handles_braces_in_documents():
    pipeline = rag.RAGPipeline()
    pipeline.ingest([Document("Config uses {curly} braces.")])
    assert pipeline.ask("Which braces?").text == "Config uses {curly} braces."


def test_rag_rejects_empty_question():
    with pytest.raises(ValueError):
        rag.RAGPipeline().ask("  ")


# Top-k retrieval


def test_top_k_orders_results_and_breaks_ties_by_index():
    documents = [[0.0, 1.0], [1.0, 0.0], [2.0, 0.0], [1.0, 1.0]]
    for hits in (
        retrieval.top_k([1.0, 0.0], documents, k=3),
        retrieval.VectorIndex(documents).search([1.0, 0.0], k=3),
    ):
        assert [index for index, _ in hits] == [1, 2, 3]
        assert [score for _, score in hits] == pytest.approx([1.0, 1.0, 0.7071], abs=1e-4)


@pytest.mark.parametrize("k", [1, 7, 50, 80])
def test_top_k_versions_agree(k):
    rng = np.random.default_rng(k)
    documents, query = rng.normal(size=(50, 8)), rng.normal(size=8)
    slow = retrieval.top_k(query, documents, k)
    fast = retrieval.VectorIndex(documents).search(query, k)
    assert [i for i, _ in slow] == [i for i, _ in fast]
    assert len(slow) == min(k, 50)


def test_top_k_edge_cases():
    assert retrieval.top_k([1.0], [], k=3) == []
    assert retrieval.VectorIndex(np.empty((0, 2))).search([1.0, 0.0], k=3) == []
    with pytest.raises(ValueError):
        retrieval.top_k([1.0], [[1.0]], k=0)
    with pytest.raises(ValueError):
        retrieval.top_k([1.0], [[1.0, 2.0]], k=1)
    with pytest.raises(ValueError):
        retrieval.VectorIndex([[1.0, 2.0]]).search([1.0], k=1)


def test_top_k_matches_faiss():
    faiss = pytest.importorskip("faiss")
    rng = np.random.default_rng(0)
    documents = rng.normal(size=(200, 16)).astype("float32")
    query = rng.normal(size=(1, 16)).astype("float32")
    expected = [i for i, _ in retrieval.VectorIndex(documents).search(query[0], k=10)]
    faiss.normalize_L2(documents)
    faiss.normalize_L2(query)
    index = faiss.IndexFlatIP(16)
    index.add(documents)
    _, found = index.search(query, 10)
    assert found[0].tolist() == expected


# Tokenizers


def test_word_tokenizer():
    words = tokenizer.WordTokenizer(["the cat sat.", "the dog"])
    assert words.decode(words.encode("The cat ran.")) == "the cat <unk> ."


@pytest.mark.parametrize(
    "text", ["", "lowest newest", "  two  spaces\n\ttabs ", "héllo 世界 🚀", "a_b, c!? 42"]
)
def test_bpe_round_trip(text):
    bpe = tokenizer.BPETokenizer()
    assert bpe.decode(bpe.encode(text)) == text
    bpe.train("low lower lowest newer newest 世界 " * 10, vocab_size=300)
    assert bpe.decode(bpe.encode(text)) == text


def test_bpe_learns_most_frequent_pair_first():
    bpe = tokenizer.BPETokenizer()
    bpe.train("aaabdaaabac", vocab_size=257)
    assert bpe.merges == {(97, 97): 256}
    assert bpe.encode("aaab") == [256, 97, 98]


def test_bpe_compresses_and_stops_early():
    bpe = tokenizer.BPETokenizer()
    bpe.train("lowest " * 50, vocab_size=10_000)
    assert len(bpe.vocab) < 300
    assert len(bpe.encode("lowest")) < len("lowest")


def test_bpe_retraining_discards_old_state():
    bpe = tokenizer.BPETokenizer()
    bpe.train("abab abab", vocab_size=260)
    bpe.encode("abab")
    bpe.train("xyxy xyxy", vocab_size=260)
    assert bpe.encode("abab") == list(b"abab")


def test_bpe_partial_character_and_small_vocab():
    bpe = tokenizer.BPETokenizer()
    assert bpe.decode(bpe.encode("🚀")[:2]) == "\ufffd"
    with pytest.raises(ValueError):
        bpe.train("text", vocab_size=100)


# Chunking


def test_chunk_tokens_example():
    expected = [[1, 2, 3, 4], [3, 4, 5, 6], [5, 6, 7]]
    assert chunking.chunk_tokens([1, 2, 3, 4, 5, 6, 7], 4, 2) == expected


def test_chunk_versions_agree_and_cover_everything():
    for length in range(12):
        for size in range(1, 6):
            for overlap in range(size):
                tokens = list(range(length))
                chunks = chunking.chunk_tokens(tokens, size, overlap)
                assert list(chunking.stream_chunks(iter(tokens), size, overlap)) == chunks
                rebuilt = chunks[0] + [t for c in chunks[1:] for t in c[overlap:]] if chunks else []
                assert rebuilt == tokens
                assert all(len(chunk) > overlap for chunk in chunks[1:])


def test_chunk_text():
    assert chunking.chunk_text("a b c d e", 3, 1) == ["a b c", "c d e"]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (3, 3), (3, 4), (3, -1)])
def test_chunking_rejects_bad_settings(size, overlap):
    with pytest.raises(ValueError):
        chunking.chunk_tokens([1, 2], size, overlap)
    with pytest.raises(ValueError):
        chunking.stream_chunks([1, 2], size, overlap)


# Deduplication

BASE = "the quick brown fox jumps over the lazy dog near the quiet river bank at dawn"


def test_exact_duplicates_keep_first_and_order():
    documents = ["Hello World", "b", "hello   world", "", " ", "ＨＥＬＬＯ world"]
    assert dedup.remove_exact_duplicates(documents) == ["Hello World", "b", ""]


@pytest.mark.parametrize("remove", [dedup.remove_near_duplicates, dedup.remove_near_duplicates_lsh])
def test_near_duplicates(remove):
    documents = [BASE, BASE + " today", "something else entirely here", "", ""]
    assert remove(documents) == [BASE, "something else entirely here", ""]
    assert remove([]) == []
    with pytest.raises(ValueError):
        remove(documents, threshold=0)


def test_lsh_matches_pairwise_version():
    rng = random.Random(0)
    vocabulary = [f"w{i}" for i in range(200)]
    documents = []
    for _ in range(30):
        words = rng.choices(vocabulary, k=40)
        documents += [" ".join(words), " ".join([*words, "extra"])]
    expected = dedup.remove_near_duplicates(documents)
    assert len(expected) == 30
    assert dedup.remove_near_duplicates_lsh(documents) == expected
