# 04. RAG Pipeline Using LangChain

## Problem statement

Build a pipeline that indexes documents, retrieves the chunks relevant to a question, and generates an answer grounded in them, with its sources.

## Concept

An LLM only knows its training data. RAG fetches relevant text at question time and puts it in the prompt, so answers can use private or recent information and can be traced to a source.

```text
Ingest: documents → split → embed → vector store
Ask:    question  → embed → top-k chunks → prompt → LLM → answer + sources
```

## Approach

- `ingest` splits with `RecursiveCharacterTextSplitter`, which prefers paragraph and sentence breaks, and stores the embeddings in `InMemoryVectorStore`.
- `retrieve` takes the top-k chunks and drops those under `min_score`.
- `ask` runs a LangChain chain (`prompt | llm | parser`). With no relevant chunk, it declines without calling the LLM.

**The defaults are stand-ins.** `HashingEmbeddings` matches words rather than meaning, and the default "LLM" just returns the best-matching sentence. They let the code run without an API key. For real use, pass any LangChain models:

```python
RAGPipeline(embeddings=my_embeddings, llm=my_chat_model)
```

Tune `min_score` when you change embeddings, because each model has its own score range.

## Example

```python
pipeline = RAGPipeline()
pipeline.ingest([Document("FAISS is a library for vector search.", metadata={"source": "faiss.md"})])
pipeline.ask("What is FAISS?")
# Answer(text='FAISS is a library for vector search.', sources=['faiss.md'])
```

## Complexity

For n chunks of dimension d, a query takes O(n·d) for the exact scan plus the sort, and the index uses O(n·d) space. An approximate index such as HNSW makes queries roughly logarithmic in n.

## Edge cases

- An empty question raises `ValueError`.
- An empty index, or no relevant chunk, gives "I don't know".
- Several chunks from one document list that source once.

## Interview follow-ups

1. **How do you evaluate RAG?** Score retrieval (recall@k, MRR) and generation (faithfulness, relevance) separately, so you know which half failed.
2. **Retrieval misses exact terms such as error codes. What now?** Use hybrid search: combine BM25 with vectors, for example by reciprocal rank fusion, then rerank.
3. **How do you choose a chunk size?** Measure it. Small chunks retrieve precisely but lose context; large chunks dilute the embedding.
4. **What is the security risk?** Prompt injection through retrieved text. Telling the model to treat context as data helps but isn't a guarantee, so also limit what the model is able to do.
