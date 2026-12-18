# AI Engineer Interview Prep 🚀

A practical collection of **AI Engineer and GenAI Engineer interview coding challenges**, implemented from scratch using Python.

This repository focuses on building a strong understanding of the engineering fundamentals behind Machine Learning, Deep Learning, NLP, Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), and Agentic AI.

The goal is simple: **Understand the concepts, implement them from scratch, and become confident solving AI engineering problems in live coding interviews.**

---

## 🎯 What You'll Find Here

- Python coding challenges and problem-solving.
- Machine Learning algorithms implemented from scratch.
- Deep Learning and Transformer fundamentals.
- RAG pipelines and vector similarity search.
- LLM tokenization and context management.
- Agentic AI architecture and task orchestration.
- Asynchronous programming and inference optimization.
- Backend engineering and system design fundamentals.

## 📚 Coding Challenges

### 1. Machine Learning & Mathematics

| # | Challenge | Difficulty | Status |
|---|---|---|---|
| 01 | [Implement Cosine Similarity from Scratch](01-machine-learning/cosine-similarity/) | Medium | ✅ |
| 02 | [Implement Gradient Descent from Scratch](01-machine-learning/gradient-descent/) | Medium | ✅ |
| 03 | [Implement Softmax Without Libraries](01-machine-learning/softmax/) | Medium | ✅ |

### 2. RAG & NLP Engineering

| # | Challenge | Difficulty | Status |
|---|---|---|---|
| 04 | [Implement a RAG Pipeline Using LangChain](02-rag-and-nlp/rag-pipeline/) | Advanced | ✅ |
| 05 | [Find Top-K Similar Documents](02-rag-and-nlp/top-k-retrieval/) | Medium | ✅ |
| 06 | [Implement a Text Tokenizer](02-rag-and-nlp/text-tokenizer/) | Medium | ✅ |
| 07 | [Implement Sliding-Window Text Chunking](02-rag-and-nlp/sliding-window-chunking/) | Medium | ✅ |
| 08 | [Remove Duplicate Documents Efficiently](02-rag-and-nlp/document-deduplication/) | Easy | ✅ |

### 3. Deep Learning & Transformer Engineering

| # | Challenge | Difficulty | Status |
|---|---|---|---|
| 09 | [Implement Self-Attention Mechanism](03-deep-learning/self-attention/) | Advanced | ✅ |

### 4. Agentic AI & LLM Engineering

| # | Challenge | Difficulty | Status |
|---|---|---|---|
| 10 | [Build a Priority-Based Agent Task Scheduler](04-agentic-ai/priority-task-scheduler/) | Advanced | ✅ |
| 11 | [Implement Asynchronous Batch Inference](04-agentic-ai/async-batch-inference/) | Advanced | ✅ |
| 12 | [Implement Conversation Memory with a Token Budget](04-agentic-ai/conversation-memory/) | Advanced | ✅ |

### 5. Backend Engineering & DSA

| # | Challenge | Difficulty | Status |
|---|---|---|---|
| 13 | [Implement an API Rate Limiter](05-backend-and-dsa/api-rate-limiter/) | Medium | ✅ |

---

## ⚡ Getting Started

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest                                                  # run all tests
python 01-machine-learning/cosine-similarity/solution.py  # run one demo
```

No API keys are needed. Each challenge folder has a `README.md` with the theory, complexity and interview questions, and a `solution.py` with the code and a small demo.

To also compare the implementations with PyTorch, Scikit-learn and FAISS, run `pip install -r requirements-optional.txt`. Those tests are skipped when the packages are missing.

**To practice:** read the problem statement, write your own version in `solution.py` with the same function names, and run `pytest`.

## 🛠️ Tech Stack

- **Language:** Python 3.11+
- **Machine Learning:** NumPy, with Scikit-learn for comparison
- **Deep Learning:** NumPy, with PyTorch for comparison
- **LLM Frameworks:** LangChain
- **Vector Search:** NumPy, with FAISS for comparison
- **Async Programming:** asyncio
- **Testing:** pytest

> For from-scratch implementations, avoid using libraries that directly solve the problem. Frameworks can be introduced in separate comparison implementations.

## 📂 Repository Structure

```text
ai-engineer-interview-prep/
│
├── 01-machine-learning/
│   ├── cosine-similarity/
│   ├── gradient-descent/
│   └── softmax/
│
├── 02-rag-and-nlp/
│   ├── rag-pipeline/
│   ├── top-k-retrieval/
│   ├── text-tokenizer/
│   ├── sliding-window-chunking/
│   └── document-deduplication/
│
├── 03-deep-learning/
│   └── self-attention/
│
├── 04-agentic-ai/
│   ├── priority-task-scheduler/
│   ├── async-batch-inference/
│   └── conversation-memory/
│
├── 05-backend-and-dsa/
│   └── api-rate-limiter/
│
├── tests/
├── pyproject.toml
├── requirements.txt
├── requirements-optional.txt
├── LICENSE
└── README.md
```

## 🧠 Implementation Guidelines

Every coding challenge should include:

1. **Problem Statement** – What needs to be implemented?
2. **Concept Explanation** – Understand the underlying theory.
3. **Approach** – Explain the algorithm and design decisions.
4. **From-Scratch Implementation** – Write the solution using Python.
5. **Optimized Implementation** – Improve performance where applicable.
6. **Example Input & Output** – Demonstrate the implementation.
7. **Time & Space Complexity** – Analyze computational efficiency.
8. **Edge Cases** – Handle empty inputs, invalid values, and boundary conditions.
9. **Interview Follow-up Questions** – Prepare for deeper technical discussions.
10. **Unit Tests** – Validate the implementation.

## 🚀 Learning Objectives

By completing these challenges, you should be able to:

- Implement core ML algorithms without depending on ML libraries.
- Understand vector similarity and semantic retrieval.
- Build RAG pipelines and document retrieval systems.
- Understand tokenization, chunking, and context-window management.
- Implement Transformer attention mechanisms.
- Build asynchronous inference workflows.
- Design task schedulers for AI agents.
- Implement memory management for LLM applications.
- Solve backend engineering and algorithmic problems.
- Explain your implementation confidently during live coding interviews.

## 📈 Progress Tracker

| Category | Total Challenges | Completed |
|---|---:|---:|
| Machine Learning & Mathematics | 3 | 3 |
| RAG & NLP | 5 | 5 |
| Deep Learning | 1 | 1 |
| Agentic AI & LLM Engineering | 3 | 3 |
| Backend & DSA | 1 | 1 |
| **Total** | **13** | **13** |

## 💡 Contribution & Future Expansion

This repository will continue to grow with additional interview challenges covering:

- Advanced Python and DSA
- Neural Networks and Backpropagation
- Embeddings and Vector Databases
- RAG Optimization and Evaluation
- Transformer Architecture
- LLM Inference Optimization
- Multi-Agent Systems
- MCP (Model Context Protocol)
- AI System Design
- Production AI Engineering

---

## ⭐ The Philosophy

**Don't just know how AI works. Know how to build it.**

Learn the mathematics. Understand the algorithms. Write the code. Optimize the implementation. Explain your decisions.

If this repository helps you prepare for AI Engineer interviews, consider giving it a ⭐.

---

**Maintained by [NotHarshhaa](https://github.com/NotHarshhaa)**
