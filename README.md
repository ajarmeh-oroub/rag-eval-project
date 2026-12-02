# RAG Evaluation Framework

A framework for evaluating a Retrieval-Augmented Generation (RAG) chatbot using [Ragas](https://github.com/explodinggecko/ragas), built around a custom document corpus on Jordan health-policy financing.

This project was built as a hands-on exploration of RAG evaluation methodology, written entirely from scratch, chunking, embedding, retrieval, test-set generation, and scoring, rather than relying on a pre-built pipeline.

## What it does

The framework answers one question: **how good are this RAG chatbot's answers, and why?**

It does that in two stages:

1. **Test-set generation** (`generate_testset.py`): reads the document corpus, chunks it, and uses an LLM to generate a question/answer pair grounded in each chunk. This produces a test set where every question has a known correct answer and a known source passage.
2. **Evaluation** (`evaluate.py`): runs the RAG chatbot against every question in the test set, then scores each answer using four Ragas metrics, comparing the chatbot's actual retrieval and generation against the expected answer and source passage.

## Architecture

```
Documents (.txt)
      │
      ▼
  Chunker  ──────────────┐
      │                  │
      ▼                  ▼
  Embedder        Test-set generator (LLM)
      │                  │
      ▼                  ▼
 Vector Store      testset.csv (question, answer, reference_context)
      │                  │
      ▼                  │
   ChatBot  ◄─────────────
      │
      ▼
  Evaluator (Ragas) ──► evaluation_results.csv
```

Each component (`Embedder`, `VectorStore`, `ChatBot`) is built with dependency injection, every class receives its dependencies through its constructor rather than creating them internally, which keeps the pieces independently testable and swappable ( a different embedding model or vector store could be dropped in without touching the chatbot).

## Tech stack

- **Python 3.12**, managed with `uv`
- **Google Gemini** (`gemini-flash-lite-latest` / `gemini-3.5-flash-lite`) as both the chatbot's LLM and the Ragas judge LLM
- **Ragas 0.4.3** for evaluation metrics
- **pandas** for results analysis (see `notebooks/walkthrough.ipynb`)

## Project structure

```
rag-eval-project/
├── src/rag_eval_project/
│   ├── chunker.py        # Document loading + chunking
│   ├── embedder.py       # Embedding generation
│   ├── vector_store.py   # Vector storage + retrieval
│   ├── chatbot.py        # RAG chatbot (retrieval + generation)
│   ├── generate_testset.py  # LLM-based test-set generation
│   └── evaluate.py       # Runs the chatbot against the test set and scores it
├── data/
│   ├── documents/        # Source corpus (.txt files)
│   └── testset.csv       # Generated question/answer/context triples
├── results/
│   └── evaluation_results.csv  # Final Ragas scores
├── notebooks/
│   └── walkthrough.ipynb # Results analysis
└── .env                   # GEMINI_API_KEY (not committed)
```

## Setup

```bash
uv sync
```

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_api_key_here
```

## Usage

**1. Generate the test set** (only needs to be run once per document corpus):

```bash
uv run python -m rag_eval_project.generate_testset
```

This produces `data/testset.csv`.

**2. Run the evaluation:**

```bash
uv run python -m rag_eval_project.evaluate
```

This runs the chatbot against every question in the test set and writes scored results to `results/evaluation_results.csv`.

> Note: both scripts call the Gemini API repeatedly and include rate-limit pacing to stay within the free-tier quota. A full run of 15 questions takes several minutes.

## Evaluation metrics

Four Ragas metrics are used, each capturing a different failure mode:

| Metric | What it measures |
|---|---|
| **Faithfulness** | Does the answer stick to what's actually in the retrieved context, or does it hallucinate? |
| **Answer Relevancy** | Does the answer actually address the question asked? |
| **Context Precision** | Of what was retrieved, how much was actually relevant? |
| **Context Recall** | Did retrieval surface everything needed to answer correctly? |

## Findings

Running the full pipeline against the real document corpus surfaced a concrete data-quality issue: one test question, *"What is the title or heading of the provided passage?"*, scored **Answer Relevancy = 0.0**, while every other question scored between roughly 0.6 and 1.0.

This question was generated from a chunk that was only a document title, with no real content. It's a useful finding in its own right: it shows that **chunking quality directly affects test-set quality**, and that a title-only chunk produces a degenerate question an LLM can't meaningfully answer, which Answer Relevancy correctly penalized.

By contrast, Faithfulness, Context Precision, and Context Recall were uniformly close to 1.0 across nearly every row. That's worth treating as a flag rather than a clean result: it may reflect a genuinely easy retrieval task (a small, well-separated corpus), or it may mean those three metrics aren't discriminating much on this test set. Answer Relevancy was the only metric that showed meaningful variance, which is itself an interesting observation about where each metric's signal actually comes from.

## Known limitations / possible next steps

- The test set currently has no hand-written "unanswerable" questions, so the framework hasn't been checked on whether the chatbot appropriately declines to answer when it shouldn't.
- Very short chunks (like the title-only one above) could be filtered out before test-set generation to avoid degenerate questions.
- The uniformity of Faithfulness/Context Precision/Context Recall scores would benefit from a larger or more varied corpus to see whether they still discriminate between good and bad answers.