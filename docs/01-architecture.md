# Local File RAG: Architecture

This document explains what the system is made of, which technology each part uses, and how the parts fit together.

> Diagrams use [Mermaid](https://mermaid.js.org/). In VS Code, install the extension **Markdown Preview Mermaid Support**, then press `Cmd+Shift+V` (macOS) or `Ctrl+Shift+V` (Windows/Linux) to see them rendered.

## 1. What the system does

Local File RAG reads the files in a folder on your computer, turns their text into numbers that capture meaning (embeddings), and stores those numbers in a local index. When you ask a question, it finds the pieces of your files whose meaning is closest to the question and shows them with their file names and line numbers.

Everything runs on your machine. No file content is sent to a cloud service. The only network use is a one-time download of the embedding model.

| Term | Plain meaning |
|------|---------------|
| RAG | Retrieval Augmented Generation. Find relevant text first, then (optionally) use it to write an answer. |
| Chunk | A small slice of a file (about 500 tokens) so that search points at a specific place, not a whole file. |
| Embedding | A list of 384 numbers that represents the meaning of a chunk or question. |
| Vector index | A structure that finds the closest embeddings quickly. |
| Top-k | How many best matches to return. |

## 2. System context

```mermaid
flowchart LR
    U([User]) -->|rag index / search / ask / stats| CLI[Local File RAG CLI]
    CLI -->|reads| FS[(Local files<br/>.py .md .txt .json ...)]
    CLI <-->|loads / saves| IDX[(Index on disk<br/>vector.index + metadata.db)]
    CLI -.->|one-time model download| HF[(Hugging Face Hub)]
    CLI -.->|optional, not wired by default| LLM[[Local LLM]]
```

Solid lines are always used. Dotted lines are one-time or optional.

## 3. Component architecture

```mermaid
flowchart TB
    subgraph Interface["Interface layer"]
        MAIN["main.py<br/>Click commands"]
        RC["cli.py<br/>RAGCLI handler"]
        CFG["config.py<br/>constants + colors"]
    end

    subgraph Core["Core layer"]
        SE["search.py<br/>SearchEngine"]
        AG["answer.py<br/>AnswerGenerator"]
    end

    subgraph Processing["Processing layer"]
        FD["discovery.py<br/>FileDiscovery"]
        TC["chunking.py<br/>TextChunker"]
        EG["embeddings.py<br/>EmbeddingGenerator"]
    end

    subgraph Storage["Storage layer"]
        VS["vector_store.py<br/>VectorStore"]
        FAISS[("FAISS index<br/>vector.index")]
        SQL[("SQLite<br/>metadata.db")]
    end

    MAIN --> RC
    RC --> SE
    RC --> AG
    AG --> SE
    SE --> FD
    SE --> TC
    SE --> EG
    SE --> VS
    VS --> FAISS
    VS --> SQL
    CFG -.-> RC
    CFG -.-> FD
```

### Component responsibilities

| Component | File | Responsibility |
|-----------|------|----------------|
| CLI commands | `src/rag/main.py` | Defines `index`, `search`, `ask`, `stats` and validates arguments. |
| CLI handler | `src/rag/cli.py` | Wires the engine and answer generator together, prints results, loads and saves the index. |
| Configuration | `src/rag/config.py` | Model name, chunk size, supported file types, excluded folders, index location. |
| File discovery | `src/rag/discovery.py` | Walks a folder, keeps supported file types, skips hidden files and folders like `.git`, `node_modules`, `.venv`. |
| Text chunker | `src/rag/chunking.py` | Splits text into overlapping chunks using the `tiktoken` tokenizer and records line ranges. |
| Embedding generator | `src/rag/embeddings.py` | Loads the sentence-transformers model on first use and turns text into 384-number vectors. |
| Vector store | `src/rag/vector_store.py` | Stores vectors in FAISS, stores chunk text and file info in SQLite, and runs nearest-neighbour search. |
| Search engine | `src/rag/search.py` | Orchestrates indexing (discover, chunk, embed, store) and querying (embed question, search, rank). |
| Answer generator | `src/rag/answer.py` | Builds source citations. Uses an LLM only if one is supplied; otherwise returns retrieval-only results. |

## 4. Technology stack

```mermaid
flowchart LR
    subgraph Language
        PY[Python 3.10+]
    end
    subgraph Libraries
        CLICK[Click<br/>command line]
        TIK[tiktoken<br/>tokenizer]
        ST[sentence-transformers<br/>all-MiniLM-L6-v2]
        NP[NumPy<br/>arrays]
        FA[faiss-cpu<br/>vector search]
        SQ[SQLite<br/>Python stdlib]
    end
    subgraph Testing
        PT[pytest]
        HY[Hypothesis]
    end
    PY --> CLICK & TIK & ST & NP & FA & SQ
    PY --> PT & HY
```

| Need | Technology | Why it was chosen |
|------|------------|-------------------|
| Command line | Click | Simple, well-documented commands and help text. |
| Counting and splitting text | tiktoken (`cl100k_base`) | Fast, consistent token counts. |
| Meaning vectors | sentence-transformers, model `all-MiniLM-L6-v2` | Small (about 90 MB), runs on CPU, 384 dimensions. |
| Fast similarity search | FAISS (`IndexFlatL2`) | Exact nearest-neighbour search, no server needed. |
| Chunk metadata | SQLite | Built into Python, a single file, no setup. |
| Numeric arrays | NumPy | Required by FAISS and sentence-transformers. |
| Tests | pytest, Hypothesis | Unit and property-based testing. |

## 5. Deployment view

Everything lives in one process on your laptop.

```mermaid
flowchart TB
    subgraph Laptop["Your computer"]
        subgraph VSCode["VS Code"]
            TERM[Integrated terminal<br/>.venv activated]
        end
        subgraph Proc["Python process: rag"]
            APP[Local File RAG]
            MODEL[Embedding model<br/>cached in memory]
        end
        subgraph Disk["Disk"]
            SRC[(Your project files)]
            INDEXD[(".kiro/specs/local-file-rag/index/")]
            CACHE[("~/.cache/huggingface<br/>model cache")]
        end
    end
    TERM --> APP
    APP --> MODEL
    APP --> SRC
    APP --> INDEXD
    MODEL --> CACHE
```

## 6. Index storage layout

The index is written to `.kiro/specs/local-file-rag/index/` relative to the folder you run `rag` from.

| File | Contents |
|------|----------|
| `vector.index` | FAISS index holding one 384-number vector per chunk. |
| `metadata.db` | SQLite database with table `chunks` (text, source file, line range, token count) and table `index_meta`. |

## 7. Current limitations

These are worth knowing before you rely on the tool:

- **Answers are retrieval-only by default.** The `--llm` flag exists, but the CLI does not connect a local language model, so it prints a warning and falls back to retrieval-only results.
- **Re-indexing adds to the index.** Running `rag index` again appends chunks instead of replacing them, and `--force` does not clear the old index. To start clean, delete the index folder first (see the user guide).
- **The index location depends on your current folder.** The path is relative, so run `rag` from the same folder each time.
- **Only 12 file types are indexed.** `.py .txt .md .json .yaml .yml .toml .js .ts .html .css .sql`.
- **Score is a rough guide.** It is derived from L2 distance and is useful for ranking, not as a precise percentage.
