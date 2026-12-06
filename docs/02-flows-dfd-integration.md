# Local File RAG: Flow, Data Flow and Integration Diagrams

Companion to [01-architecture.md](01-architecture.md). It shows how work moves through the system, where data travels, and how the parts connect.

> Diagrams use Mermaid. In VS Code, install **Markdown Preview Mermaid Support** and open the preview.

## 1. Process flow: indexing (`rag index`)

```mermaid
flowchart TD
    A([Start: rag index PATH]) --> B{Folder exists?}
    B -- No --> E1[/Error: workspace not found/]
    B -- Yes --> C[Load existing index if present]
    C --> D[FileDiscovery: walk the folder]
    D --> F{Supported file type<br/>and not hidden or excluded?}
    F -- No --> D
    F -- Yes --> G[Read file<br/>UTF-8, fall back to latin-1]
    G --> H[TextChunker: split into ~500 token chunks<br/>50 token overlap, record line range]
    H --> I{More files?}
    I -- Yes --> D
    I -- No --> J[EmbeddingGenerator: encode all chunks<br/>384 numbers each]
    J --> K[VectorStore: add vectors to FAISS]
    K --> L[VectorStore: add text + metadata to SQLite]
    L --> M[Save index to disk]
    M --> N([Print: Indexed N chunks])
```

## 2. Process flow: search and ask (`rag search`, `rag ask`)

```mermaid
flowchart TD
    A([Start: rag search or rag ask QUERY]) --> B{Index loaded<br/>or found on disk?}
    B -- No --> E1[/Message: run rag index first/]
    B -- Yes --> C{Query empty?}
    C -- Yes --> E2[/No results/]
    C -- No --> D[EmbeddingGenerator: encode the query]
    D --> F[FAISS: find top-k nearest vectors]
    F --> G[SQLite: fetch text, file, lines for each hit]
    G --> H[Convert distance to score 0 to 1<br/>sort best first]
    H --> I{Command?}
    I -- search --> J[Print file:lines, score, preview]
    I -- ask --> K{--llm and LLM available?}
    K -- No --> L[Retrieval-only: print sources with previews]
    K -- Yes --> M[Build prompt from sources, LLM writes answer]
    M --> N[Print sources and answer text]
```

## 3. Sequence diagram: one question, end to end

```mermaid
sequenceDiagram
    actor User
    participant CLI as main.py (Click)
    participant H as RAGCLI
    participant SE as SearchEngine
    participant EG as EmbeddingGenerator
    participant VS as VectorStore
    participant FA as FAISS
    participant DB as SQLite

    User->>CLI: rag ask "how is auth handled?"
    CLI->>H: ask_command(query, top_k)
    H->>SE: load_index(INDEX_DIR)
    SE->>VS: load(index files)
    VS->>FA: read vector.index
    VS->>DB: open metadata.db
    H->>SE: search(query, top_k)
    SE->>EG: encode_single(query)
    EG-->>SE: 384-number vector
    SE->>VS: search(vector, top_k)
    VS->>FA: nearest neighbours
    FA-->>VS: ids + distances
    VS->>DB: SELECT chunk rows by id
    DB-->>VS: text, file, lines
    VS-->>SE: chunks + scores
    SE-->>H: ranked SearchResults
    H-->>User: sources with file:lines and previews
```

## 4. Data flow diagrams (DFD)

### Level 0: context diagram

```mermaid
flowchart LR
    USER([User])
    FILES[(Local files)]
    SYS((Local File RAG<br/>System))
    HF([Hugging Face Hub])

    USER -- commands + questions --> SYS
    SYS -- ranked sources + answers --> USER
    FILES -- file text --> SYS
    HF -. model files, first run only .-> SYS
```

### Level 1: main processes and data stores

```mermaid
flowchart TB
    USER([User])
    FILES[(D1: Local files)]
    D2[(D2: FAISS index<br/>vector.index)]
    D3[(D3: SQLite metadata<br/>metadata.db)]

    P1((1.0<br/>Discover<br/>files))
    P2((2.0<br/>Chunk<br/>text))
    P3((3.0<br/>Create<br/>embeddings))
    P4((4.0<br/>Store<br/>index))
    P5((5.0<br/>Search<br/>index))
    P6((6.0<br/>Format<br/>answer))

    USER -- folder path --> P1
    FILES -- file contents --> P1
    P1 -- file text + path --> P2
    P2 -- chunks + line ranges --> P3
    P3 -- chunk vectors --> P4
    P2 -- chunk text + metadata --> P4
    P4 -- vectors --> D2
    P4 -- text + metadata --> D3

    USER -- question --> P3
    P3 -- query vector --> P5
    D2 -- nearest ids + distances --> P5
    D3 -- chunk text + file + lines --> P5
    P5 -- ranked results --> P6
    P6 -- sources + answer --> USER
```

### Data dictionary

| Data item | Description | Where it lives |
|-----------|-------------|----------------|
| File text | Raw content of a supported file | Local disk (read only) |
| Chunk | Text slice with `file_path`, `start_line`, `end_line`, `token_count` | SQLite table `chunks` |
| Embedding | 384 float32 numbers per chunk or query | FAISS `vector.index` |
| Query vector | Embedding of the user question | Memory only, not stored |
| Search result | Chunk text, file, lines, score between 0 and 1 | Memory, printed to terminal |

## 5. Integration diagram

Shows how the project connects to libraries, the operating system and external services.

```mermaid
flowchart TB
    subgraph User["User side"]
        VSC[VS Code<br/>integrated terminal]
        SH[Shell: zsh / bash / PowerShell]
    end

    subgraph App["Local File RAG (Python package: rag)"]
        EP["Entry point<br/>rag = rag.main:main<br/>python -m rag"]
        CORE[Core modules]
    end

    subgraph Libs["Python libraries (installed in .venv)"]
        CK[Click]
        TK[tiktoken]
        STF[sentence-transformers<br/>+ PyTorch]
        FS[faiss-cpu]
        SQ[sqlite3]
        NPY[NumPy]
    end

    subgraph OS["Operating system"]
        DISK[(File system)]
        HFC[("HF model cache<br/>~/.cache/huggingface")]
    end

    subgraph Ext["External, optional"]
        HUB[Hugging Face Hub<br/>first run download]
        LLM[Local LLM<br/>not connected by default]
    end

    VSC --> SH --> EP
    EP --> CK
    EP --> CORE
    CORE --> TK
    CORE --> STF
    CORE --> FS
    CORE --> SQ
    CORE --> NPY
    CORE --> DISK
    STF --> HFC
    HFC -. cache miss .-> HUB
    CORE -. extension point .-> LLM
```

### Integration points

| Integration | Direction | Protocol or format | Notes |
|-------------|-----------|--------------------|-------|
| VS Code terminal to `rag` | In | Command line | Run inside the activated `.venv`. |
| `rag` to local files | In | File system reads | Read only. Nothing in your project is modified. |
| `rag` to index folder | In and out | FAISS binary file, SQLite file | Created under `.kiro/specs/local-file-rag/index/`. |
| `sentence-transformers` to Hugging Face | In, first run | HTTPS | Downloads about 90 MB once, then cached. Works offline afterwards. |
| `AnswerGenerator` to LLM | Out, optional | Python object with a `generate(prompt)` method | Extension point. Pass an object that has this method when you build `AnswerGenerator(search_engine, llm_model=...)`. |

### Extending: plugging in your own LLM

`AnswerGenerator` accepts any object that has a `generate(prompt: str) -> str` method. Example using the Python API:

```python
from rag.search import SearchEngine
from rag.answer import AnswerGenerator

class MyLLM:
    def generate(self, prompt: str) -> str:
        # call your local model here (for example Ollama or llama.cpp)
        return "..."

engine = SearchEngine()
engine.load_index()
generator = AnswerGenerator(engine, llm_model=MyLLM())
answer = generator.ask("how does indexing work?", use_llm=True)
print(answer.text)
```
