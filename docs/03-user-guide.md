# Local File RAG: User Guide

A step-by-step guide to set up and use Local File RAG on your own computer with VS Code. No prior experience with RAG, Python environments or the command line is needed.

## What you will be able to do

Type a question in plain English, such as "where do we connect to the database?", and get back the files and line numbers in your project that best match. Your files never leave your computer.

**Time needed:** about 15 minutes, most of it waiting for downloads.

---

## Part 1. Before you start

You need three things.

| Requirement | How to check | Where to get it |
|-------------|--------------|-----------------|
| **VS Code** | Open it from your applications | https://code.visualstudio.com |
| **Python 3.10 to 3.12** (3.11 or 3.12 recommended) | Terminal: `python3 --version` | https://www.python.org/downloads |
| **About 2 GB free disk space** | Check your drive | Needed for the libraries and model |

You also need internet for the first setup only, to download libraries and the AI model. After that it works offline.

> **What is a terminal?** A text window where you type commands. In VS Code, open it from the menu: **Terminal > New Terminal**. Every command in this guide goes there. Type the command and press **Enter**.

### Recommended VS Code extensions

Open the Extensions panel (`Cmd+Shift+X` on macOS, `Ctrl+Shift+X` on Windows/Linux) and install:

- **Python** (by Microsoft), so VS Code understands Python
- **Markdown Preview Mermaid Support**, to see the diagrams in the `docs` folder

---

## Part 2. One-time setup

### Step 1. Open the project in VS Code

1. Open VS Code.
2. Choose **File > Open Folder...**
3. Select the `local_code_rag` folder and click **Open**.
4. If asked "Do you trust the authors?", choose **Yes, I trust the authors**.

### Step 2. Open a terminal

Choose **Terminal > New Terminal**. A panel opens at the bottom. Its prompt should end inside the `local_code_rag` folder.

### Step 3. Create a virtual environment

A virtual environment (called `.venv`) is a private box for this project's libraries, so they do not mix with other projects.

**macOS / Linux**
```bash
python3 -m venv .venv
```

**Windows (PowerShell)**
```powershell
py -m venv .venv
```

> If a `.venv` folder already exists in the project, you can skip this step.

### Step 4. Activate the virtual environment

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
.venv\Scripts\Activate.ps1
```

You should now see `(.venv)` at the start of your terminal line. That means it worked.

> **Windows error about scripts being disabled?** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.

### Step 5. Tell VS Code to use this environment

1. Press `Cmd+Shift+P` (macOS) or `Ctrl+Shift+P` (Windows/Linux).
2. Type **Python: Select Interpreter** and press Enter.
3. Choose the one that shows `.venv`.

### Step 6. Install the project

```bash
pip install --upgrade pip
pip install -e .
```

This downloads all the libraries (FAISS, sentence-transformers, Click and others). It can take several minutes. The `-e .` means "install this project so I can run it with the `rag` command".

### Step 7. Check that it works

```bash
rag --version
```

Expected output:
```
rag, version 0.1.0
```

If you see that, setup is done.

> **Command not found?** Your environment is probably not active. Repeat Step 4, then try again. As a fallback, `python -m rag --version` does the same thing.

---

## Part 3. Using it

The workflow has two stages: **index** once (the system reads your files), then **search or ask** as often as you like.

```mermaid
flowchart LR
    A[1. Index<br/>rag index] --> B[2. Search or ask<br/>rag search / rag ask] --> C[3. Read the results<br/>file, lines, preview]
    C -->|files changed| A
```

### Step 1. Choose the folder to read

Pick the folder whose files you want to search. Examples below use `.` which means "the folder I am in now". To use another folder, replace `.` with its path, for example `~/Documents/notes`.

### Step 2. Build the index

```bash
rag index .
```

What happens:
1. The tool finds supported files in the folder, skipping hidden files and folders such as `.git`, `node_modules` and `.venv`.
2. It splits each file into small pieces.
3. It converts each piece into numbers that represent its meaning.
4. It saves everything in a local index folder.

**The first run is slower** because it downloads the AI model (about 90 MB) once. Later runs reuse it.

Expected ending:
```
Indexed 48 chunks
Indexing complete: 48 chunks indexed
```
The number depends on how many files you have.

Supported file types: `.py .txt .md .json .yaml .yml .toml .js .ts .html .css .sql`

### Step 3. Look at the index status (optional)

```bash
rag stats
```

Example:
```
Index Statistics:
  Indexed: Yes
  Total chunks: 48
  Empty: No
  Embedding dimension: 384
  Model: sentence-transformers/all-MiniLM-L6-v2
```

### Step 4. Search

```bash
rag search "how to connect to the database"
```

Example output:
```
Found 5 results:

1. src/rag/vector_store.py:12-60 [0.742]
   """Vector storage module for the RAG system. ...
```

How to read each result:

| Part | Meaning |
|------|---------|
| `src/rag/vector_store.py` | The file that contains the match |
| `12-60` | The line numbers to open in that file |
| `[0.742]` | Match strength from 0 to 1. Higher means a closer match. |
| Text underneath | A preview of the matching passage |

> **Tip:** In VS Code you can hold `Cmd` (macOS) or `Ctrl` (Windows/Linux) and click a file path in the terminal to open it.

### Step 5. Ask a question

```bash
rag ask "How does the project split files into chunks?"
```

You get the most relevant passages with their sources. This is the retrieval-only mode, so the tool shows you the evidence and does not write a sentence-style answer. Read the top results to find your answer.

### Step 6. Get more or fewer results

Use `--top-k` (or `-k`) with a number from 1 to 20:

```bash
rag search "error handling" --top-k 10
```

### Step 7. Keep the index fresh

After you add or change files, run `rag index .` again.

> **Important:** re-indexing adds to the existing index and does not replace it, so old entries stay. For a clean rebuild, delete the index folder and index again:
>
> **macOS / Linux**
> ```bash
> rm -rf .kiro/specs/local-file-rag/index
> rag index .
> ```
> **Windows (PowerShell)**
> ```powershell
> Remove-Item -Recurse -Force .kiro\specs\local-file-rag\index
> rag index .
> ```

---

## Part 4. Command cheat sheet

| What you want | Command |
|---------------|---------|
| Index the current folder | `rag index .` |
| Index another folder | `rag index /path/to/folder` |
| Index without progress messages | `rag index . --quiet` |
| Search | `rag search "your query"` |
| Search, show 10 results | `rag search "your query" -k 10` |
| Search, hide scores | `rag search "your query" --no-scores` |
| Ask a question | `rag ask "your question"` |
| Check the index | `rag stats` |
| Show all help | `rag --help` |
| Help for one command | `rag search --help` |

Always put your query in quotes.

---

## Part 5. Tips for better results

- **Write full phrases, not single words.** "how are files split into chunks" works better than "chunks".
- **Describe the idea, not the exact words.** The system matches meaning, so "where do we store data" can find code that says `database`.
- **Check the score.** Results with very low scores are usually not relevant.
- **Run commands from the same folder each time.** The index location is relative to where you run `rag`. If you run it from a different folder, it will not find your index and will tell you to run `rag index`.
- **Keep it focused.** Indexing a smaller, relevant folder is faster and gives cleaner results than indexing your whole home directory.

---

## Part 6. Troubleshooting

| Problem | What it means | Fix |
|---------|---------------|-----|
| `command not found: rag` | The environment is not active, or install did not finish | Run Step 4 (activate), then `pip install -e .` again. Or use `python -m rag`. |
| `(.venv)` is missing from the prompt | Environment not active | Run the activate command from Step 4. |
| `No index found. Run 'rag index' first` | Nothing has been indexed from this folder | Run `rag index .` from the same folder you will search from. |
| `No results found.` | Index is empty or the query is blank | Run `rag stats`. If total chunks is 0, check that the folder has supported file types. |
| `Indexing complete: No files to index` | No supported files in that folder | Point to a folder with `.py`, `.md`, `.txt` and similar files. |
| Install fails mentioning `README.md` | The project file lists a README that is missing | Create an empty one: `touch README.md` (macOS/Linux) or `New-Item README.md` (Windows), then run `pip install -e .` again. |
| Model download fails, SSL or connection errors | No internet, or a network proxy blocks Hugging Face | Check your connection and retry. On a corporate network, ask IT about access to `huggingface.co`. |
| Errors on Python 3.13 or 3.14 | Some libraries may not support the newest Python yet | Create the environment with Python 3.11 or 3.12 (`python3.12 -m venv .venv`) and reinstall. |
| First command is very slow | The model is loading or downloading | Normal on first run. Later runs are faster. |
| `Warning: LLM model not available. Falling back to retrieval-only mode.` | You used `--llm` but no language model is connected | Expected. Drop the `--llm` flag, or see the integration guide to plug in your own model. |
| Results look outdated | Files changed since indexing | Clean rebuild as described in Step 7. |

---

## Part 7. Frequently asked questions

**Does my data leave my computer?**
No. Reading, indexing and searching are all local. The only download is the AI model on first run.

**Does it change my files?**
No. It only reads them. The only thing it writes is the index folder.

**Do I need a GPU or an API key?**
No. It runs on a normal CPU and needs no account or key.

**Where is the index stored?**
In `.kiro/specs/local-file-rag/index/`, inside the folder where you run `rag`. It contains `vector.index` and `metadata.db`.

**Can I use it without VS Code?**
Yes. Any terminal works, because `rag` is a normal command.

**Can it write a full written answer?**
Not yet by default. It returns the best matching passages with sources. The code has a place to plug in a local language model; see `docs/02-flows-dfd-integration.md`, section "Extending".

**How do I uninstall?**
Delete the project's `.venv` folder and the `.kiro/specs/local-file-rag/index` folder. To free the model download too, delete `~/.cache/huggingface`.

---

## Part 8. Quick start recap

```bash
# one time
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e .
rag --version

# every time you want to search
source .venv/bin/activate          # only if the terminal was closed
rag index .
rag search "what you are looking for"
rag ask "your question"
```

---

## Where to learn more

- `docs/01-architecture.md`: components, technology and limitations
- `docs/02-flows-dfd-integration.md`: flow, data flow and integration diagrams
