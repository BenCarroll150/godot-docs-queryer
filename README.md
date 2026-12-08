# Godot Documentation Queryer

Godot Documentation Queryer is a local retrieval-augmented generation (RAG) application for asking questions about the Godot engine. It retrieves relevant passages from the bundled Godot HTML documentation, and it can optionally include GDScript, C#, scene, and resource files from one of your Godot projects.

The project provides a PyQt6 desktop GUI and a command-line interface. Generated answers are produced by an OpenAI-compatible chat-completions API, while document retrieval uses the `intfloat/e5-base-v2` sentence embedding model.

## Features

- Semantic search across Godot documentation HTML files
- Optional retrieval from your own Godot project code
- Source balancing for documentation and project code
- Documentation-only and code-only source filters
- Interactive and single-query CLI modes
- PyQt6 GUI with chat history, retrieval settings, and retrieved-context display
- Conversation logging
- Incremental updates for changed Godot project files
- Source references and optional model reasoning details

## Requirements

- Windows, Linux, or macOS
- Python 3.12 or newer
- An OpenAI-compatible chat-completions server
- Sufficient disk space and memory for the Hugging Face embedding model
- An NVIDIA GPU is optional; PyTorch will use CUDA when available

The default chat server is:

```text
http://localhost:8000/v1/chat/completions
```

The default model name is:

```text
JunHowie/Qwen3-8B-GPTQ-Int4
```

Both values can be changed in `conversation.py`.

## Installation

Clone or download this repository, open a terminal in the project directory, and install the dependencies.

### Using uv

```powershell
uv sync
```

### Using pip

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
```

The `en_core_web_sm` spaCy model is included as a direct URL dependency in `pyproject.toml`.

Before using the application, start a compatible local chat server and verify that it is listening at the URL configured in `conversation.py`.

## Prepare the Documentation Index

The repository may already contain processed embeddings under `processed_docs/`. If those files are missing or stale, generate them from the bundled `godot-docs/` HTML tree.

To index the documentation only:

```powershell
python setup_code_rag.py --docs-only
```

To add a Godot project to the same index:

```powershell
python setup_code_rag.py --project-dir "C:\path\to\your\godot-project"
```

The setup script:

- Processes HTML documentation from `godot-docs/`
- Processes GDScript (`*.gd`), C# (`*.cs`), and scene (`*.tscn`) files
- Writes chunks and metadata to `processed_docs/`
- Generates embeddings with the E5 model
- Uses `--force` to reprocess existing data

You can also let the script search the current directory or a custom directory for `project.godot` files:

```powershell
python setup_code_rag.py
python setup_code_rag.py --search-dir "C:\projects\Godot"
```

## Run the Desktop GUI

```powershell
python gui.py
```

The GUI includes:

- A chat panel for asking questions
- **Number of Results**: controls how many retrieval chunks are sent to the model
- **Similarity Threshold**: filters results below the selected cosine-similarity threshold
- **Show Model's Thoughts**: displays the model's thinking section when the server response includes it
- **Source Balance**:
  - **Balanced (60% docs, 40% code)** for mixed documentation and project context
  - **All sources (by relevance)** for similarity-only ranking
  - **Documentation only**
  - **Code only**
- A context panel showing the passages used for the latest answer
- A button for clearing conversation history

## Run the CLI

Start interactive mode:

```powershell
python main.py
```

Run one query:

```powershell
python main.py --query "How do I create a new scene?"
```

Control retrieval:

```powershell
python main.py --query "How do I use signals?" --num-results 3 --threshold 0.7
```

Enable console and detailed logging output:

```powershell
python main.py --query "What is a Node?" --verbose
```

Specify a custom log file:

```powershell
python main.py --interactive --log-file "logs/custom.log"
```

CLI options:

| Option | Description | Default |
| --- | --- | --- |
| `-i`, `--interactive` | Run interactive mode | Used when `--query` is omitted |
| `-q`, `--query TEXT` | Answer one query and exit | None |
| `-n`, `--num-results INTEGER` | Maximum number of retrieval results | `5` |
| `-t`, `--threshold FLOAT` | Minimum cosine-similarity score | `0.5` |
| `-v`, `--verbose` | Enable detailed output and console logging | Disabled |
| `--log-file PATH` | Write logs to a custom path | `logs/conversation_<timestamp>.log` |

Interactive commands are `help`, `clear`, `verbose`, `exit`, and `quit`.

## Updating Project Code

After changing files in an indexed Godot project, use the incremental updater:

```powershell
python update_code_embeddings.py --project-dir "C:\path\to\your\godot-project"
```

Check for changes without updating:

```powershell
python update_code_embeddings.py --project-dir "C:\path\to\your\godot-project" --check-only
```

Force a full rebuild:

```powershell
python update_code_embeddings.py --project-dir "C:\path\to\your\godot-project" --force-rebuild
```

The updater tracks `.gd`, `.cs`, `.tscn`, and `.tres` files by MD5 hash. It performs an incremental update for smaller changes and a full rebuild when more than 50 files have changed.

## Project Layout

```text
main.py                    CLI entry point
gui.py                     PyQt6 desktop entry point
conversation.py            Conversation history and chat-completions client
retrieval_system.py        Embedding search and source filtering
docs_processor.py          HTML and Godot source chunk processing
embeddings_generator.py    E5 embedding generation
setup_code_rag.py          Initial documentation and code indexing
update_code_embeddings.py  Incremental code-index updates
godot-docs/                Bundled Godot HTML documentation
processed_docs/            Generated chunks, metadata, and embeddings
logs/                      Conversation and GUI log files
CODE_RAG_SETUP.md          Detailed Godot project indexing guide
test_context_injection.py  RAG context injection test
```

## Configuration

The retrieval model and indexed files are configured in `retrieval_system.py`:

- Embedding model: `intfloat/e5-base-v2`
- Embeddings: `processed_docs/chunk_embeddings.npz`
- Metadata: `processed_docs/chunk_metadata.json`

The chat API and generation settings are configured in `conversation.py`:

- API URL: `http://localhost:8000/v1/chat/completions`
- Model: `JunHowie/Qwen3-8B-GPTQ-Int4`
- Temperature
- Maximum response tokens
- Maximum context length

> Note: Update the model name consistently with the model loaded by your local chat server.

## Example Queries

- "How do I emit and connect a signal?"
- "What is the difference between `_process` and `_physics_process`?"
- "Show me how this project handles player movement."
- "Which scripts implement an Area2D?"
- "How should I configure a CharacterBody2D?"
- "Compare my save/load implementation with the Godot documentation."
- "What does this method do and where is it used?"

## Troubleshooting

### Chat requests fail

- Confirm that the local chat server is running.
- Confirm the server exposes `POST /v1/chat/completions`.
- Verify `DEFAULT_API_URL` and `DEFAULT_MODEL` in `conversation.py`.
- Check `logs/` for API or application errors.

### Retrieval files are missing

Run:

```powershell
python setup_code_rag.py --docs-only
```

This recreates the processed documentation chunks and embeddings.

### No code results appear

- Confirm the project contains `project.godot`.
- Pass the project directory with `--project-dir`.
- Check that the project contains `.gd`, `.cs`, `.tscn`, or `.tres` files.
- Select **Code only** or **Balanced** in the GUI.
- Lower the similarity threshold if relevant chunks are being filtered out.

### CUDA or model loading problems

The application falls back to CPU if CUDA is unavailable. On a low-memory system, use CPU, close other GPU-intensive applications, or choose a smaller model through a separate OpenAI-compatible server.

### Processed code is stale

Run the incremental updater with `--check-only` to inspect detected changes, then run it again without that option to regenerate the index.

## Testing

Run the included context-injection test:

```powershell
python test_context_injection.py
```