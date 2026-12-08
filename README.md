# Godot Documentation Queryer

Godot Documentation Queryer is a local retrieval-augmented generation (RAG) application for asking questions about the Godot engine. It retrieves relevant passages from a locally indexed Godot HTML documentation release, and it can optionally include GDScript, C#, scene, and resource files from one of your Godot projects.

The project provides a PyQt6 desktop GUI and a command-line interface. Generated answers are produced by an OpenAI-compatible chat-completions API, while document retrieval uses the `intfloat/e5-base-v2` sentence embedding model.

## Features

- Semantic search across Godot documentation HTML files
- Optional retrieval from your own Godot project code
- Source balancing for documentation and project code
- Documentation-only and code-only source filters
- Interactive and single-query CLI modes
- PyQt6 GUI with chat history, retrieval settings, and retrieved-context display
- Conversation logging
- Safe rebuilds for changed Godot project files
- Source references and optional model reasoning details

## Requirements

- Windows, Linux, or macOS
- Python 3.12 or newer
- An OpenAI-compatible chat-completions server
- Sufficient disk space and memory for the Hugging Face embedding model
- An NVIDIA GPU is optional; PyTorch will use CUDA when available

The default chat server URL, model, and tokenizer are configured in the `[chat]` section of `godot_docs_queryer.toml`.

## Installation

Clone or download this repository, open a terminal in the project directory, and install the dependencies.

### Using uv

```bash
uv sync
```


The `en_core_web_sm` spaCy model is included as a direct URL dependency in `pyproject.toml`.

Before using the application, start a compatible local chat server and verify that it is listening at `chat.api_url` in `godot_docs_queryer.toml`.

## Prepare the Documentation Index

User-editable defaults are in [`godot_docs_queryer.toml`](./godot_docs_queryer.toml). The default Godot release is 4.4. The indexer uses a matching local HTML tree when available; otherwise it downloads and caches the configured language/version from the official documentation website under `.cache/godot-docs/<language>/<version>/`.

The configuration also controls:

| Section | Settings |
| --- | --- |
| `godot_docs` | Godot release, documentation language, local docs folder, download cache, download timeout |
| `chat` | OpenAI-compatible API URL, server model/tokenizer, system prompt, temperature, token limits, request timeout, optional API-key environment variable |
| `embeddings` | Sentence embedding model and chunk sizing/overlap |
| `retrieval` | Default result count, similarity threshold, and source balancing |
| `paths` | Processed index and log directories |

Change `chat.api_url` and `chat.model` to match your chat server. `chat.tokenizer` can differ from the server model when the server's model name is not a Hugging Face tokenizer ID. To use authentication, set `chat.api_key_env` to an environment-variable name and put the key in that environment variable—not in the TOML file. The system prompt supports `{docs_base_url}`, which is filled from the selected documentation version. `embeddings.overlap_tokens` is converted to an approximate word overlap when chunks are split. Retrieval defaults also initialize the CLI and GUI controls.

Paths in the configuration are relative to the configuration file. Restart the application after changing settings.

To index the documentation only:

```bash
uv run setup_code_rag.py --docs-only
```

To download the configured version again and rebuild its index:

```bash
uv run setup_code_rag.py --docs-only --refresh-docs
```

Change `godot_docs.version` in `godot_docs_queryer.toml` to index another released version. The version is also used in documentation source links. `--force` reprocesses the available local/cache files; `--refresh-docs` fetches the latest website content for the configured release first.

The setup script detects changes to the documentation release/language/local directory or embedding model/chunk settings and rebuilds the index accordingly.

To add a Godot project to the same index:

```bash
uv run setup_code_rag.py --project-dir "C:\path\to\your\godot-project"
```

To update only that project's code while retaining the existing documentation index:

```bash
uv run setup_code_rag.py --project-dir "C:\path\to\your\godot-project" --code-only
```

`--code-only` requires an existing `processed_chunks.json`, skips documentation processing and freshness checks, replaces previously indexed code chunks from that project, and rebuilds embeddings for the combined index. Run the normal setup first if no index exists.

The setup script:

- Processes HTML documentation from the configured version's local/cache directory
- Processes GDScript (`*.gd`), C# (`*.cs`), and scene (`*.tscn`) files
- Writes chunks and metadata to the configured processed-data directory (default `processed_docs/`)
- Generates embeddings with the E5 model
- Uses `--force` to reprocess existing data

You can also let the script search the current directory or a custom directory for `project.godot` files:

```bash
uv run setup_code_rag.py
uv run setup_code_rag.py --search-dir "C:\projects\Godot"
```

## Run the Desktop GUI

```bash
uv run gui.py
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

```bash
uv run main.py
```

Run one query:

```bash
uv run main.py --query "How do I create a new scene?"
```

Control retrieval:

```bash
uv run main.py --query "How do I use signals?" --num-results 3 --threshold 0.7
```

Enable console and detailed logging output:

```bash
uv run main.py --query "What is a Node?" --verbose
```

Specify a custom log file:

```bash
uv run main.py --interactive --log-file "logs/custom.log"
```

CLI options:

| Option | Description | Default |
| --- | --- | --- |
| `-i`, `--interactive` | Run interactive mode | Used when `--query` is omitted |
| `-q`, `--query TEXT` | Answer one query and exit | None |
| `-n`, `--num-results INTEGER` | Maximum number of retrieval results | Configured in TOML (default `5`) |
| `-t`, `--threshold FLOAT` | Minimum cosine-similarity score | Configured in TOML (default `0.5`) |
| `-v`, `--verbose` | Enable detailed output and console logging | Disabled |
| `--log-file PATH` | Write logs to a custom path | `<configured logs directory>/conversation_<timestamp>.log` |

Interactive commands are `help`, `clear`, `verbose`, `exit`, and `quit`.

## Updating Project Code

After changing files in an indexed Godot project, use the incremental updater:

```bash
uv run update_code_embeddings.py --project-dir "C:\path\to\your\godot-project"
```

Check for changes without updating:

```bash
uv run update_code_embeddings.py --project-dir "C:\path\to\your\godot-project" --check-only
```

Force a full rebuild:

```bash
uv run update_code_embeddings.py --project-dir "C:\path\to\your\godot-project" --force-rebuild
```

The updater tracks `.gd`, `.cs`, `.tscn`, and `.tres` files by MD5 hash. It rebuilds the complete local index when changes are detected so chunk, embedding, and metadata indexes stay aligned.

## Project Layout

```text
main.py                    CLI entry point
gui.py                     PyQt6 desktop entry point
conversation.py            Conversation history and chat-completions client
retrieval_system.py        Embedding search and source filtering
app_config.py              TOML configuration loading and validation
godot_docs_queryer.toml    User-editable application settings
docs_processor.py          HTML and Godot source chunk processing
embeddings_generator.py    E5 embedding generation
setup_code_rag.py          Initial documentation and code indexing
update_code_embeddings.py  Incremental code-index updates
godot-docs/                Bundled Godot HTML documentation
processed_docs/            Default location for generated chunks and embeddings
logs/                      Default location for conversation and GUI logs
CODE_RAG_SETUP.md          Detailed Godot project indexing guide
test_context_injection.py  RAG context injection test
```

## Configuration

Edit `godot_docs_queryer.toml` to change the chat endpoint/model, system prompt, response generation limits, embedding model/chunk settings, retrieval defaults, Godot documentation release/language, or data/log directories. Values are validated at startup, and relative paths are resolved from the TOML file. Restart the GUI/CLI after editing the file.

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
- Verify `chat.api_url` and `chat.model` in `godot_docs_queryer.toml`.
- Check the configured logs directory (default `logs/`) for API or application errors.

### Retrieval files are missing

Run:

```bash
uv run setup_code_rag.py --docs-only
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

```bash
uv run test_context_injection.py
```