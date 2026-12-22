# PDF-to-Chatbot Kit (100 MB PDF -> ChromaDB RAG -> JSONL Fine-Tune -> Streamlit + Telegram)

Built for Whop delivery & self-hosted AI workflows.

## Architecture
1. **PDF Ingestion (`core/pdf_processor.py`)**: Streams PDFs up to 100 MB using PyMuPDF and splits into overlapping chunks.
2. **Vector Store (`core/vector_store.py`)**: Builds and queries a persistent **ChromaDB** collection using local `sentence-transformers` embeddings.
3. **Synthetic Q&A JSONL (`core/qa_generator.py`)**: Converts chunks into instruction-tuning JSONL records (`instruction`, `input`, `output`) via Ollama, Groq, or OpenAI (BYOK). Requests default to one at a time to reduce rate-limit errors; transient HTTP 429 responses are retried with backoff, and concurrency is configurable in the app. Ollama generation disables extended reasoning and caps output at 512 tokens to reduce local inference time. If the provider reports exhausted quota or a billing limit, check that provider account's usage and billing settings.
4. **Fine-Tuning (`training/finetune_colab.ipynb`)**: Ready-to-run Colab notebook using Unsloth / QLoRA on open-source models (e.g., `Qwen/Qwen2.5-3B-Instruct` or `meta-llama/Llama-3.2-3B-Instruct`).
5. **Interfaces**:
   - **Streamlit UI (`app.py`)**: 3-tab dashboard (Upload & Index, Q&A JSONL Export, RAG Chat).
   - **Telegram Bot (`telegram_bot.py`)**: Retrieves relevant ChromaDB chunks for each question and sends those excerpts to `TELEGRAM_LLM_PROVIDER` (defaults to Groq) for a grounded answer, independently of `LLM_PROVIDER`.

## Quick Start (Windows PowerShell / Linux / macOS)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # cp .env.example .env on macOS/Linux
streamlit run app.py
```

## Supported document types

Upload one or more PDF, DOCX, TXT, Markdown, CSV, TSV, JSON, YAML, XML, HTML, RTF, LOG, TeX, or other plain-text files. The combined upload size must be at most 100 MB. Legacy `.doc` binary files are not supported; use DOCX or convert the document to PDF/TXT first.

## Run Telegram Bot
Set `TELEGRAM_BOT_TOKEN` and `GROQ_API_KEY` in `.env`. The Telegram bot defaults to Groq; change `TELEGRAM_LLM_PROVIDER` to `openai` or `ollama` if preferred. This setting does not change the provider used by the Streamlit app.

```bash
python telegram_bot.py
```
