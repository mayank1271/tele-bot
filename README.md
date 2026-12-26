# PDF-to-Chatbot Kit (Documents -> ChromaDB RAG -> Streamlit + Telegram agents)

Built for Whop delivery & self-hosted AI workflows.

## Architecture
1. **Document Ingestion (`core/pdf_processor.py`)**: Parses supported PDFs, Word documents, and text-based files. Multiple uploads can total up to 100 MB and are split into overlapping chunks.
2. **Vector Store (`core/vector_store.py`)**: Builds and queries a persistent **ChromaDB** collection using local `sentence-transformers` embeddings.
3. **RAG answers (`app.py`)**: Retrieves relevant ChromaDB passages for each question and generates a grounded answer using `RAG_LLM_PROVIDER` (Groq by default).
4. **Interfaces**:
   - **Streamlit UI (`app.py`)**: Upload and index documents, then chat with the indexed knowledge base.
   - **Telegram Bot (`telegram_bot.py`)**: Answers questions from ChromaDB and provides separate appointment and email workflows.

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

Ask document questions as usual. Use `/appointment` to book an event or `/email` to prepare an email. The bot also recognizes direct requests such as “schedule a meeting” and “write an email,” while normal questions about those topics remain document questions. It asks for missing details, checks calendar availability, and shows a complete preview. It does not book or send until you press the confirmation button. Use `/cancel` to discard a workflow and `/myid` in a private chat to view your Telegram user ID.

### Enable appointment and email actions

1. In Google Cloud, enable the Google Calendar API and Gmail API.
2. Create an OAuth client with the **Desktop app** type. Save its JSON file at `credentials/google_oauth_client.json`, or set `GOOGLE_OAUTH_CLIENT_FILE` to another local path.
3. Add your numeric Telegram user ID to `TELEGRAM_ALLOWED_USER_IDS` in `.env`. Add multiple IDs as a comma-separated list. Actions are disabled when this setting is empty.
4. Set `GOOGLE_CALENDAR_TIMEZONE` to an IANA timezone such as `Asia/Kolkata`. `GOOGLE_CALENDAR_ID` defaults to `primary`.
5. Start the bot. The first Calendar or Gmail action opens Google's OAuth sign-in flow. The token is stored at `data/google_token.json` by default. Both `credentials/` and `data/` are excluded from git.

The bot requests Google Calendar event and free/busy access, plus Gmail send access. It sends the email instructions and subject to `TELEGRAM_LLM_PROVIDER` to draft the body; use `ollama` to keep drafting local. It shows the event details and email recipient, subject, and generated body before any write. Confirming a calendar event can send invitations to its attendees. If a request fails after confirmation, check Google Calendar or Gmail before trying again; the bot does not automatically retry a write.
