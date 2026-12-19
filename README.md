# Simple RAG Chatbot (FastAPI + ChromaDB + OpenAI)

A small backend project that answers questions about uploaded PDF, DOCX and TXT files.

## Stack
- FastAPI REST API
- ChromaDB vector database
- OpenAI `text-embedding-3-small` embeddings
- OpenAI `gpt-4o-mini` chat model
- SQLite session and conversation storage

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```
Add your OpenAI API key to `.env`, then start:
```powershell
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs for interactive API documentation.

## Setup (macOS/Linux)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add OPENAI_API_KEY to .env
uvicorn app.main:app --reload
```

## API workflow
1. `POST /sessions` creates a session and returns its UUID.
2. `POST /upload` uploads a document as multipart form data: `session_id` and `file`.
3. `POST /chat` JSON body: `{"session_id":"...","message":"What is this document about?"}`.
4. `GET /sessions` lists sessions.
5. `GET /sessions/{session_id}` gets session details.
6. `GET /sessions/{session_id}/history` gets chat history and the older-history summary.
7. `DELETE /sessions/{session_id}` deletes the session and its messages.

Uploaded document chunks are scoped to a session. PDF citations include page numbers; DOCX/TXT citations use page N/A and chunk numbers.

## Notes
- Keep `.env` private; never commit your API key.
- ChromaDB and SQLite data are stored under `./data`.
- Conversation memory keeps the latest 20 messages (10 exchanges) and summarizes older messages.
- This is a starter implementation. For production, add authentication, upload size limits, stronger error handling, and cleanup of a session's ChromaDB records when deleting a session.
