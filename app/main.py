
from pathlib import Path
from uuid import uuid4
import shutil

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from openai import OpenAI

from .config import settings
from . import database
from .rag import (
    index_file,
    retrieve,
    generate_chat_summary
)

app = FastAPI(title="Simple RAG Chatbot")

ai = OpenAI(api_key=settings.openai_api_key)


@app.on_event("startup")
def startup():
    database.init_db()
    Path(settings.upload_dir).mkdir(
        parents=True,
        exist_ok=True
    )


class ChatRequest(BaseModel):
    session_id: str
    message: str


class SummaryRequest(BaseModel):
    session_id: str


@app.get("/")
def home():
    return {
        "message": "RAG Chatbot API",
        "docs": "/docs"
    }


@app.post("/sessions")
def create_session():
    sid = str(uuid4())

    database.create_session(sid)

    return {
        "session_id": sid
    }


@app.post("/upload")
async def upload(
    session_id: str = Form(...),
    file: UploadFile = File(...)
):
    if not database.session_exists(session_id):
        raise HTTPException(
            404,
            "Session not found"
        )

    name = Path(file.filename or "").name

    if Path(name).suffix.lower() not in [
        ".pdf",
        ".docx",
        ".txt"
    ]:
        raise HTTPException(
            400,
            "Only PDF, DOCX and TXT supported"
        )

    path = (
        Path(settings.upload_dir)
        / f"{uuid4().hex}_{name}"
    )

    with path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = index_file(
            str(path),
            name,
            session_id
        )

    except Exception as e:
        path.unlink(missing_ok=True)

        raise HTTPException(
            400,
            str(e)
        )

    return {
        "filename": name,
        "chunks": result["chunks"],
        "message": "Document uploaded and indexed successfully"
    }


@app.post("/chat")
def chat(req: ChatRequest):

    if not database.session_exists(req.session_id):
        raise HTTPException(
            404,
            "Session not found"
        )

    hits = retrieve(
        req.message,
        req.session_id
    )

    if not hits:
        raise HTTPException(
            404,
            "No documents found for this session."
        )

    context = "\n\n".join(
        h["text"]
        for h in hits
    )

    history = database.get_messages(
        req.session_id
    )[-20:]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful RAG assistant. "
                "Answer the user's question using the provided "
                "document context. "
                "If the answer is unavailable in the context, "
                "clearly say that the documents do not contain "
                "the required information.\n\n"
                f"Document context:\n{context}"
            )
        }
    ]

    messages += [
        {
            "role": m["role"],
            "content": m["content"]
        }
        for m in history
    ]

    messages.append({
        "role": "user",
        "content": req.message
    })

    response = ai.chat.completions.create(
        model=settings.openai_chat_model,
        messages=messages
    )

    answer = (
        response.choices[0].message.content or ""
    )

    database.add_message(
        req.session_id,
        "user",
        req.message
    )

    database.add_message(
        req.session_id,
        "assistant",
        answer
    )

    return {
        "session_id": req.session_id,
        "answer": answer,
        "citations": [
            h["source"]
            for h in hits
        ]
    }


@app.post("/summary")
def chat_summary(req: SummaryRequest):

    if not database.session_exists(req.session_id):
        raise HTTPException(
            404,
            "Session not found"
        )

    try:
        summary = generate_chat_summary(
            req.session_id
        )

        return {
            "session_id": req.session_id,
            "summary": summary
        }

    except Exception as e:
        raise HTTPException(
            500,
            str(e)
        )


@app.get("/sessions")
def list_sessions():
    return database.list_sessions()


@app.get("/sessions/{sid}/history")
def history(sid: str):

    if not database.session_exists(sid):
        raise HTTPException(
            404,
            "Session not found"
        )

    return database.get_messages(sid)


@app.delete("/sessions/{sid}")
def delete_session(sid: str):

    if not database.session_exists(sid):
        raise HTTPException(
            404,
            "Session not found"
        )

    database.delete_session(sid)

    return {
        "deleted": True
    }
