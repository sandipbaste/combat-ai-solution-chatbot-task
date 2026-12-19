from pathlib import Path
import chromadb
from openai import OpenAI
from pypdf import PdfReader
from docx import Document

from .config import settings
from . import database

client = OpenAI(api_key=settings.openai_api_key)

Path(settings.chroma_dir).mkdir(parents=True, exist_ok=True)

chroma = chromadb.PersistentClient(path=settings.chroma_dir)

collection = chroma.get_or_create_collection(
    "uploaded_documents"
)


def extract_text(path: str, filename: str):
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(path)
        return [
            (page.extract_text() or "", i + 1)
            for i, page in enumerate(reader.pages)
        ]

    if ext == ".docx":
        doc = Document(path)
        return [
            ("\n".join(p.text for p in doc.paragraphs), None)
        ]

    if ext == ".txt":
        return [
            (
                Path(path).read_text(
                    encoding="utf-8",
                    errors="ignore"
                ),
                None
            )
        ]

    raise ValueError(
        "Only PDF, DOCX and TXT files are supported."
    )


def chunks(text: str, size=900, overlap=150):
    text = " ".join(text.split())

    if not text:
        return []

    result = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))
        result.append(text[start:end])

        if end == len(text):
            break

        start = end - overlap

    return result


def embed(texts):
    response = client.embeddings.create(
        model=settings.openai_embedding_model,
        input=texts
    )

    return [
        item.embedding
        for item in response.data
    ]


def index_file(path: str, filename: str, session_id: str):
    page_texts = extract_text(path, filename)

    docs = []
    metas = []
    ids = []
    full_text = []

    for page_text, page_number in page_texts:

        if page_text.strip():
            full_text.append(page_text)

        for chunk_index, chunk in enumerate(chunks(page_text)):

            docs.append(chunk)

            metas.append({
                "session_id": session_id,
                "filename": filename,
                "page": page_number or 0,
                "chunk": chunk_index
            })

            ids.append(
                f"{session_id}:{filename}:{page_number or 0}:{chunk_index}"
            )

    if not docs:
        raise ValueError(
            "No readable text found in the uploaded file."
        )

    vectors = []

    for i in range(0, len(docs), 100):
        vectors.extend(
            embed(docs[i:i + 100])
        )

    collection.add(
        ids=ids,
        documents=docs,
        metadatas=metas,
        embeddings=vectors
    )

    document_text = "\n".join(full_text)

    return {
        "chunks": len(docs),
        "filename": filename
    }


def retrieve(question, session_id, top_k=4):
    if not collection.count():
        return []

    result = collection.query(
        query_embeddings=embed([question]),
        n_results=min(top_k, collection.count()),
        where={
            "session_id": session_id
        }
    )

    docs = result["documents"][0]
    metas = result["metadatas"][0]

    found = []

    for i in range(len(docs)):
        found.append({
            "text": docs[i],
            "source": metas[i]
        })

    return found


def generate_chat_summary(session_id: str):
    history = database.get_messages(session_id)

    if not history:
        return "No chat history available."

    conversation = "\n\n".join(
        f"{message['role']}: {message['content']}"
        for message in history
    )

    response = client.chat.completions.create(
        model=settings.openai_chat_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a conversation summarization agent. "
                    "Summarize the conversation for the given session. "
                    "Include the user's questions, main topics, "
                    "important information, and assistant responses. "
                    "Organize the summary clearly. "
                    "Use only the provided conversation. "
                    "Do not invent information."
                )
            },
            {
                "role": "user",
                "content": conversation
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content or ""
