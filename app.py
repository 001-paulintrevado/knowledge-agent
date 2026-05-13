"""FastAPI server for the Lumina Analytics knowledge agent chat UI."""
from __future__ import annotations

from contextlib import asynccontextmanager

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import build_agent
from knowledge_base import build_vector_store

load_dotenv(Path(__file__).parent / ".env", override=True)

_vs = None
_agent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _vs, _agent
    print("Building vector store and agent...")
    _vs = build_vector_store()
    _agent = build_agent(_vs)
    print("Ready — http://localhost:8000")
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


class ChatRequest(BaseModel):
    question: str


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.post("/chat")
async def chat(req: ChatRequest):
    from agent import ask
    result = ask(req.question, agent=_agent, vector_store=_vs)
    return {"answer": result["answer"], "context": result["context"]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
