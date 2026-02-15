from __future__ import annotations

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.agents.db_agent import DbAgent
from app.agents.informative_agent import InformativeAgent
from app.agents.mcp_agent import McpAgent
from app.config import Settings
from app.db.sqlite_repo import SqliteTaskRepository
from app.kernel_factory import create_kernel
from app.mcp.plugin import McpPlugin
from app.orchestrator.orchestrator_agent import OrchestratorAgent
from app.orchestrator.sk_router import SkRouter
from app.rag.rag_service import RagService
from app.phase1.phase1_rag import ensure_indexed  

class QueryRequest(BaseModel):
    text: str
    session_id: str | None = None


load_dotenv()
settings = Settings.from_env()

kernel = create_kernel(settings.ollama_endpoint, settings.ollama_model)
router = SkRouter(kernel)

repo = SqliteTaskRepository(settings.database_path)
db_agent = DbAgent(repo)
info_agent = InformativeAgent(RagService())
mcp_agent = McpAgent(McpPlugin())

orchestrator = OrchestratorAgent(
    db_agent=db_agent,
    info_agent=info_agent,
    mcp_agent=mcp_agent,
    router=router,
)

app = FastAPI(title="Phase 2 - Semantic Kernel Multi-Agent (Ollama)")

templates = Jinja2Templates(directory="app/templates")


@app.on_event("startup")
def _startup():
    ensure_indexed()  #  build FAISS + embeddings once
    print("[STARTUP] FAISS index ready")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/ping")
def ping():
    return {"ok": True}


@app.post("/query")
async def query(req: QueryRequest):
    res = await orchestrator.handle(req.text, session_id=req.session_id)
    return {"answer": (res.text or "").strip()}


@app.post("/debug")
async def debug(req: QueryRequest):
    intent = await router.classify_intent(req.text)
    orch = await orchestrator.handle(req.text, session_id=req.session_id)
    return {"intent": intent, "orch_out": orch.text}


@app.post("/api/manager/query")
async def manager_query(req: QueryRequest):
    res = await orchestrator.handle(req.text, session_id=req.session_id)
    return {"answer": (res.text or "").strip()}
