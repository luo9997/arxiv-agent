"""FastAPI application — REST endpoints for the research agent."""

from __future__ import annotations
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import config
from app.orchestrator import run_research_pipeline, run_research_pipeline_stream

logger = logging.getLogger(__name__)


# ── Lifespan ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Research agent starting up")
    yield
    logger.info("Research agent shutting down")


# ── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="arXiv Research Agent",
    description="Multi-agent research assistant — searches arXiv, reads papers, and generates reports.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Models ──────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000, description="Research question")
    model: str | None = Field(None, description="Model override (e.g. 'gpt-4o')")
    max_papers: int = Field(5, ge=1, le=20, description="Max papers to fetch")


class QueryResponse(BaseModel):
    query: str
    report: str


class HealthResponse(BaseModel):
    status: str
    model: str


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", model=config.llm.model)


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    """Run a research query and return a full report."""
    try:
        report = await run_research_pipeline(
            req.query,
            model=req.model,
            search_max=req.max_papers,
        )
        return QueryResponse(query=req.query, report=report)
    except Exception as e:
        logger.exception("Pipeline failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream")
async def query_stream_endpoint(req: QueryRequest):
    """Stream pipeline execution as Server-Sent Events."""
    async def event_generator():
        async for chunk in run_research_pipeline_stream(
            req.query,
            model=req.model,
            search_max=req.max_papers,
        ):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
