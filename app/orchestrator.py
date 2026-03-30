"""Orchestrator — runs a multi-agent pipeline to answer research queries.

Flow:
    user query
      → orchestrator (LLM plans the steps)
        → searcher (finds papers)
        → reader   (reads specific papers if needed)
        → analyzer (synthesizes a report)
      → final markdown answer
"""

from __future__ import annotations
import json
import logging
from typing import AsyncGenerator

from app.llm import chat_completion
from app.agents import AGENTS
from app.tools import get_tool_schemas, execute_tool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Core execution: run one agent with tool-use loop
# ---------------------------------------------------------------------------

async def _run_agent(
    agent_name: str,
    messages: list[dict],
    *,
    model: str | None = None,
) -> tuple[str, list[dict]]:
    """Run a single agent with tool-calling loop.

    Returns (final_text, full_message_history).
    """
    agent = AGENTS[agent_name]

    # Inject system prompt
    full_messages = [{"role": "system", "content": agent.system_prompt}] + messages

    # Get tool schemas filtered to this agent's allowed tools
    all_schemas = get_tool_schemas()
    tool_schemas = [
        s for s in all_schemas
        if s["function"]["name"] in agent.allowed_tools
    ]

    final_text = ""
    for round_num in range(agent.max_tool_rounds + 1):
        resp = await chat_completion(
            full_messages,
            model=model,
            tools=tool_schemas if tool_schemas else None,
            temperature=0.3,
        )

        choice = resp.choices[0]
        msg = choice.message
        full_messages.append(msg.model_dump())

        # If no tool calls, we're done
        if not msg.tool_calls:
            final_text = msg.content or ""
            break

        # Execute each tool call
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                fn_args = {}

            logger.info(f"[{agent_name}] tool call: {fn_name}({fn_args})")
            result = await execute_tool(fn_name, fn_args)

            full_messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    return final_text, full_messages


# ---------------------------------------------------------------------------
# Pipeline: orchestrator → searcher → reader → analyzer
# ---------------------------------------------------------------------------

async def run_research_pipeline(
    query: str,
    *,
    model: str | None = None,
    search_max: int = 5,
) -> str:
    """Run the full research pipeline and return a markdown report.

    Args:
        query: User's research question.
        model: Optional model override.
        search_max: Max papers to find.

    Returns:
        Markdown-formatted research report.
    """
    logger.info(f"Starting pipeline for: {query}")

    # ── Step 1: Search ──────────────────────────────────────────────────
    search_result, _ = await _run_agent(
        "searcher",
        [{"role": "user", "content": f"Find up to {search_max} papers on: {query}"}],
        model=model,
    )
    logger.info(f"Search result length: {len(search_result)} chars")

    # ── Step 2: Read top papers (if we got results) ─────────────────────
    try:
        papers = json.loads(search_result)
        if isinstance(papers, list):
            papers = papers[:3]  # top 3
        else:
            papers = []
    except (json.JSONDecodeError, TypeError):
        papers = []

    reader_summaries = []
    for paper in papers:
        # Extract paper ID from pdf_url or entry_id
        paper_id = paper.get("entry_id", "")
        if "arxiv.org" in paper_id:
            paper_id = paper_id.split("/")[-1]

        if paper_id:
            summary, _ = await _run_agent(
                "reader",
                [{"role": "user", "content": f"Read and summarize this paper: {paper_id}"}],
                model=model,
            )
            reader_summaries.append(summary)

    # ── Step 3: Analyze ─────────────────────────────────────────────────
    analysis_input = f"Original query: {query}\n\n"
    analysis_input += f"Search results:\n{search_result}\n\n"
    if reader_summaries:
        analysis_input += "Detailed summaries:\n"
        for i, s in enumerate(reader_summaries, 1):
            analysis_input += f"\n--- Paper {i} ---\n{s}\n"

    report, _ = await _run_agent(
        "analyzer",
        [{"role": "user", "content": analysis_input}],
        model=model,
    )

    return report


# ---------------------------------------------------------------------------
# Streaming variant
# ---------------------------------------------------------------------------

async def run_research_pipeline_stream(
    query: str,
    *,
    model: str | None = None,
    search_max: int = 5,
) -> AsyncGenerator[str, None]:
    """Stream the pipeline execution as incremental status updates.

    Yields status messages, then the final report.
    """
    yield f"🔍 **Searching for**: {query}\n"

    search_result, _ = await _run_agent(
        "searcher",
        [{"role": "user", "content": f"Find up to {search_max} papers on: {query}"}],
        model=model,
    )

    try:
        papers = json.loads(search_result)
        if isinstance(papers, list):
            papers = papers[:3]
        else:
            papers = []
    except (json.JSONDecodeError, TypeError):
        papers = []

    yield f"📄 **Found {len(papers)} papers** — reading abstracts...\n"

    reader_summaries = []
    for i, paper in enumerate(papers, 1):
        paper_id = paper.get("entry_id", "")
        if "arxiv.org" in paper_id:
            paper_id = paper_id.split("/")[-1]

        if paper_id:
            yield f"  📖 Reading paper {i}/{len(papers)}: {paper.get('title', paper_id)}\n"
            summary, _ = await _run_agent(
                "reader",
                [{"role": "user", "content": f"Read and summarize this paper: {paper_id}"}],
                model=model,
            )
            reader_summaries.append(summary)

    yield "🧠 **Analyzing findings...**\n"

    analysis_input = f"Original query: {query}\n\n"
    analysis_input += f"Search results:\n{search_result}\n\n"
    if reader_summaries:
        analysis_input += "Detailed summaries:\n"
        for i, s in enumerate(reader_summaries, 1):
            analysis_input += f"\n--- Paper {i} ---\n{s}\n"

    report, _ = await _run_agent(
        "analyzer",
        [{"role": "user", "content": analysis_input}],
        model=model,
    )

    yield f"\n---\n\n{report}"
