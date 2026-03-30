"""Minimal test — runs the orchestrator directly (no server needed).

Usage:
    export LLM_API_KEY="sk-..."
    python -m tests.test_minimal
"""

import os
import sys
import asyncio

# Ensure app is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.orchestrator import run_research_pipeline


async def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "recent advances in mixture of experts (MoE) for LLMs"
    print(f"Query: {query}\n")
    report = await run_research_pipeline(query, search_max=3)
    print(report)


if __name__ == "__main__":
    asyncio.run(main())
