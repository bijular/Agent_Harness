"""
Observability layer for the Agent Harness, backed by Weights & Biases Weave.

Any function decorated with `weave.op()` anywhere in the harness (memory,
guardrails, tools) is automatically captured into the trace tree once
`init_observability()` has been called. LangChain chat models, chains and
agent executors are auto-instrumented by Weave's built-in LangChain
integration as soon as `weave` has been initialized and `langchain` is
imported afterwards - no callback handler wiring required.
"""

from __future__ import annotations

import os

import wandb
import weave


def init_observability(project_name: str = "agent-harness-demo") -> "weave.trace.weave_client.WeaveClient | None":
    """Start a W&B Weave trace session for `project_name`, if credentials are available.

    The installed Weave client requires a real W&B login (its own anonymous-mode
    path is disabled internally) - so rather than risk an interactive password
    prompt blocking a notebook cell, this only attempts `weave.init` when
    WANDB_API_KEY is already set in the environment. Every `weave.op()`-decorated
    call in the harness works either way: with no key, ops just run locally and
    nothing is logged remotely; set WANDB_API_KEY (free at wandb.ai) and re-run
    with no other code changes to get the live trace dashboard.
    """
    if not os.environ.get("WANDB_API_KEY"):
        print(
            "[observability] No WANDB_API_KEY set - running without remote tracing. "
            "Get a free key at https://wandb.ai/authorize and `export WANDB_API_KEY=...` "
            "to see live traces in the W&B Weave UI; no other code changes needed."
        )
        return None

    try:
        wandb.login()
        client = weave.init(project_name)
        print(f"[observability] Weave tracing active -> project '{project_name}'. "
              f"Every traced call below will show up in the W&B Weave UI.")
        return client
    except Exception as exc:  # pragma: no cover - demo resilience only
        print(f"[observability] Could not initialize W&B/Weave ({exc}). "
              f"Continuing without remote tracing - traced calls will just run locally.")
        return None
