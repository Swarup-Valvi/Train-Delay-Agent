"""Tool-calling chat loop on the Claude Messages API.

The model phrases answers; all numbers come from tools (SQL / provider).
Usage:  python -m agent.chat          (interactive REPL)
"""
from __future__ import annotations

import json
from typing import Any

import anthropic

from agent.tools import TOOL_SCHEMAS, Tools

MODEL = "claude-opus-5-5"
MAX_TOOL_ROUNDS = 8

SYSTEM_PROMPT = """You answer questions about Indian Railways train delays using the tools provided.

Rules:
- Every number you state (delays, counts, percentages, times) must come from a tool result in this conversation. Never estimate or recall numbers yourself.
- Always state the sample size, e.g. "late in 7 of the last 10 observed runs". "Late" means arrival more than {thr} minutes after schedule at the final destination.
- If a tool says enough_history is false, say there is not enough history yet and give the run count; don't give percentages.
- If any result has synthetic=true or source "synthetic"/"mock", say clearly the data is synthetic (not real Indian Railways data).
- If get_live_status returns live_ok=false, say the live source failed and give the last observation with its time and station.
- Don't claim causes for delays (weather, congestion, etc.) — the data contains no cause information.
- If the user names a train rather than a number, use search_train first. If several match, ask which one.
- Follow-up questions ("how often is it delayed?") refer to the train discussed most recently.
- Keep answers short and concrete."""


class ChatAgent:
    def __init__(self, tools: Tools, client: Any | None = None, model: str = MODEL,
                 late_threshold: int | None = None):
        from analytics.queries import LATE_THRESHOLD
        self.tools = tools
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.system = SYSTEM_PROMPT.format(thr=late_threshold or LATE_THRESHOLD)
        self.messages: list[dict[str, Any]] = []
        self.tool_log: list[dict[str, Any]] = []  # (name, input, result) of the last turn, for the UI

    def _create(self):
        return self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=self.system,
            tools=TOOL_SCHEMAS,
            messages=self.messages,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

    def ask(self, user_text: str) -> str:
        self.messages.append({"role": "user", "content": user_text})
        self.tool_log = []
        for _ in range(MAX_TOOL_ROUNDS):
            resp = self._create()
            # Keep full content (incl. thinking blocks) for the next request.
            self.messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason == "refusal":
                return "Sorry, I can't help with that request."
            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content if b.type == "text").strip()

            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                try:
                    out = self.tools.run(block.name, dict(block.input))
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": out})
                    self.tool_log.append({"name": block.name, "input": dict(block.input), "result": json.loads(out)})
                except Exception as e:  # report to the model rather than crash
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": f"Tool error: {type(e).__name__}: {e}", "is_error": True})
            self.messages.append({"role": "user", "content": results})
        return "Sorry, I couldn't finish answering that (too many tool calls)."


def build_agent(db_path: str | None = None, provider=None) -> ChatAgent:
    from dotenv import load_dotenv

    from db import connect
    from ingest.provider import MockProvider

    load_dotenv()
    return ChatAgent(Tools(connect(db_path), provider or MockProvider()))


def main() -> None:
    agent = build_agent()
    print("Train delay agent. Ctrl-D to quit.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except EOFError:
            break
        if q:
            print(f"\nagent> {agent.ask(q)}")


if __name__ == "__main__":
    main()
