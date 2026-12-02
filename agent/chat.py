"""Tool-calling chat loop on Google Gemini.

The model phrases answers; all numbers come from tools (SQL / provider).
Usage:  python -m agent.chat          (interactive REPL)
Needs GEMINI_API_KEY (and optionally GEMINI_MODEL) in .env.
"""
from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import types

from agent.tools import TOOL_SCHEMAS, Tools

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_TOOL_ROUNDS = 8

SYSTEM_PROMPT = """You answer questions about Indian Railways train delays using the tools provided.

Rules:
- Every number you state (delays, counts, percentages, times) must come from a tool result in this conversation. Never estimate or recall numbers yourself.
- Always state the sample size, e.g. "late in 7 of the last 10 observed runs". "Late" means arrival more than {thr} minutes after schedule at the final destination.
- If a tool says enough_history is false, say there is not enough history yet and give the run count; don't give percentages.
- If any result has synthetic=true or source "synthetic"/"mock", say clearly the data is synthetic (not real Indian Railways data).
- If get_live_status returns live_ok=false, say the live source failed and give the last observation with its time and station.
- Don't claim causes for delays (weather, congestion, etc.); the data contains no cause information.
- If the user names a train rather than a number, use search_train first. If several match, ask which one.
- Follow-up questions ("how often is it delayed?") refer to the train discussed most recently.
- Prefer get_insights for anything beyond a single number. Present ranges as ranges ("usually 10-35 min late, 1 in 10 runs over 45 min"), give confidence ranges for percentages when they are wide, and only call a weekday or trend pattern real when significant=true.
- When a train is running, lead with the projection: "It's X min late at <stop>; on N past runs that were about this late there, it reached <destination> a median of Y min late (usually A-B)."
- Keep answers short and concrete."""


def _declarations() -> list[types.FunctionDeclaration]:
    return [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                      parameters_json_schema=t["input_schema"]) for t in TOOL_SCHEMAS]


class ChatAgent:
    def __init__(self, tools: Tools, client: Any | None = None, model: str | None = None,
                 late_threshold: int | None = None):
        from analytics.queries import LATE_THRESHOLD
        self.tools = tools
        self.client = client or genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT.format(thr=late_threshold or LATE_THRESHOLD),
            tools=[types.Tool(function_declarations=_declarations())],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        self.contents: list[types.Content] = []
        self.tool_log: list[dict[str, Any]] = []  # tool calls of the last turn, for the UI

    def ask(self, user_text: str) -> str:
        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))
        self.tool_log = []
        for _ in range(MAX_TOOL_ROUNDS):
            resp = self.client.models.generate_content(model=self.model, contents=self.contents, config=self.config)
            if not resp.candidates or resp.candidates[0].content is None:
                return "Sorry, I couldn't answer that request."
            # Keep the model's full content (incl. thought signatures) for the next request.
            self.contents.append(resp.candidates[0].content)

            calls = resp.function_calls or []
            if not calls:
                return (resp.text or "").strip()

            parts = []
            for call in calls:
                args = dict(call.args or {})
                try:
                    out = json.loads(self.tools.run(call.name, args))
                    self.tool_log.append({"name": call.name, "input": args, "result": out})
                    payload = {"result": out}
                except Exception as e:  # report to the model rather than crash
                    payload = {"error": f"Tool error: {type(e).__name__}: {e}"}
                parts.append(types.Part(function_response=types.FunctionResponse(
                    id=call.id, name=call.name, response=payload)))
            # All results of one turn go back in a single message.
            self.contents.append(types.Content(role="user", parts=parts))
        return "Sorry, I couldn't finish answering that (too many tool calls)."


def build_agent(db_path: str | None = None, provider=None) -> ChatAgent:
    from dotenv import load_dotenv

    from db import connect
    import config

    load_dotenv()
    return ChatAgent(Tools(connect(db_path), provider or config.provider()))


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
