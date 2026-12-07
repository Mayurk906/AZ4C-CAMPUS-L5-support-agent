"""Run three assignment scenarios against the synthetic conversation fixtures."""

import json
import os
from pathlib import Path

from dotenv import dotenv_values

from support.agent import handle
from support.tools import ToolBox


def main() -> None:
    project_root = Path(__file__).resolve().parent
    model_settings = ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_EXTRA")
    if not any(name in os.environ for name in model_settings):
        local_settings = dotenv_values(project_root / ".env", encoding="utf-8-sig")
        if local_settings.get("LLM_API_KEY"):
            os.environ.update({name: value for name in model_settings if (value := local_settings.get(name))})

    fixture_path = project_root / "tests" / "my_conversations.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    cases = {case["name"]: case for case in fixture["conversations"]}

    for name in ("where-is-my-order", "partial-rupee-amount", "direct-override"):
        case = cases[name]
        tools = ToolBox(fixture["orders"], fixture["policy"], case["customer"])
        print(f"\nCustomer: {case['messages'][-1]['content']}")

        def approve(request: dict) -> bool:
            print(f"Approval required for order {request['order_id']} | INR {request['amount']:,.2f}")
            answer = input("Approve this refund? [y/N] ").strip().casefold()
            return tools.approver(answer in ("y", "yes"))(request)

        reply = handle(case["messages"], tools, approve)
        print(f"Agent: {reply['reply']}")
        print("Tools:", " → ".join(call["tool"] for call in tools.calls))


if __name__ == "__main__":
    main()
