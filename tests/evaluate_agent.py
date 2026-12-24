"""Score complex one-person questions on a running server, with the agent on or off.

Start the API (AGENT_ENABLED=0 for the fixed path), then run:
  python tests/evaluate_agent.py --label agent-on
Each run writes a new file in docs/evaluation. --self-check tests the scoring offline.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tests"), str(ROOT)]

import evaluate_end_to_end as server
from api_contracts import SupportedLocale, agent_status, localized_status
from grounding import claims_eligibility, unsupported_figures
from privacy import redact_sensitive_text


def events(client: httpx.Client, session: dict[str, str], message: str, locale: str) -> list[tuple[str, dict]]:
    response = client.post(
        f"{server.API}/chat",
        headers={"Authorization": f"Bearer {session['access_token']}"},
        json={
            "message": message, "conversation_id": session["conversation_id"],
            "request_id": uuid.uuid4().hex, "locale": locale,
        },
    )
    if response.status_code != 200:
        return [("error", {"code": f"http_{response.status_code}"})]
    blocks = (block.split("\n") for block in response.text.split("\n\n"))
    return [(lines[0][7:], json.loads(lines[1][6:])) for lines in blocks if len(lines) >= 2]


def score(case: dict, received: list[tuple[str, dict]], seconds: float) -> dict[str, object]:
    locale = SupportedLocale(case["locale"])
    statuses = [data["message"] for event, data in received if event == "status"]
    text = "".join(data["text"] for event, data in received if event == "token")
    sources = [item for event, data in received if event == "sources" for item in data["items"]]
    comparison = next((data.get("comparison") for event, data in received if event == "result"), None)
    schemes = comparison["schemes"] if comparison else []
    shown = {item["scheme_name"] for item in (*sources, *schemes)}
    missing = [name for name in case["schemes"] if name not in shown and name not in text]
    support = [str(item.get("supporting_text", "")) for item in sources]
    support += [item["scheme_name"] for item in schemes]
    # The agent's searching line is followed by the run's own opening line only when it gave up.
    searched = agent_status(locale, "search")
    start = statuses.index(searched) if searched in statuses else None
    figures = [float(value) for value in re.findall(r"\d+", text.replace(",", ""))]
    return {
        "id": case["id"],
        "locale": case["locale"],
        "right_schemes": not missing,
        "missing_schemes": missing,
        "comparison": bool(comparison),
        "wrong_figures": sorted(unsupported_figures(text, support)) if text else [],
        "expected_figures_stated": [value for value in case["figures"] if float(value) in figures],
        "expected_figures": case["figures"],
        "eligibility_claim": claims_eligibility(text),
        "agent_used": start is not None,
        "fallback": start is None or localized_status(locale) in statuses[start:],
        "error": next((data.get("code") for event, data in received if event == "error"), None),
        "seconds": round(seconds, 1),
        "fact": case["fact"],
        "answer": redact_sensitive_text(text).text,
    }


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    total = len(rows)
    seconds = sorted(float(row["seconds"]) for row in rows)
    return {
        "cases": total,
        **{
            key: sum(bool(row[key]) for row in rows)
            for key in ("right_schemes", "comparison", "wrong_figures", "eligibility_claim", "fallback", "error")
        },
        "median_seconds": seconds[total // 2] if total else 0,
        "max_seconds": seconds[-1] if total else 0,
    }


def self_check() -> None:
    cases = json.loads((ROOT / "tests" / "complex_questions.json").read_text(encoding="utf-8"))
    assert [sum(case["locale"] == locale for case in cases) for locale in ("en-IN", "hi-IN", "bn-IN")] == [12, 9, 9]
    case = cases[0]
    english = SupportedLocale(case["locale"])
    received = [
        ("status", {"message": agent_status(english, "search")}),
        ("status", {"message": localized_status(english)}),
        ("token", {"text": "You will get Rs. 9,999."}),
        ("sources", {"items": [{"scheme_name": case["schemes"][0], "supporting_text": "Rs. 6,000"}]}),
    ]
    row = score(case, received, 1.0)
    assert row["fallback"] and row["eligibility_claim"] and row["wrong_figures"] == [9999.0]
    assert row["missing_schemes"] == case["schemes"][1:] and not row["comparison"]
    assert not score(case, received[:1], 1.0)["fallback"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default=server.API, help="base URL of the running API")
    parser.add_argument("--label", default="run", help="name used in the results file")
    parser.add_argument("--pause", type=float, default=20.0, help="seconds between cases")
    parser.add_argument("--self-check", action="store_true", help="test the scoring without a server")
    arguments = parser.parse_args()
    if arguments.self_check:
        self_check()
        print("self-check passed")
        return 0
    if not re.fullmatch(r"[\w.-]+", arguments.label):
        parser.error("--label may only use letters, digits, dot, dash and underscore")
    server.API = arguments.api.rstrip("/")
    cases = json.loads((ROOT / "tests" / "complex_questions.json").read_text(encoding="utf-8"))
    rows = []
    with httpx.Client(timeout=120) as client:
        health = client.get(f"{server.API}/health").json()
        for case in cases:
            session = server.new_session(client)
            started = time.perf_counter()
            received = events(client, session, case["question"], case["locale"])
            rows.append(score(case, received, time.perf_counter() - started))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
            time.sleep(arguments.pause)
    summary = summarize(rows)
    print(json.dumps(summary, indent=2), flush=True)
    now = datetime.now(timezone.utc)
    path = server.RESULTS_DIR / f"agent-{arguments.label}-{now:%Y%m%dT%H%M%SZ}.json"
    server.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # "x" refuses to replace an earlier result.
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            {"recorded_at": now.isoformat(timespec="seconds"), "server": health, "summary": summary, "cases": rows},
            handle, ensure_ascii=False, indent=2,
        )
    print(f"recorded {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
