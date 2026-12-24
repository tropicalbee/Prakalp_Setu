"""Stand-in for the Groq chat completions API, so browser tests never call the real one.

Run:  python tests/fake_groq.py normal|limited|down [--port 8787]
Then start the API with GROQ_API_BASE=http://127.0.0.1:8787 (the client adds /openai/v1).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PATH = "/openai/v1/chat/completions"
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
SENTENCES = {
    "English": "Please read the details of {scheme} below. Confirm them with the official office.",
    "Hindi": "नीचे {scheme} का विवरण पढ़ें। आधिकारिक कार्यालय से इसकी पुष्टि करें।",
    "Bengali": "নিচে {scheme} এর বিবরণ পড়ুন। সরকারি দপ্তর থেকে যাচাই করে নিন।",
    "Tamil": "கீழே {scheme} பற்றிய தகவலைப் படியுங்கள். அதிகாரப்பூர்வ அலுவலகத்தில் உறுதி செய்யுங்கள்.",
    "Telugu": "కింద {scheme} వివరాలు చదవండి. అధికారిక కార్యాలయంలో నిర్ధారించుకోండి.",
    "Marathi": "खाली {scheme} ची माहिती वाचा. अधिकृत कार्यालयात खात्री करा.",
    "Gujarati": "નીચે {scheme} ની વિગતો વાંચો. સત્તાવાર કચેરીમાં ખાતરી કરો.",
    "Malayalam": "താഴെ {scheme} വിവരങ്ങൾ വായിക്കുക. ഔദ്യോഗിക ഓഫീസിൽ ഉറപ്പാക്കുക.",
    "Punjabi": "ਹੇਠਾਂ {scheme} ਦੇ ਵੇਰਵੇ ਪੜ੍ਹੋ। ਸਰਕਾਰੀ ਦਫ਼ਤਰ ਤੋਂ ਪੁਸ਼ਟੀ ਕਰੋ।",
    "Odia": "ତଳେ {scheme} ର ବିବରଣୀ ପଢ଼ନ୍ତୁ। ସରକାରୀ କାର୍ଯ୍ୟାଳୟରେ ନିଶ୍ଚିତ କରନ୍ତୁ।",
    "Assamese": "তলত {scheme} ৰ বিৱৰণ পঢ়ক। চৰকাৰী কাৰ্যালয়ত নিশ্চিত কৰক।",
}


def _routed(intent: str, query: str = "", topic: str | None = None, value: object = None) -> dict[str, object]:
    return {"intent": intent, "english_query": query, "support_topic": topic, "pending_fact_value": value}


SCRIPTED = {
    "compare the two scholarships": {**_routed("scheme_explanation", "scholarships"), "complex": True},
    "which schemes am i eligible for?": _routed("scheme_discovery", "government schemes"),
    "which scholarships am i eligible for?": _routed("scheme_discovery", "scholarships", "education"),
    "west bengal": _routed("scheme_discovery", "government schemes", value="West Bengal"),
    "education": _routed("scheme_discovery", "education schemes", "education"),
    "21": _routed("scheme_discovery", "education schemes", "education", 21),
    "write a poem about the rain": _routed("out_of_scope"),
    "what is the capital of france": _routed("out_of_scope"),
}


def router_reply(user_content: str) -> str:
    message = str(json.loads(user_content).get("message", ""))
    scripted = SCRIPTED.get(message.strip().casefold())
    return json.dumps(scripted or _routed("scheme_explanation", message), ensure_ascii=False)


def writer_reply(messages: list[dict[str, str]]) -> str:
    text = "\n".join(str(item.get("content", "")) for item in messages)
    language = re.search(r"only in ([A-Za-z]+)\.", text)
    name = re.search(r'"scheme_name":\s*("(?:[^"\\]|\\.)*")', text.partition("Retrieved evidence")[2])
    sentence = SENTENCES.get(language.group(1) if language else "", SENTENCES["English"])
    return sentence.format(scheme=json.loads(name.group(1)) if name else "this scheme")


def agent_message(messages: list[dict[str, object]]) -> dict[str, object]:
    """One agent turn: search, read two schemes, check both, then answer."""

    results = [json.loads(item["content"]) for item in messages if item.get("role") == "tool"]
    if not results:
        calls = [("search_schemes", {"query": "scholarship"})]
    else:
        schemes = results[0]["schemes"][:2]
        step = "read_scheme" if len(results) == 1 else "check_eligibility"
        calls = [(step, {"scheme_id": item["scheme_id"]}) for item in schemes]
        if len(results) >= 1 + 2 * len(schemes):
            language = re.search(r"only in ([A-Za-z]+)\.", str(messages[0]["content"]))
            sentence = SENTENCES.get(language.group(1) if language else "", SENTENCES["English"])
            return {"role": "assistant", "content": sentence.format(scheme=schemes[0]["name"])}
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{len(results)}_{index}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(arguments)}}
        for index, (name, arguments) in enumerate(calls)
    ]}


def completion(body: dict[str, object]) -> dict[str, object]:
    messages = list(body["messages"])
    routing = (body.get("response_format") or {}).get("type") == "json_object"
    if body.get("tools"):
        message = agent_message(messages)
    else:
        content = router_reply(messages[-1]["content"]) if routing else writer_reply(messages)
        message = {"role": "assistant", "content": content}
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "fake"),
        "choices": [{
            "index": 0, "message": message,
            "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def make_handler(mode: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def send_json(self, status: int, payload: object, headers: dict[str, str] | None = None) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            for key, value in {"Content-Type": "application/json", "Content-Length": str(len(data)), **(headers or {})}.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def is_local(self) -> bool:
            # The Host check stops a browser page that resolves its own name to 127.0.0.1.
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            return self.client_address[0] == "127.0.0.1" and host in LOCAL_HOSTS

        def do_GET(self) -> None:
            self.send_json(200 if self.is_local() else 403, {"mode": mode})

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not self.is_local():
                self.send_json(403, {"error": {"message": "Only localhost is served."}})
            elif self.path != PATH:
                self.send_json(404, {"error": {"message": "Unknown path."}})
            elif mode == "limited":
                self.send_json(429, {"error": {
                    "message": "Rate limit reached on tokens per day (TPD): Limit 200000, Used 200000.",
                    "type": "tokens",
                    "code": "rate_limit_exceeded",
                }}, {"retry-after": "600"})
            elif mode == "down":
                self.send_json(500, {"error": {"message": "Internal server error."}})
            else:
                try:
                    self.send_json(200, completion(json.loads(raw)))
                except (ValueError, KeyError, TypeError, IndexError):
                    self.send_json(400, {"error": {"message": "Malformed request."}})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("normal", "limited", "down"))
    parser.add_argument("--port", type=int, default=8787)
    arguments = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", arguments.port), make_handler(arguments.mode))
    print(f"fake groq ({arguments.mode}) on http://127.0.0.1:{arguments.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
