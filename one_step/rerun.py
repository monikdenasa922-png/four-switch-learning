"""Optional model calls. Requires an existing local Ollama or llama-server."""
import argparse
import json
from http.client import HTTPConnection
from pathlib import Path

from .experiment import aggregate, grade, prepare, trials


def request(backend, prompt, schema):
    messages = [{"role": "user", "content": prompt}]
    if backend == "ollama":
        options = dict(temperature=0, seed=7, num_ctx=4096, num_predict=96)
        return "/api/chat", dict(model="qwen3.5:9b", messages=messages, format=schema,
                                 think=False, stream=False, options=options)
    output = dict(type="json_schema", json_schema=dict(name="answer", strict=True, schema=schema))
    return "/v1/chat/completions", dict(messages=messages, stream=False, temperature=0,
                                        max_tokens=96, seed=7, min_p=0, repeat_penalty=1,
                                        chat_template_kwargs=dict(enable_thinking=False),
                                        response_format=output)


def query(port, backend, prompt, schema):
    path, body = request(backend, prompt, schema)
    conn = HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local server returned HTTP {response.status}")
        result = json.load(response)
        message = result["message"] if backend == "ollama" else result["choices"][0]["message"]
        return message["content"]
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("backend", choices=["ollama", "llama"])
    ap.add_argument("condition", choices=["original", "pairs", "fixed"])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True, help="New JSONL file")
    args = ap.parse_args()
    rows = []
    with args.output.open("x", encoding="utf8") as f:
        for t in trials(args.condition):
            p, spec = prepare(t, args.condition)
            raw = query(args.port, args.backend, p, spec)
            row = dict(prompt=p, schema=spec, raw=raw, score=grade(t, args.condition, raw))
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print("Choice, joint, paired:", aggregate(args.condition, rows))


if __name__ == "__main__":
    main()
