import json
import os

import requests

url = "http://127.0.0.1:8888/v1/chat/completions"

headers = {}
api_key = os.getenv("UNSLOTH_API_KEY")

if api_key:
    headers["Authorization"] = f"Bearer {api_key}"

payload = {
    "model": "unsloth/Inkling-2-Mini-GGUF",
    "messages": [
        {
            "role": "user",
            "content": (
                'Return only this JSON object: '
                '{"criterion_scores":[{"criterion":"test","score":3,'
                '"explanation":"A short explanation."}]}'
            ),
        }
    ],
    "temperature": 0.0,
    "max_tokens": 700,
    "stream": True,
    "stream_options": {"include_usage": True},
    "response_format": {"type": "json_object"},
    "enable_thinking": True,
}

with requests.post(
    url,
    json=payload,
    headers=headers,
    stream=True,
    timeout=(5, 600),
) as response:
    print("HTTP status:", response.status_code)
    response.raise_for_status()

    for line in response.iter_lines():
        if not line:
            continue

        decoded = line.decode("utf-8") if isinstance(line, bytes) else line

        if decoded.startswith("data:"):
            data = decoded[len("data:"):].strip()

            if data == "[DONE]":
                print("[DONE]")
                break

            chunk = json.loads(data)
            print(json.dumps(chunk, indent=2))
