import os
import json
import time
import hashlib
import threading

from pathlib import Path
from dotenv import load_dotenv
import httpx

URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_CODES = (408, 429, 500, 502, 503, 504)
MERGE_FIELDS = {"glossary": dict, "merge_groups": list}


def cache_key(model, reasoning, prompt):
    # default reasoning keeps the original key so earlier responses stay cached
    tag = model + (f":{json.dumps(reasoning)}" if reasoning else "")
    return hashlib.sha256((tag + ":" + prompt).encode("utf-8")).hexdigest()


class OpenRouterClient:
    def __init__(self, model="~deepseek/deepseek-v4-flash-latest", reasoning=None, max_retries=4):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is missing")

        self.http = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"}, timeout=180
        )
        self.model = model
        self.reasoning = reasoning
        self.max_retries = max_retries
        self.usage = {"calls": 0, "cached": 0, "cost": 0.0}
        self.lock = threading.Lock()

        self.cache_dir = Path(__file__).parent / "cache"
        self.cache_dir.mkdir(exist_ok=True)

    def cache_file(self, prompt):
        return self.cache_dir / f"{cache_key(self.model, self.reasoning, prompt)}.json"

    def request(self, prompt):
        response = self.http.post(URL, json={
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "usage": {"include": True},
            **({"reasoning": self.reasoning} if self.reasoning else {}),
        })

        response.raise_for_status()
        body = response.json()
        if "error" in body:
            raise ValueError(f"OpenRouter error: {body['error']}")

        with self.lock:
            self.usage["calls"] += 1
            self.usage["cost"] += body.get("usage", {}).get("cost") or 0.0

        content = body["choices"][0]["message"]["content"]
        if not content:
            raise ValueError("Empty LLM response")

        return json.loads(content.strip().removeprefix("```json").removesuffix("```"))

    def generate(self, prompt, required=MERGE_FIELDS):
        cache_file = self.cache_file(prompt)
        if cache_file.exists():
            with self.lock:
                self.usage["cached"] += 1

            return json.loads(cache_file.read_text(encoding="utf-8"))

        for attempt in range(self.max_retries + 1):
            try:
                result = self.request(prompt)
                if not isinstance(result, dict) or not all(
                    isinstance(result.get(field), kind) for field, kind in required.items()
                ):
                    raise ValueError("Invalid LLM response structure")

                cache_file.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2),
                    encoding="utf-8"
                )

                return result
            except (httpx.HTTPStatusError, httpx.TransportError, ValueError, KeyError) as error:
                status = getattr(getattr(error, "response", None), "status_code", None)
                if status is not None and status not in RETRY_CODES:
                    raise

                if attempt == self.max_retries:
                    raise

                wait = 2 ** (attempt + 1)
                print(f"Retrying in {wait}s after {type(error).__name__}: {error}")
                time.sleep(wait)
