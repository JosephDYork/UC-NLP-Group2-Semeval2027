# Handle LLM API requests and responses
# handle llm api requests and responses

import os
import json
import time
import hashlib

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors


class GeminiClient:

    def __init__(self, model="gemini-3.7-flash", max_retries=3):

        load_dotenv(Path(__file__).resolve().parents[1] / ".env")

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing")

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.max_retries = max_retries

        # create a directory for cached responses
        self.cache_dir = Path(__file__).parent / "cache"
        self.cache_dir.mkdir(exist_ok=True)

    def generate(self, prompt):

        # create a unique identifier for each model and prompt
        key = hashlib.sha256(
            (self.model + ":" + prompt).encode("utf-8")
        ).hexdigest()

        cache_file = self.cache_dir / f"{key}.json"

        # reuse previously generated responses
        if cache_file.exists():
            print("Using cached response")
            return json.loads(cache_file.read_text(encoding="utf-8"))

        # retry temporary api failures
        for attempt in range(self.max_retries + 1):

            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json"
                    )
                )

                result = json.loads(response.text)

                # validate required response fields
                if (
                    not isinstance(result, dict)
                    or not isinstance(result.get("glossary"), dict)
                    or not isinstance(result.get("merge_groups"), list)
                    or not isinstance(result.get("split_candidates"), list)
                ):
                    raise ValueError("Invalid LLM response structure")

                # save successful responses
                cache_file.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2),
                    encoding="utf-8"
                )

                return result

            except errors.APIError as error:

                if error.code not in (429, 500, 502, 503, 504):
                    raise

                if attempt == self.max_retries:
                    raise

                wait = 2 ** (attempt + 1)
                print(f"API error {error.code}. Retrying in {wait}s")
                time.sleep(wait)