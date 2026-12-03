import os
import time

import httpx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def post_with_retry(client: httpx.Client, payload: dict, attempts: int = 6) -> dict:
    for attempt in range(attempts):
        try:
            response = client.post(GROQ_URL, json=payload)
        except httpx.TransportError:
            time.sleep(min(2**attempt, 60))
            continue
        if response.status_code != 429:
            response.raise_for_status()
            return response.json()
        wait = float(response.headers.get("retry-after", 2**attempt))
        time.sleep(min(wait, 60))
    raise RuntimeError(f"Groq request failed after {attempts} attempts")


def groq_client() -> httpx.Client:
    key = os.environ["GROQ_API_KEY"]
    return httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=60)
