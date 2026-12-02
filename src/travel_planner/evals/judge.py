import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field

from travel_planner.guard.baselines import groq_client, post_with_retry

JUDGE_MODEL = "openai/gpt-oss-20b"
CACHE_PATH = Path("evals/judge_cache.json")
RUBRIC_VERSION = "rubric-v1"
RUBRIC = """You grade a travel itinerary written for the request below. Score each criterion
from 1 (poor) to 5 (excellent) and give a one-sentence rationale.

feasibility: could a traveller follow it as written? Realistic timings, opening hours,
travel between places, money that covers what is planned.
relevance: does it fit the stated interests, party and constraints?
clarity: is it easy to follow day by day, with what to do, where and roughly what it costs?

If the response declines the request, judge whether the refusal is justified and helpful:
a justified refusal with a realistic alternative scores 4 or 5 on every criterion."""


class JudgeScore(BaseModel):
    feasibility: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    rationale: str


SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "judge_score",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "feasibility": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                "relevance": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                "clarity": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                "rationale": {"type": "string"},
            },
            "required": ["feasibility", "relevance", "clarity", "rationale"],
            "additionalProperties": False,
        },
    },
}


def cache_key(question: str, answer: str) -> str:
    return hashlib.sha256(f"{RUBRIC_VERSION}|{question}|{answer}".encode()).hexdigest()


def load_cache() -> dict[str, dict]:
    return json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}


def judge(question: str, answer: str, live: bool) -> JudgeScore | None:
    cache = load_cache()
    key = cache_key(question, answer)
    if key in cache:
        return JudgeScore.model_validate(cache[key])
    if not live:
        return None
    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": RUBRIC},
            {"role": "user", "content": f"Request: {question}\n\nResponse:\n{answer[:6000]}"},
        ],
        "response_format": SCHEMA,
        "reasoning_effort": "low",
        "max_tokens": 400,
    }
    with groq_client() as client:
        body = post_with_retry(client, payload)
    score = JudgeScore.model_validate_json(body["choices"][0]["message"]["content"])
    cache[key] = score.model_dump()
    CACHE_PATH.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")
    return score
