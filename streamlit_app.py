import contextlib
import datetime
import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="🌍 Travel Planner Agentic Application",
    page_icon="🌍",
    layout="centered",
    initial_sidebar_state="expanded",
)


def _get_setting(key: str, default: str = "") -> str:
    """Read config from Streamlit secrets first (for deployed apps), falling back to env vars."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


BACKEND_URL = _get_setting("BACKEND_URL", "http://localhost:8000")
BACKEND_API_KEY = _get_setting("BACKEND_API_KEY", "")
REQUEST_TIMEOUT_SECONDS = 120
# Statuses that typically mean "the free-tier backend was asleep and Render's
# gateway gave up before it finished waking" rather than a real app error.
COLD_START_STATUS_CODES = {502, 503}


def _is_daily_cap_message(backend_detail: str) -> bool:
    return bool(backend_detail) and "daily capacity" in backend_detail.lower()


def _friendly_error_message(status_code: int, backend_detail: str) -> str:
    """Map backend error responses to messages a visitor actually understands."""
    if _is_daily_cap_message(backend_detail):
        # Distinct from a plain rate limit - waiting a minute won't help here, only tomorrow will.
        return backend_detail
    if status_code == 429:
        return "You're sending requests a bit too fast - please wait about a minute and try again."
    if status_code in COLD_START_STATUS_CODES:
        return backend_detail or (
            "The backend looks like it's waking up from sleep (this can take up to a minute "
            "on its first request in a while). Please hit Retry below."
        )
    if status_code == 504:
        return backend_detail or "That request took too long to finish. Please try again."
    return backend_detail or f"Something went wrong (HTTP {status_code}). Please try again."


def _is_retryable_soon(status_code: int, backend_detail: str) -> bool:
    """Whether a short wait + Retry click can plausibly fix this, vs. only time (a new day,
    a human fixing config) can. The daily cap is the one case that looks retryable by status
    code alone but isn't."""
    if _is_daily_cap_message(backend_detail):
        return False
    return status_code in COLD_START_STATUS_CODES or status_code == 429


if "messages" not in st.session_state:
    st.session_state.messages = []
if "backend_pinged" not in st.session_state:
    st.session_state.backend_pinged = False
if "retry_question" not in st.session_state:
    st.session_state.retry_question = None

# Best-effort wake-up ping, once per browser session - gives a sleeping free-tier
# backend a head start before the visitor's first real question is ready to send.
if not st.session_state.backend_pinged:
    st.session_state.backend_pinged = True
    with contextlib.suppress(requests.exceptions.RequestException):
        requests.get(f"{BACKEND_URL}/health", timeout=5)

with st.sidebar:
    st.header("🌍 AI Travel Planner")
    st.caption(
        "An agentic travel planner that builds full itineraries using live weather, "
        "attractions, restaurants, transportation and cost-breakdown data."
    )
    st.divider()
    st.markdown(f"**Backend:** `{BACKEND_URL}`")
    if not BACKEND_API_KEY:
        st.caption(
            "No backend API key configured - requests only work if the backend has auth disabled."
        )
    st.divider()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.retry_question = None
        st.rerun()

st.title("🌍 Travel Planner Agentic Application")
st.caption("Tell me where you want to go, and I'll build a full trip plan.")
st.caption(
    "First request in a while? The backend may be waking up from sleep - that can take "
    "up to a minute. If it fails, just hit Retry."
)

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            st.download_button(
                "Download this plan (.md)",
                data=message["content"],
                file_name=f"travel_plan_{i}.md",
                mime="text/markdown",
                key=f"download_{i}",
            )


def _submit_query(question: str, show_user_message: bool = True, is_retry: bool = False) -> None:
    if show_user_message:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

    with st.chat_message("assistant"):
        spinner_text = (
            "Retrying..."
            if is_retry
            else "Planning your trip... (first request after idle time can take up to a minute)"
        )
        with st.spinner(spinner_text):
            try:
                headers = {"X-API-Key": BACKEND_API_KEY} if BACKEND_API_KEY else {}
                response = requests.post(
                    f"{BACKEND_URL}/query",
                    json={"question": question},
                    headers=headers,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
            except requests.exceptions.RequestException:
                st.error(
                    "Could not reach the travel planner backend. It may still be waking up - "
                    "please hit Retry below in a moment."
                )
                st.session_state.retry_question = question
                return

            if response.status_code == 200:
                answer = response.json().get("answer", "No answer returned.")
                generated_at = datetime.datetime.now().strftime("%Y-%m-%d at %H:%M")
                markdown_content = (
                    "# 🌍 AI Travel Plan\n\n"
                    f"**Generated:** {generated_at}\n\n"
                    "---\n\n"
                    f"{answer}\n\n"
                    "---\n\n"
                    "*This travel plan was generated by AI. Please verify all information, "
                    "especially prices, operating hours, and travel requirements before your trip.*"
                )
                st.markdown(markdown_content)
                st.session_state.messages.append({"role": "assistant", "content": markdown_content})
                st.session_state.retry_question = None
                st.download_button(
                    "Download this plan (.md)",
                    data=markdown_content,
                    file_name="travel_plan.md",
                    mime="text/markdown",
                    key=f"download_latest_{len(st.session_state.messages)}",
                )
            else:
                try:
                    detail = response.json().get("error", "")
                except ValueError:
                    detail = ""
                st.error(_friendly_error_message(response.status_code, detail))
                st.session_state.retry_question = (
                    question if _is_retryable_soon(response.status_code, detail) else None
                )


user_input = st.chat_input("e.g. Plan a trip to Goa for 5 days")

if user_input:
    st.session_state.retry_question = None
    _submit_query(user_input)

if st.session_state.retry_question and st.button("🔄 Retry"):
    pending_question = st.session_state.retry_question
    st.session_state.retry_question = None
    _submit_query(pending_question, show_user_message=False, is_retry=True)
