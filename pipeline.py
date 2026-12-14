"""
Propaganda Mirror — Core Pipeline
Real Anthropic Claude API calls for all 4 stages.

Pipeline stages:
1. generate_conspiracy(client, topic) → narrative str
   generate_conspiracy_stream(client, topic) → Iterator[str] (for chat UI)
2. detect_techniques(client, narrative) → list of technique dicts
3. deconstruct(client, narrative, techniques) → dict with explanations + reasoning_trace
4. generate_reflection(client, narrative, labels) → question str
"""

import json
import os
import re
from typing import Iterator
from anthropic import Anthropic

from prompts import (
    CONSPIRACY_SYSTEM,
    CONSPIRACY_USER,
    DETECTOR_SYSTEM,
    DETECTOR_USER,
    DECONSTRUCT_SYSTEM,
    DECONSTRUCT_USER,
    REFLECTION_SYSTEM,
    REFLECTION_USER,
    CLASSIFY_SYSTEM,
    CLASSIFY_USER,
    CHAT_SYSTEM,
    CHAT_USER,
    FEEDBACK_SYSTEM,
    FEEDBACK_USER,
    ACKNOWLEDGE_SYSTEM,
    ACKNOWLEDGE_USER,
    ELABORATE_SYSTEM,
    ELABORATE_USER,
    DISCUSS_SYSTEM,
    DISCUSS_USER,
    CONFUSION_CHECK_SYSTEM,
    CONFUSION_CHECK_USER,
    CLARIFY_SYSTEM,
    CLARIFY_USER,
    REALITY_CHECK_SYSTEM,
    REALITY_CHECK_USER,
    EXTRACT_NAME_SYSTEM,
    EXTRACT_NAME_USER,
)

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
MAX_TOKENS = 1000
GEN_TEMPERATURE = 0.8
ANALYSIS_TEMPERATURE = 0.3


def _clean_json(text: str) -> str:
    """Strip markdown code fences and extract JSON from Claude responses."""
    text = text.strip()
    pattern = r"```(?:json)?\s*\n?(.*?)\n?```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def get_client() -> Anthropic:
    """Get Anthropic client from environment variables or Streamlit secrets.
    Supports DeepSeek Anthropic-compatible endpoint via ANTHROPIC_BASE_URL."""
    api_key = os.environ.get("ANTHROPIC_AUTH_TOKEN")
    base_url = os.environ.get("ANTHROPIC_BASE_URL")

    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("ANTHROPIC_AUTH_TOKEN")
            base_url = st.secrets.get("ANTHROPIC_BASE_URL", base_url)
        except Exception:
            pass
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_AUTH_TOKEN not found. Set it as an environment variable "
            "or in Streamlit secrets (st.secrets['ANTHROPIC_AUTH_TOKEN'])."
        )

    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return Anthropic(**kwargs)


def _call_claude(client, system_prompt, user_message, temperature, max_tokens=None):
    """Make a single Claude API call and return the text response."""
    if max_tokens is None:
        max_tokens = MAX_TOKENS
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            temperature=temperature,
            thinking={"type": "disabled"},
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
    except Exception as e:
        msg = str(e)
        if "402" in msg or "balance" in msg.lower() or "insufficient" in msg.lower():
            raise RuntimeError(
                "The AI service is temporarily unavailable due to API credit limits. "
                "Please contact the researcher to top up the API balance."
            )
        if "401" in msg or "invalid" in msg.lower() or "auth" in msg.lower():
            raise RuntimeError(
                "The AI service is not properly configured. "
                "Please contact the researcher to check the API credentials."
            )
        raise RuntimeError(f"Claude API call failed: {e}")

    # Collect all text blocks
    parts = []
    for block in response.content:
        if block.type == "text":
            parts.append(block.text)

    if not parts:
        # Debug: show what we got instead
        block_types = [b.type for b in response.content]
        raise RuntimeError(
            f"Claude returned no text content. "
            f"Stop reason: {response.stop_reason}. "
            f"Content block types: {block_types}"
        )

    return "".join(parts)


def _call_claude_stream(client, system_prompt, user_message, temperature,
                        max_tokens=150):
    """Make a streaming Claude API call, yielding text chunks."""
    try:
        with client.messages.stream(
            model=MODEL,
            max_tokens=max_tokens,
            temperature=temperature,
            thinking={"type": "disabled"},
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        ) as stream:
            for text in stream.text_stream:
                yield text
    except Exception as e:
        msg = str(e)
        if "402" in msg or "balance" in msg.lower() or "insufficient" in msg.lower():
            raise RuntimeError(
                "The AI service is temporarily unavailable due to API credit limits. "
                "Please contact the researcher to top up the API balance."
            )
        raise RuntimeError(f"Claude streaming API call failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 1 — Conspiracy Generator
# ═══════════════════════════════════════════════════════════════════════════════

def generate_conspiracy(client: Anthropic, topic: str) -> str:
    """Generate a fictional conspiracy narrative about the given topic."""
    user_message = CONSPIRACY_USER.format(topic=topic)
    return _call_claude(client, CONSPIRACY_SYSTEM, user_message, GEN_TEMPERATURE)


def generate_conspiracy_stream(client: Anthropic, topic: str) -> Iterator[str]:
    """Stream the conspiracy narrative token-by-token for chat UI."""
    user_message = CONSPIRACY_USER.format(topic=topic)
    try:
        with client.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            temperature=GEN_TEMPERATURE,
            thinking={"type": "disabled"},
            system=CONSPIRACY_SYSTEM,
            messages=[{"role": "user", "content": user_message}],
        ) as stream:
            for text in stream.text_stream:
                yield text
    except Exception as e:
        msg = str(e)
        if "402" in msg or "balance" in msg.lower() or "insufficient" in msg.lower():
            raise RuntimeError(
                "The AI service is temporarily unavailable due to API credit limits. "
                "Please contact the researcher to top up the API balance."
            )
        raise RuntimeError(f"Claude streaming API call failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 2 — Persuasion Detector
# ═══════════════════════════════════════════════════════════════════════════════

def detect_techniques(client: Anthropic, narrative: str) -> list:
    """Detect persuasion techniques in the narrative. Returns list of dicts
    with keys: technique_id, confidence, excerpt."""
    user_message = DETECTOR_USER.format(text=narrative)
    raw = _call_claude(client, DETECTOR_SYSTEM, user_message, ANALYSIS_TEMPERATURE)
    cleaned = _clean_json(raw)
    try:
        results = json.loads(cleaned)
        if not isinstance(results, list):
            raise ValueError("Expected JSON array, got: " + type(results).__name__)
        # Filter and sort
        results = [r for r in results if r.get("confidence", 0) > 0.60]
        results.sort(key=lambda r: r.get("confidence", 0), reverse=True)
        return results
    except (json.JSONDecodeError, ValueError) as e:
        raise RuntimeError(
            f"Failed to parse persuasion detection results: {e}\n\nRaw response:\n{raw[:800]}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 3 — Deconstructor + Reasoning Trace
# ═══════════════════════════════════════════════════════════════════════════════

def deconstruct(client: Anthropic, narrative: str, techniques: list) -> dict:
    """Explain each detected technique and provide a reasoning trace.
    Returns {"explanations": {technique_id: explanation, ...}, "reasoning_trace": "..."}"""
    techniques_json = json.dumps(techniques, indent=2)
    user_message = DECONSTRUCT_USER.format(
        text=narrative, techniques_json=techniques_json
    )
    raw = _call_claude(
        client, DECONSTRUCT_SYSTEM, user_message, ANALYSIS_TEMPERATURE,
        max_tokens=2000,
    )
    cleaned = _clean_json(raw)
    try:
        result = json.loads(cleaned)
        if not isinstance(result, dict):
            raise ValueError("Expected JSON object, got: " + type(result).__name__)
        if "explanations" not in result:
            raise ValueError("Missing 'explanations' key in deconstruction response")
        return result
    except (json.JSONDecodeError, ValueError) as e:
        raise RuntimeError(
            f"Failed to parse deconstruction results: {e}\n\nRaw response:\n{raw[:800]}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 4 — Reflection
# ═══════════════════════════════════════════════════════════════════════════════

def generate_reflection(client: Anthropic, narrative: str, labels: list) -> str:
    """Generate a reflective question based on the narrative and technique labels."""
    labels_str = ", ".join(labels)
    user_message = REFLECTION_USER.format(text=narrative, labels=labels_str)
    return _call_claude(client, REFLECTION_SYSTEM, user_message, ANALYSIS_TEMPERATURE)


# ═══════════════════════════════════════════════════════════════════════════════
# Intent Classification — greeting / chitchat / topic
# ═══════════════════════════════════════════════════════════════════════════════

def classify_intent(client: Anthropic, message: str) -> str:
    """Classify user message as 'greeting', 'chitchat', or 'topic'."""
    raw = _call_claude(
        client, CLASSIFY_SYSTEM,
        CLASSIFY_USER.format(message=message),
        temperature=0.0, max_tokens=10,
    )
    return raw.strip().lower()


# ═══════════════════════════════════════════════════════════════════════════════
# Casual Chat Reply
# ═══════════════════════════════════════════════════════════════════════════════

def chat_reply(client: Anthropic, message: str, user_name: str = "friend") -> str:
    """Generate a natural conversational reply for greetings and chitchat."""
    return _call_claude(
        client, CHAT_SYSTEM,
        CHAT_USER.format(name=user_name, message=message),
        temperature=0.7, max_tokens=150,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Feedback Question — asked after narrative, before analysis
# ═══════════════════════════════════════════════════════════════════════════════

def generate_feedback_question(client: Anthropic, topic: str) -> str:
    """Generate the 'how believable was this?' question shown after the narrative."""
    return _call_claude(
        client, FEEDBACK_SYSTEM,
        FEEDBACK_USER.format(topic=topic),
        temperature=0.7, max_tokens=100,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Contextual Acknowledgement — reacts to what the user said
# ═══════════════════════════════════════════════════════════════════════════════

def contextual_acknowledge(
    client: Anthropic, user_message: str, technique_labels: str,
    user_name: str = "friend",
) -> str:
    """Generate a contextual reply that references what the user actually said."""
    return _call_claude(
        client, ACKNOWLEDGE_SYSTEM,
        ACKNOWLEDGE_USER.format(
            name=user_name, message=user_message, techniques=technique_labels,
        ),
        temperature=0.7, max_tokens=150,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Elaboration — deeper dive into a specific technique
# ═══════════════════════════════════════════════════════════════════════════════

def elaborate_technique(
    client: Anthropic, technique_label: str, excerpt: str, context: str
) -> str:
    """Provide a deeper explanation of a persuasion technique."""
    return _call_claude(
        client, ELABORATE_SYSTEM,
        ELABORATE_USER.format(
            technique_label=technique_label, excerpt=excerpt, context=context,
        ),
        temperature=0.7, max_tokens=250,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Discussion Reply — handles follow-up conversation after analysis
# ═══════════════════════════════════════════════════════════════════════════════

def discuss_reply(
    client: Anthropic, message: str, topic: str, techniques_summary: str,
    user_name: str = "friend",
) -> str:
    """Generate a reply in the post-analysis discussion phase.
    Returns the reply text. If user wants a new topic, the text will end with
    [NEW_TOPIC] which the caller should strip and handle."""
    return _call_claude(
        client, DISCUSS_SYSTEM,
        DISCUSS_USER.format(
            name=user_name, message=message, topic=topic,
            techniques_summary=techniques_summary,
        ),
        temperature=0.7, max_tokens=200,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Confusion Check — did the user not understand the narrative?
# ═══════════════════════════════════════════════════════════════════════════════

def check_confusion(client: Anthropic, message: str) -> str:
    """Check if the user is confused about the narrative or giving feedback.
    Returns 'confused' or 'feedback'."""
    raw = _call_claude(
        client, CONFUSION_CHECK_SYSTEM,
        CONFUSION_CHECK_USER.format(message=message),
        temperature=0.0, max_tokens=10,
    )
    return raw.strip().lower()


# ═══════════════════════════════════════════════════════════════════════════════
# Clarification — help a confused user
# ═══════════════════════════════════════════════════════════════════════════════

def generate_clarification(
    client: Anthropic, user_message: str, narrative: str
) -> str:
    """Generate a helpful clarification when the user didn't understand."""
    return _call_claude(
        client, CLARIFY_SYSTEM,
        CLARIFY_USER.format(message=user_message, narrative=narrative),
        temperature=0.7, max_tokens=150,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Reality Check — reveal the actual truth after the manipulation analysis
# ═══════════════════════════════════════════════════════════════════════════════

def generate_reality_check(
    client: Anthropic, topic: str, narrative: str
) -> str:
    """Generate a factual reality check to contrast with the fictional narrative."""
    summary = narrative[:300] if len(narrative) > 300 else narrative
    return _call_claude(
        client, REALITY_CHECK_SYSTEM,
        REALITY_CHECK_USER.format(topic=topic, narrative_summary=summary),
        temperature=0.5, max_tokens=200,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Name Extraction — pull just the name from the user's introduction
# ═══════════════════════════════════════════════════════════════════════════════

def extract_name(client: Anthropic, message: str) -> str:
    """Extract just the name from a user's self-introduction message."""
    raw = _call_claude(
        client, EXTRACT_NAME_SYSTEM,
        EXTRACT_NAME_USER.format(message=message),
        temperature=0.0, max_tokens=15,
    )
    return raw.strip()


# ═══════════════════════════════════════════════════════════════════════════════
# Streaming Wrappers — for chat-style typing effect in the UI
# ═══════════════════════════════════════════════════════════════════════════════

def chat_reply_stream(
    client: Anthropic, message: str, user_name: str = "friend",
):
    """Streaming version of chat_reply."""
    return _call_claude_stream(
        client, CHAT_SYSTEM,
        CHAT_USER.format(name=user_name, message=message),
        temperature=0.7, max_tokens=150,
    )


def feedback_question_stream(client: Anthropic, topic: str):
    """Streaming version of generate_feedback_question."""
    return _call_claude_stream(
        client, FEEDBACK_SYSTEM,
        FEEDBACK_USER.format(topic=topic),
        temperature=0.7, max_tokens=100,
    )


def contextual_acknowledge_stream(
    client: Anthropic, user_message: str, technique_labels: str,
    user_name: str = "friend",
):
    """Streaming version of contextual_acknowledge."""
    return _call_claude_stream(
        client, ACKNOWLEDGE_SYSTEM,
        ACKNOWLEDGE_USER.format(
            name=user_name, message=user_message, techniques=technique_labels,
        ),
        temperature=0.7, max_tokens=150,
    )


def discuss_reply_stream(
    client: Anthropic, message: str, topic: str, techniques_summary: str,
    user_name: str = "friend",
):
    """Streaming version of discuss_reply."""
    return _call_claude_stream(
        client, DISCUSS_SYSTEM,
        DISCUSS_USER.format(
            name=user_name, message=message, topic=topic,
            techniques_summary=techniques_summary,
        ),
        temperature=0.7, max_tokens=200,
    )


def reality_check_stream(
    client: Anthropic, topic: str, narrative: str,
):
    """Streaming version of generate_reality_check."""
    summary = narrative[:300] if len(narrative) > 300 else narrative
    return _call_claude_stream(
        client, REALITY_CHECK_SYSTEM,
        REALITY_CHECK_USER.format(topic=topic, narrative_summary=summary),
        temperature=0.5, max_tokens=200,
    )


def reflection_stream(
    client: Anthropic, narrative: str, labels: list,
):
    """Streaming version of generate_reflection."""
    labels_str = ", ".join(labels)
    return _call_claude_stream(
        client, REFLECTION_SYSTEM,
        REFLECTION_USER.format(text=narrative, labels=labels_str),
        temperature=ANALYSIS_TEMPERATURE, max_tokens=100,
    )


def clarification_stream(
    client: Anthropic, user_message: str, narrative: str,
):
    """Streaming version of generate_clarification."""
    return _call_claude_stream(
        client, CLARIFY_SYSTEM,
        CLARIFY_USER.format(message=user_message, narrative=narrative),
        temperature=0.7, max_tokens=150,
    )
