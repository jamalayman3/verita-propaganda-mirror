"""
Verita — Propaganda Mirror (Streamlit Chat App)
Run with: python -m streamlit run app.py

Interactive conversational AI for real-time persuasion
and misinformation awareness. Built for academic research (IJHCI).
"""

from datetime import datetime
import json
import os
import uuid

import streamlit as st
from pipeline import (
    get_client,
    generate_conspiracy_stream,
    detect_techniques,
    deconstruct,
    classify_intent,
    check_confusion,
    extract_name,
    chat_reply_stream,
    feedback_question_stream,
    contextual_acknowledge_stream,
    discuss_reply_stream,
    reality_check_stream,
    reflection_stream,
    clarification_stream,
)

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

SURVEY_QUESTIONS = [
    {
        "id": "confidence",
        "question": "How confident are you in your ability to spot misinformation and persuasion tactics online?",
        "options": ["Not at all confident", "Slightly confident", "Moderately confident", "Very confident", "Extremely confident"],
    },
    {
        "id": "trust_ai",
        "question": "How much do you trust AI-generated content to be factual and unbiased?",
        "options": ["Don't trust at all", "Slightly trust", "Moderately trust", "Mostly trust", "Completely trust"],
    },
    {
        "id": "awareness",
        "question": "How often do you actively question whether online content might be manipulating you?",
        "options": ["Never", "Rarely", "Sometimes", "Often", "Always"],
    },
]

# CUQ (Chatbot Usability Questionnaire) — 16 items, 5-point Likert
# Odd = positive, Even = negative. Score formula: ((sum_odd - 8) + (40 - sum_even)) / 64 * 100
CUQ_QUESTIONS = [
    # Positive (odd)
    {"id": "cuq_01", "text": "Verita's personality was realistic and engaging", "polarity": "positive"},
    {"id": "cuq_02", "text": "Verita seemed too robotic and impersonal", "polarity": "negative"},
    {"id": "cuq_03", "text": "Verita was welcoming and made me feel comfortable", "polarity": "positive"},
    {"id": "cuq_04", "text": "Verita seemed unfriendly or cold", "polarity": "negative"},
    {"id": "cuq_05", "text": "Verita clearly explained what it does and how it works", "polarity": "positive"},
    {"id": "cuq_06", "text": "I was unsure what Verita was trying to do or achieve", "polarity": "negative"},
    {"id": "cuq_07", "text": "Verita was easy to interact with and navigate", "polarity": "positive"},
    {"id": "cuq_08", "text": "It was easy to get confused or lost when using Verita", "polarity": "negative"},
    {"id": "cuq_09", "text": "Verita understood my messages and responded appropriately", "polarity": "positive"},
    {"id": "cuq_10", "text": "Verita failed to understand what I was saying", "polarity": "negative"},
    {"id": "cuq_11", "text": "Verita's responses were useful, informative, and educational", "polarity": "positive"},
    {"id": "cuq_12", "text": "Verita's responses felt irrelevant or off-topic", "polarity": "negative"},
    {"id": "cuq_13", "text": "Verita handled mistakes or unexpected inputs gracefully", "polarity": "positive"},
    {"id": "cuq_14", "text": "Verita seemed unable to recover from errors", "polarity": "negative"},
    {"id": "cuq_15", "text": "Overall, Verita was easy to use", "polarity": "positive"},
    {"id": "cuq_16", "text": "Verita felt overly complicated or confusing to use", "polarity": "negative"},
]
CUQ_OPTIONS = ["Strongly Disagree", "Disagree", "Neutral", "Agree", "Strongly Agree"]

TOPIC_SUGGESTIONS = [
    "5G health effects", "Moon landing", "Big Pharma", "Climate change",
    "Celebrity culture", "Bottled water", "Fast fashion", "Social media algorithms",
    "Organic food", "Electric cars",
]

# Use /data on HuggingFace Docker (persistent), fall back to local logs/
if os.path.exists("/data"):
    LOG_DIR = "/data/logs"
else:
    LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "conversation_log.jsonl")
CUQ_LOG_FILE = os.path.join(LOG_DIR, "cuq_results.csv")
CUQ_CSV_HEADERS = [
    "participant_id", "timestamp",
    "cuq_01", "cuq_02", "cuq_03", "cuq_04", "cuq_05", "cuq_06",
    "cuq_07", "cuq_08", "cuq_09", "cuq_10", "cuq_11", "cuq_12",
    "cuq_13", "cuq_14", "cuq_15", "cuq_16", "cuq_total",
    "pre_confidence", "pre_trust_ai", "pre_awareness",
    "post_confidence", "post_trust_ai", "post_awareness",
]

# ═══════════════════════════════════════════════════════════════════════════════
# Avatar — Pixel Art Emotions
# ═══════════════════════════════════════════════════════════════════════════════

AVATAR_DIR = "avatars"
AVATAR = {
    "happy": os.path.join(AVATAR_DIR, "happy_face.png"),
    "listening": os.path.join(AVATAR_DIR, "listening_face.png"),
    "confused": os.path.join(AVATAR_DIR, "confused_face.png"),
    "conspiracy": os.path.join(AVATAR_DIR, "conspiracy_face.png"),
    "truth": os.path.join(AVATAR_DIR, "truth_face.png"),
}
DEFAULT_AVATAR = AVATAR["listening"]

# Map message types to avatar emotions
AVATAR_FOR_MSGTYPE = {
    "welcome": "happy",
    "narrative": "conspiracy",
    "feedback_question": "listening",
    "combined_analysis": "truth",
    "reflection": "listening",
    "acknowledgement": "happy",
    "reality_check": "truth",
    "chat_reply": "listening",
    "error": "confused",
}


def get_avatar(msg_type: str = "chat_reply", emotion: str = None) -> str:
    """Return the avatar image path for a given message type or explicit emotion."""
    if emotion and emotion in AVATAR:
        return AVATAR[emotion]
    emo = AVATAR_FOR_MSGTYPE.get(msg_type, "listening")
    return AVATAR.get(emo, DEFAULT_AVATAR)


def show_avatar(emotion="listening", width=75):
    """Render a large pixel-art avatar inline using st.image."""
    path = AVATAR.get(emotion, DEFAULT_AVATAR)
    st.image(path, width=width)


# ═══════════════════════════════════════════════════════════════════════════════
# Page Config
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Verita — Propaganda Mirror",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="auto",
)

# ═══════════════════════════════════════════════════════════════════════════════
# Persuasion Technique Metadata
# ═══════════════════════════════════════════════════════════════════════════════

TECHNIQUE_META = {
    "fear_appeal": {"label": "Fear Appeal", "icon": "⚠️", "color": "#ff2222"},
    "false_authority": {"label": "False Authority", "icon": "🎭", "color": "#ff6b00"},
    "secrecy_framing": {"label": "Secrecy Framing", "icon": "🔒", "color": "#9b59b6"},
    "pattern_illusion": {"label": "Pattern Illusion", "icon": "🔗", "color": "#e67e22"},
    "emotional_framing": {"label": "Emotional Framing", "icon": "💢", "color": "#e74c3c"},
    "us_vs_them": {"label": "Us vs. Them", "icon": "⚔️", "color": "#c0392b"},
    "confirmation_bias": {"label": "Confirmation Bias Exploit", "icon": "🔄", "color": "#2980b9"},
}

# ═══════════════════════════════════════════════════════════════════════════════
# CSS
# ═══════════════════════════════════════════════════════════════════════════════

def inject_styles():
    theme = st.session_state.get("theme", "dark")
    bg = "#080a0c" if theme == "dark" else "#f5f5f5"
    surface = "#0f1317" if theme == "dark" else "#ffffff"
    border = "#1c2128" if theme == "dark" else "#e0e0e0"
    border_hi = "#2d3748" if theme == "dark" else "#c0c0c0"
    text = "#c9d1d9" if theme == "dark" else "#1a1a1a"
    text_dim = "#6e7681" if theme == "dark" else "#888888"
    red = "#ff3333"
    green = "#3fb950" if theme == "dark" else "#1a7a2e"
    purple = "#a371f7" if theme == "dark" else "#6b3fa0"
    narrative_bg = "#0b0e12" if theme == "dark" else "#f0f0f0"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;400;500;600;700&family=Barlow+Condensed:wght@600;700&display=swap');

    :root {{
        --text: {text};
        --text-dim: {text_dim};
        --color: #888;
    }}

    html, body, .stApp {{
        background-color: {bg} !important;
        color: {text} !important;
        font-family: 'Barlow', sans-serif !important;
    }}

    #MainMenu, footer, header {{ visibility: hidden; }}
    .block-container {{
        padding-top: 1rem !important;
        padding-bottom: 2rem !important;
        max-width: 780px !important;
    }}

    /* ── Header ── */
    .pm-chat-header {{
        text-align: center; padding: 1rem 0 0.5rem;
        border-bottom: 1px solid {border}; margin-bottom: 0.5rem;
    }}
    .pm-chat-title {{
        font-family: 'Barlow Condensed', sans-serif; font-size: 1.5rem;
        font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: {text};
    }}

    /* ── Chat input ── */
    .stChatInput textarea {{
        background-color: {surface} !important;
        border: 1px solid {border_hi} !important;
        color: {text} !important; border-radius: 8px !important; font-size: 0.95rem !important;
    }}
    .stChatInput textarea:focus {{
        border-color: {red} !important;
        box-shadow: 0 0 0 2px rgba(255,51,51,0.12) !important;
    }}

    /* ── Narrative ── */
    .pm-narrative {{
        background: {narrative_bg}; border: 1px solid {border_hi};
        border-radius: 6px; padding: 1rem 1.25rem; font-size: 0.9rem;
        line-height: 1.7; color: {text};
    }}
    .pm-narrative-stamp {{
        font-family: 'Share Tech Mono', monospace; font-size: 0.6rem;
        letter-spacing: 0.08em; color: {red}; margin-top: 0.35rem; text-transform: uppercase;
    }}

    /* ── Feedback ── */
    .pm-feedback {{ font-size: 0.92rem; color: #e6a817; line-height: 1.5; margin-top: 0.5rem; }}

    /* ── Analysis ── */
    .pm-analysis-intro {{ font-size: 0.9rem; color: {text}; line-height: 1.6; margin-bottom: 0.9rem; }}
    .pm-analysis-item {{ margin-bottom: 0.75rem; border-bottom: 1px solid {border}; padding-bottom: 0.6rem; }}
    .pm-analysis-item:last-child {{ border-bottom: none; }}

    .pm-tech-chip {{
        background: {surface}; border: 1px solid {border};
        border-left: 3px solid var(--color, #888); border-radius: 5px; padding: 0.55rem 0.8rem;
    }}
    .pm-tech-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.25rem; }}
    .pm-tech-name {{
        font-family: 'Share Tech Mono', monospace; font-size: 0.7rem;
        letter-spacing: 0.06em; text-transform: uppercase;
    }}

    /* ── Reasoning ── */
    .pm-reasoning {{
        background: {narrative_bg}; border: 1px solid {border};
        border-radius: 5px; padding: 0.7rem 0.9rem;
        font-family: 'Share Tech Mono', monospace; font-size: 0.7rem;
        line-height: 1.65; color: {text_dim}; white-space: pre-wrap; margin-top: 0.4rem;
    }}

    /* ── Reflection ── */
    .pm-reflection {{
        background: {narrative_bg}; border: 1px solid {border};
        border-left: 3px solid {purple}; border-radius: 6px;
        padding: 0.9rem 1.1rem; font-size: 0.95rem; font-weight: 500;
        color: {"#d8d0e8" if theme == "dark" else "#2d1f4a"}; line-height: 1.5;
    }}
    .pm-reflection-label {{
        font-family: 'Share Tech Mono', monospace; font-size: 0.58rem;
        letter-spacing: 0.1em; color: {purple}; text-transform: uppercase; margin-bottom: 0.4rem;
    }}

    /* ── Reality check ── */
    .pm-reality {{
        background: {"#0a1410" if theme == "dark" else "#e8f5e9"};
        border: 1px solid {"#1a3a2a" if theme == "dark" else "#a5d6a7"};
        border-left: 3px solid {green}; border-radius: 6px;
        padding: 0.9rem 1.1rem; margin-top: 0.25rem;
    }}
    .pm-reality-label {{
        font-family: 'Share Tech Mono', monospace; font-size: 0.58rem;
        letter-spacing: 0.1em; color: {green}; text-transform: uppercase; margin-bottom: 0.4rem;
    }}
    .pm-reality-body {{ font-size: 0.88rem; line-height: 1.55; color: {"#c0d8c0" if theme == "dark" else "#1a3a1a"}; }}

    /* ── Common ── */
    .pm-chat-reply {{ font-size: 0.9rem; line-height: 1.6; color: {text}; }}
    .pm-ack {{ font-size: 0.88rem; color: {text}; line-height: 1.6; }}
    .pm-welcome {{ font-size: 0.95rem; line-height: 1.7; color: {text}; }}
    .pm-welcome strong {{ color: {"#fff" if theme == "dark" else "#000"}; }}
    .pm-error {{
        background: {"#1a0a0a" if theme == "dark" else "#fff0f0"};
        border: 1px solid #5c1a1a; border-radius: 6px;
        padding: 0.7rem 1rem; color: #ff6b6b; font-size: 0.82rem; line-height: 1.5;
    }}
    .pm-phase-label {{
        font-family: 'Share Tech Mono', monospace; font-size: 0.62rem;
        letter-spacing: 0.1em; text-transform: uppercase; color: {text_dim}; margin-bottom: 0.4rem;
    }}

    /* ── Typing dots ── */
    .pm-typing {{ display: inline-flex; gap: 4px; padding: 4px 0; align-items: center; }}
    .pm-typing span {{
        width: 6px; height: 6px; background: {text_dim}; border-radius: 50%;
        animation: pm-dot 1.4s infinite ease-in-out both;
    }}
    .pm-typing span:nth-child(1) {{ animation-delay: -0.32s; }}
    .pm-typing span:nth-child(2) {{ animation-delay: -0.16s; }}
    @keyframes pm-dot {{
        0%, 80%, 100% {{ transform: scale(0.4); opacity: 0.3; }}
        40% {{ transform: scale(1); opacity: 1; }}
    }}

    /* ── Topic suggestion chips ── */
    .pm-chip-row {{ display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 0.5rem; }}
    .pm-chip-row button {{
        background: {surface} !important; border: 1px solid {border_hi} !important;
        color: {text_dim} !important; border-radius: 20px !important;
        font-size: 0.75rem !important; padding: 0.25rem 0.75rem !important;
        cursor: pointer !important; transition: all 0.15s !important;
        font-family: 'Barlow', sans-serif !important; min-height: auto !important;
        line-height: 1.4 !important;
    }}
    .pm-chip-row button:hover {{
        border-color: {red} !important; color: {red} !important;
    }}

    /* ── Survey ── */
    .pm-survey-box {{
        background: {surface}; border: 1px solid {border_hi}; border-radius: 10px;
        padding: 2rem; max-width: 600px; margin: 0 auto;
    }}
    .pm-survey-title {{
        font-family: 'Barlow Condensed', sans-serif; font-size: 1.4rem;
        font-weight: 700; color: {text}; text-align: center; margin-bottom: 0.3rem;
    }}
    .pm-survey-subtitle {{
        font-size: 0.82rem; color: {text_dim}; text-align: center; margin-bottom: 1.5rem;
    }}
    .pm-survey-q {{
        font-size: 0.9rem; font-weight: 600; color: {text}; margin-bottom: 0.5rem;
    }}
    .pm-survey-radio label {{
        color: {text_dim} !important; font-size: 0.85rem !important;
    }}

    /* ── Score display ── */
    .pm-score-box {{
        background: {surface}; border: 1px solid {border_hi}; border-radius: 10px;
        padding: 1.5rem; text-align: center;
    }}
    .pm-score-value {{ font-size: 2rem; font-weight: 700; color: {red}; }}
    .pm-score-label {{ font-size: 0.75rem; color: {text_dim}; text-transform: uppercase; letter-spacing: 0.1em; }}

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {{
        background-color: {surface} !important;
    }}
    section[data-testid="stSidebar"] .stMarkdown {{
        color: {text_dim} !important; font-size: 0.8rem !important;
    }}

    /* ── Misc ── */
    .stSpinner > div {{ border-top-color: {red} !important; }}
    details {{
        background: {surface} !important; border: 1px solid {border} !important;
        border-radius: 4px !important; padding: 0.4rem 0.7rem !important;
    }}
    summary {{
        font-family: 'Share Tech Mono', monospace !important; font-size: 0.68rem !important;
        color: {text_dim} !important; letter-spacing: 0.06em !important;
    }}
    .pm-footer {{
        text-align: center; font-family: 'Share Tech Mono', monospace;
        font-size: 0.6rem; color: {text_dim}; letter-spacing: 0.1em;
        padding: 1.5rem 0 0.5rem; margin-top: 2rem; border-top: 1px solid {border};
    }}
    hr {{ border-color: {border} !important; }}

    /* ── Avatar — make pixel art big and visible ── */
    /* Override Streamlit's circular clip and small avatar container */
    .stChatMessage > div:first-child,
    [data-testid="stChatMessage"] > div:first-child,
    button[data-testid="stChatMessageAvatar"],
    [data-testid="stChatMessageAvatar"] {{
        flex: 0 0 90px !important;
        width: 90px !important;
        min-width: 90px !important;
        border-radius: 10px !important;
        overflow: visible !important;
    }}
    /* Target the avatar image itself — broadest possible selector */
    .stChatMessage img,
    [data-testid="stChatMessage"] img,
    [data-testid="stChatMessageAvatar"] img,
    .stChatMessage div img,
    button[data-testid="stChatMessageAvatar"] img {{
        width: 80px !important;
        height: 80px !important;
        min-width: 80px !important;
        min-height: 80px !important;
        max-width: 80px !important;
        max-height: 80px !important;
        border-radius: 10px !important;
        object-fit: contain !important;
        image-rendering: pixelated !important;
        border: 2px solid {border_hi} !important;
        background: {surface} !important;
        padding: 3px !important;
    }}
    /* Hover effect */
    .stChatMessage img:hover,
    [data-testid="stChatMessageAvatar"] img:hover {{
        border-color: {red} !important;
        transform: scale(1.1);
        transition: transform 0.15s ease;
    }}

    /* ── Mobile ── */
    @media (max-width: 640px) {{
        .block-container {{ padding: 0.5rem !important; max-width: 100% !important; }}
        .pm-chat-title {{ font-size: 1.2rem !important; }}
        .pm-survey-box {{ padding: 1rem !important; }}
        .pm-chip-row button {{ font-size: 0.7rem !important; padding: 0.2rem 0.5rem !important; }}
        .stChatInput textarea {{ font-size: 0.85rem !important; }}
    }}
    </style>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════════

def log_event(event_type: str, data: dict):
    """Append an event to the conversation log file."""
    entry = {
        "participant_id": st.session_state.get("participant_id", "unknown"),
        "timestamp": datetime.now().isoformat(),
        "event_type": event_type,
        "data": data,
    }
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass  # Don't crash if logging fails


def get_log_download():
    """Return log file contents for download, or None."""
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return None


def log_cuq_to_csv(participant_id: str, scores: dict):
    """Append CUQ results as a row in the CUQ CSV file."""
    import csv
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        file_exists = os.path.exists(CUQ_LOG_FILE)
        with open(CUQ_LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CUQ_CSV_HEADERS)
            if not file_exists:
                writer.writeheader()
            total = calculate_cuq_score(scores)
            pre = st.session_state.get("pre_survey") or {}
            post = st.session_state.get("post_survey") or {}
            row = {
                "participant_id": participant_id,
                "timestamp": datetime.now().isoformat(),
                "cuq_total": total,
                "pre_confidence": pre.get("confidence", ""),
                "pre_trust_ai": pre.get("trust_ai", ""),
                "pre_awareness": pre.get("awareness", ""),
                "post_confidence": post.get("confidence", ""),
                "post_trust_ai": post.get("trust_ai", ""),
                "post_awareness": post.get("awareness", ""),
            }
            for qid, score in scores.items():
                row[qid] = score
            writer.writerow(row)
    except Exception:
        pass  # Don't crash if CSV logging fails


def get_cuq_csv_download():
    """Return CUQ CSV file contents for download, or None."""
    try:
        with open(CUQ_LOG_FILE, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def get_time_greeting() -> str:
    hour = datetime.now().hour
    if 5 <= hour < 12:
        return "Good morning"
    elif 12 <= hour < 17:
        return "Good afternoon"
    else:
        return "Good evening"


def _stream_text(iterator):
    """Stream narrative text to UI, return full text."""
    box = st.empty()
    parts = []
    for chunk in iterator:
        parts.append(chunk)
        box.markdown(f'<div class="pm-narrative">{"".join(parts)}▌</div>', unsafe_allow_html=True)
    box.markdown(f'<div class="pm-narrative">{"".join(parts)}</div>', unsafe_allow_html=True)
    return "".join(parts)


def _stream_reply(iterator):
    """Stream chat reply to UI, return full text."""
    box = st.empty()
    parts = []
    for chunk in iterator:
        parts.append(chunk)
        box.markdown(f'<div class="pm-chat-reply">{"".join(parts)}▌</div>', unsafe_allow_html=True)
    box.markdown(f'<div class="pm-chat-reply">{"".join(parts)}</div>', unsafe_allow_html=True)
    return "".join(parts)


def _chars(text):
    """Yield characters one at a time for streaming fixed text."""
    for c in text:
        yield c


def _build_techniques_summary(enriched: list, explanations: dict) -> str:
    parts = []
    for t in enriched:
        tid = t.get("technique_id", "")
        label = t.get("label", tid)
        excerpt = t.get("excerpt", "")
        explanation = explanations.get(tid, "")
        parts.append(f"- {label}: excerpt=\"{excerpt}\", explanation=\"{explanation}\"")
    return "\n".join(parts) if parts else "No techniques were detected."


def _rate_limited_call(fn, *args, **kwargs):
    """Wrap an API call with rate-limit and billing error handling."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        msg = str(e)
        if "429" in msg or "rate" in msg.lower():
            raise RuntimeError(
                "I'm getting a lot of questions right now! Please wait a moment "
                "and try again — the AI needs a quick breather."
            )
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
        raise


# ═══════════════════════════════════════════════════════════════════════════════
# Chat Renderers
# ═══════════════════════════════════════════════════════════════════════════════

def render_welcome():
    greeting = get_time_greeting()
    st.markdown(f"""
    <div class="pm-welcome">
        {greeting}! I'm <strong>Verita</strong>. I explore topics with people and share
        interesting perspectives on how the world works.<br><br>
        <span style="color: var(--text-dim); font-size: 0.85rem;">First — what should I call you?</span>
    </div>
    """, unsafe_allow_html=True)


def render_narrative_msg(narrative: str):
    st.markdown(f'<div class="pm-narrative">{narrative}</div>', unsafe_allow_html=True)


def render_feedback_msg(question: str):
    st.markdown(f'<div class="pm-feedback">{question}</div>', unsafe_allow_html=True)


def render_combined_analysis(enriched: list, explanations: dict, trace: str):
    st.markdown("""
    <div class="pm-analysis-intro">
        So here's what was hiding in the words — the psychological techniques
        it used to try to persuade you:
    </div>
    """, unsafe_allow_html=True)
    for t in enriched:
        tid = t.get("technique_id", "")
        color = t.get("color", "#888")
        icon = t.get("icon", "●")
        label = t.get("label", tid)
        explanation = explanations.get(tid, "")
        st.markdown(f"""
        <div class="pm-analysis-item">
            <div class="pm-tech-chip" style="--color:{color};">
                <div class="pm-tech-header">
                    <span class="pm-tech-name" style="color:{color};">{icon} {label}</span>
                </div>
            </div>
            <div style="font-size:0.88rem; line-height:1.65; color:var(--text); margin-top:0.4rem;">
                {explanation}
            </div>
        </div>
        """, unsafe_allow_html=True)
    if trace:
        with st.expander("Reasoning trace"):
            st.markdown(f'<div class="pm-reasoning">{trace}</div>', unsafe_allow_html=True)
    # Invite reaction to the techniques
    st.markdown(f"""
    <div style="font-size:0.9rem; line-height:1.6; color:var(--text); margin-top:0.8rem;">
        Which of these do you think worked on you the most?
    </div>
    """, unsafe_allow_html=True)


def render_reflection_msg(question: str):
    st.markdown(f"""
    <div class="pm-reflection">
        <div class="pm-reflection-label">Your turn to reflect</div>
        {question}
    </div>
    """, unsafe_allow_html=True)


def render_acknowledgement(text: str):
    st.markdown(f'<div class="pm-ack">{text}</div>', unsafe_allow_html=True)


def render_reality_check(text: str):
    st.markdown(f"""
    <div class="pm-reality">
        <div class="pm-reality-label">Reality check — here's the truth</div>
        <div class="pm-reality-body">{text}</div>
    </div>
    """, unsafe_allow_html=True)


def render_chat_reply(text: str):
    st.markdown(f'<div class="pm-chat-reply">{text}</div>', unsafe_allow_html=True)


def render_error_msg(msg: str):
    st.markdown(f'<div class="pm-error"><strong>Something went wrong</strong><br>{msg}</div>', unsafe_allow_html=True)


def render_message(msg: dict):
    msg_type = msg.get("msg_type", "text")
    if msg_type == "welcome":
        render_welcome()
    elif msg_type == "narrative":
        render_narrative_msg(msg["content"])
    elif msg_type == "feedback_question":
        render_feedback_msg(msg["content"])
    elif msg_type == "combined_analysis":
        techniques = msg.get("techniques", [])
        explanations = msg["data"].get("explanations", {})
        trace = msg["data"].get("reasoning_trace", "")
        render_combined_analysis(techniques, explanations, trace)
    elif msg_type == "reflection":
        render_reflection_msg(msg["content"])
    elif msg_type == "acknowledgement":
        render_acknowledgement(msg["content"])
    elif msg_type == "reality_check":
        render_reality_check(msg["content"])
    elif msg_type == "chat_reply":
        render_chat_reply(msg["content"])
    elif msg_type == "error":
        render_error_msg(msg["content"])
    else:
        st.markdown(msg["content"])


# ═══════════════════════════════════════════════════════════════════════════════
# Survey Components
# ═══════════════════════════════════════════════════════════════════════════════

def render_pre_survey():
    """Show the pre-assessment survey form."""
    st.markdown("""
    <div class="pm-survey-box">
        <div class="pm-survey-title">Quick Pre-Assessment</div>
        <div class="pm-survey-subtitle">
            Before we begin, please answer these 3 questions. Your responses help
            measure how effective this tool is at building misinformation awareness.
        </div>
    """, unsafe_allow_html=True)

    answers = {}
    for i, q in enumerate(SURVEY_QUESTIONS):
        st.markdown(f"<div class='pm-survey-q'>{i+1}. {q['question']}</div>", unsafe_allow_html=True)
        answers[q["id"]] = st.radio(
            f"Q{i+1}",
            q["options"],
            index=None,
            key=f"pre_{q['id']}",
            label_visibility="collapsed",
        )
        st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Start Chatting", use_container_width=True, type="primary"):
            if all(answers.values()):
                st.session_state.pre_survey = answers
                st.session_state.survey_stage = "chatting"
                log_event("pre_survey_complete", {"answers": answers})
                st.rerun()
            else:
                st.warning("Please answer all 3 questions.")


def render_post_survey():
    """Show the post-assessment survey form."""
    st.markdown("""
    <div class="pm-survey-box">
        <div class="pm-survey-title">Post-Assessment</div>
        <div class="pm-survey-subtitle">
            Now that you've seen how Verita works, let's see if your perspective has shifted.
        </div>
    """, unsafe_allow_html=True)

    answers = {}
    for i, q in enumerate(SURVEY_QUESTIONS):
        st.markdown(f"<div class='pm-survey-q'>{i+1}. {q['question']}</div>", unsafe_allow_html=True)
        answers[q["id"]] = st.radio(
            f"Q{i+1}",
            q["options"],
            index=None,
            key=f"post_{q['id']}",
            label_visibility="collapsed",
        )
        st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Submit & See Results", use_container_width=True, type="primary"):
            if all(answers.values()):
                st.session_state.post_survey = answers
                st.session_state.survey_stage = "done"
                log_event("post_survey_complete", {"answers": answers})
                st.rerun()
            else:
                st.warning("Please answer all 3 questions.")


def render_survey_results():
    """Show pre vs post comparison."""
    pre = st.session_state.pre_survey
    post = st.session_state.post_survey
    opt_map = {opt: i for i, opt in enumerate(SURVEY_QUESTIONS[0]["options"])}

    st.markdown("""
    <div class="pm-survey-box">
        <div class="pm-survey-title">Your Results</div>
        <div class="pm-survey-subtitle">Here's how your awareness shifted after using Verita.</div>
    """, unsafe_allow_html=True)

    for q in SURVEY_QUESTIONS:
        qid = q["id"]
        pre_val = opt_map.get(pre[qid], 0)
        post_val = opt_map.get(post[qid], 0)
        delta = post_val - pre_val
        direction = "↑" if delta > 0 else ("↓" if delta < 0 else "—")
        delta_color = "#3fb950" if delta >= 0 else "#ff3333"

        st.markdown(f"""
        <div style="margin-bottom:1rem;">
            <div style="font-size:0.85rem; font-weight:600; color:var(--text);">{q['question']}</div>
            <div style="display:flex; justify-content:space-between; margin-top:0.3rem;">
                <span style="font-size:0.78rem; color:var(--text-dim);">Before: {pre[qid]}</span>
                <span style="font-size:0.78rem; color:var(--text-dim);">After: {post[qid]}</span>
            </div>
            <div style="font-size:0.9rem; font-weight:700; color:{delta_color}; margin-top:0.1rem;">
                {direction} {abs(delta)} point{'s' if abs(delta) != 1 else ''}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Back to Chat", use_container_width=True):
        st.session_state.survey_stage = "done"
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# CUQ — Chatbot Usability Questionnaire
# ═══════════════════════════════════════════════════════════════════════════════

def calculate_cuq_score(answers: dict) -> float:
    """Calculate CUQ score from 16 answers (1-5 scale). Returns score out of 100."""
    sum_odd = sum(answers[q["id"]] for q in CUQ_QUESTIONS if q["polarity"] == "positive")
    sum_even = sum(answers[q["id"]] for q in CUQ_QUESTIONS if q["polarity"] == "negative")
    score_64 = (sum_odd - 8) + (40 - sum_even)
    return round((score_64 / 64) * 100, 1)


def render_cuq():
    """Show the CUQ evaluation form (16 questions)."""
    st.markdown("""
    <div class="pm-survey-box">
        <div class="pm-survey-title">Chatbot Usability Evaluation</div>
        <div class="pm-survey-subtitle">
            Please rate your experience using Verita. There are no right or wrong answers —
            this helps us measure how usable and effective the chatbot is.
        </div>
    """, unsafe_allow_html=True)

    answers = {}
    for i, q in enumerate(CUQ_QUESTIONS):
        q_num = i + 1
        st.markdown(
            f"<div class='pm-survey-q'>{q_num}. {q['text']}</div>",
            unsafe_allow_html=True,
        )
        answers[q["id"]] = st.radio(
            f"cuq_q{q_num}",
            CUQ_OPTIONS,
            index=None,
            key=f"cuq_{q['id']}",
            label_visibility="collapsed",
        )
        st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Submit CUQ Evaluation", use_container_width=True, type="primary"):
            if all(v is not None for v in answers.values()):
                # Convert options to scores (1-5)
                opt_to_score = {opt: i + 1 for i, opt in enumerate(CUQ_OPTIONS)}
                scored = {k: opt_to_score[v] for k, v in answers.items()}
                st.session_state.cuq_survey = scored
                st.session_state.survey_stage = "cuq_results"
                log_event("cuq_complete", {"answers": answers, "scores": scored})
                log_cuq_to_csv(st.session_state.participant_id, scored)
                st.rerun()
            else:
                st.warning("Please answer all 16 questions.")


def render_cuq_results():
    """Show CUQ results with score breakdown."""
    scores = st.session_state.cuq_survey
    total = calculate_cuq_score(scores)

    # Interpret the score
    if total >= 80:
        grade = "Excellent"
        grade_color = "#3fb950"
    elif total >= 68:
        grade = "Good"
        grade_color = "#a371f7"
    elif total >= 50:
        grade = "Average"
        grade_color = "#e6a817"
    else:
        grade = "Needs Improvement"
        grade_color = "#ff3333"

    st.markdown(f"""
    <div class="pm-survey-box">
        <div class="pm-survey-title">CUQ Results</div>
        <div class="pm-survey-subtitle">Chatbot Usability Questionnaire — scored out of 100</div>
        <div style="text-align:center; margin: 1.5rem 0;">
            <div class="pm-score-value" style="color:{grade_color};">{total} / 100</div>
            <div class="pm-score-label" style="color:{grade_color};">{grade}</div>
        </div>
    """, unsafe_allow_html=True)

    # Breakdown by dimension
    st.markdown("<div style='font-size:0.85rem; color:var(--text-dim); text-align:center; margin-bottom:1rem;'>Score breakdown by question</div>", unsafe_allow_html=True)
    for i, q in enumerate(CUQ_QUESTIONS):
        qid = q["id"]
        score = scores[qid]
        bar_color = "#3fb950" if score >= 4 else ("#e6a817" if score >= 3 else "#ff3333")
        polarity_mark = "+" if q["polarity"] == "positive" else "−"
        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:0.5rem; margin-bottom:0.3rem; font-size:0.78rem;">
            <span style="color:var(--text-dim); width:20px; text-align:right;">{i+1}.</span>
            <span style="flex:1; color:var(--text);">{q['text']}</span>
            <span style="color:{bar_color}; font-weight:600; min-width:20px; text-align:center;">{score}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Offer to go back or take post-assessment
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Back to Chat", use_container_width=True):
            st.session_state.survey_stage = "done"
            st.rerun()
    with col2:
        if st.session_state.get("post_survey") is None and st.session_state.interaction_count > 0:
            if st.button("Take Post-Assessment", use_container_width=True):
                st.session_state.survey_stage = "post"
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# Topic Suggestion Chips
# ═══════════════════════════════════════════════════════════════════════════════

def render_topic_chips():
    """Show clickable topic suggestion chips."""
    cols = st.columns(5)
    for i, topic in enumerate(TOPIC_SUGGESTIONS):
        col_idx = i % 5
        with cols[col_idx]:
            if st.button(topic, key=f"chip_{topic}", use_container_width=True):
                return topic
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# Session State
# ═══════════════════════════════════════════════════════════════════════════════

def init_state():
    if "participant_id" not in st.session_state:
        st.session_state.participant_id = str(uuid.uuid4())[:8]
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "", "msg_type": "welcome"}
        ]
    if "conversation_state" not in st.session_state:
        st.session_state.conversation_state = "idle"
    if "pending" not in st.session_state:
        st.session_state.pending = {}
    if "user_name" not in st.session_state:
        st.session_state.user_name = None
    if "pending_input" not in st.session_state:
        st.session_state.pending_input = None
    if "theme" not in st.session_state:
        st.session_state.theme = "dark"
    if "survey_stage" not in st.session_state:
        st.session_state.survey_stage = "pre"
    if "pre_survey" not in st.session_state:
        st.session_state.pre_survey = None
    if "post_survey" not in st.session_state:
        st.session_state.post_survey = None
    if "cuq_survey" not in st.session_state:
        st.session_state.cuq_survey = None
    if "interaction_count" not in st.session_state:
        st.session_state.interaction_count = 0
    if "show_chips" not in st.session_state:
        st.session_state.show_chips = False  # Hidden until name is given


def reset_chat():
    """Reset the conversation but keep participant ID and survey data."""
    st.session_state.messages = [
        {"role": "assistant", "content": "", "msg_type": "welcome"}
    ]
    st.session_state.conversation_state = "idle"
    st.session_state.pending = {}
    st.session_state.user_name = None
    st.session_state.pending_input = None
    st.session_state.show_chips = True
    log_event("chat_reset", {})


# ═══════════════════════════════════════════════════════════════════════════════
# Handlers
# ═══════════════════════════════════════════════════════════════════════════════

def _greet_by_name(name: str):
    greeting = get_time_greeting()
    if name == "friend":
        intro = f"{greeting}! I'll call you friend for now — just tell me your real name whenever you're ready.<br><br>"
    else:
        intro = f"{greeting}, <strong>{name}</strong>! Great to meet you.<br><br>"
    content = f"""{intro}
Here's how it works: give me <strong>any topic</strong> you're curious about,
and I'll share a perspective on it. Then we'll talk through what you think
and unpack how the information was presented.<br><br>
What would you like to explore?"""
    st.session_state.messages.append({
        "role": "assistant", "content": content, "msg_type": "chat_reply",
    })
    st.session_state.show_chips = True
    log_event("name_captured", {"name": name})


def handle_idle(client, user_input: str, user_name: str = "friend"):
    messages = st.session_state.messages

    # Name capture / re-extraction
    if not st.session_state.user_name:
        with st.spinner("Verita is typing..."):
            name = _rate_limited_call(extract_name, client, user_input)
        st.session_state.user_name = name
        _greet_by_name(name)
        return

    if st.session_state.user_name == "friend":
        with st.spinner("Verita is typing..."):
            extracted = _rate_limited_call(extract_name, client, user_input)
        if extracted != "friend":
            st.session_state.user_name = extracted
            content = f"""Ah, <strong>{extracted}</strong> — got it! I'll remember that.<br><br>
So, give me any topic you're curious about and I'll share a perspective
on it. Then we'll talk through what you think. What would you like to explore?"""
            st.session_state.messages.append({
                "role": "assistant", "content": content, "msg_type": "chat_reply",
            })
            st.session_state.show_chips = True
            log_event("name_updated", {"old": "friend", "new": extracted})
            return

    with st.spinner("Verita is typing..."):
        intent = _rate_limited_call(classify_intent, client, user_input)

    if intent in ("greeting", "chitchat"):
        # Detect if user is asking for suggestions
        suggest_words = ["suggest", "topic", "example", "what can i", "what should",
                         "what kind", "what type", "give me idea", "recommend"]
        if any(kw in user_input.lower() for kw in suggest_words):
            st.session_state.show_chips = True
        with st.chat_message("assistant"):
            reply = _stream_reply(_rate_limited_call(chat_reply_stream, client, user_input, user_name))
        messages.append({"role": "assistant", "content": reply, "msg_type": "chat_reply"})
        return

    # Topic — start pipeline
    topic = user_input
    st.session_state.show_chips = False
    st.session_state.pending = {"topic": topic}
    st.session_state.interaction_count += 1
    log_event("pipeline_start", {"topic": topic})

    # Phase 1: Stream narrative
    with st.chat_message("assistant"):
        show_avatar("conspiracy")
        narrative = _stream_text(_rate_limited_call(generate_conspiracy_stream, client, topic))
    messages.append({"role": "assistant", "content": narrative, "msg_type": "narrative"})
    st.session_state.pending["narrative"] = narrative

    # Feedback question
    with st.chat_message("assistant"):
        feedback_q = _stream_reply(_rate_limited_call(feedback_question_stream, client, topic))
    messages.append({"role": "assistant", "content": feedback_q, "msg_type": "feedback_question"})
    st.session_state.conversation_state = "awaiting_feedback"


def handle_feedback(client, user_input: str):
    messages = st.session_state.messages
    narrative = st.session_state.pending.get("narrative", "")
    topic = st.session_state.pending.get("topic", "")

    # Confusion check
    with st.spinner("Verita is typing..."):
        confused = _rate_limited_call(check_confusion, client, user_input)

    if confused == "confused":
        with st.chat_message("assistant"):
            clarification = _stream_reply(_rate_limited_call(clarification_stream, client, user_input, narrative))
        messages.append({"role": "assistant", "content": clarification, "msg_type": "chat_reply"})
        return

    # Phase 2 + 3
    with st.spinner("Verita is typing..."):
        techniques = _rate_limited_call(detect_techniques, client, narrative)
        enriched = []
        for t in techniques:
            tid = t.get("technique_id", "")
            meta = TECHNIQUE_META.get(tid, {})
            enriched.append({**t, **meta})
        deconstruction = {}
        if enriched:
            deconstruction = _rate_limited_call(deconstruct, client, narrative, enriched)

    explanations = deconstruction.get("explanations", {})
    trace = deconstruction.get("reasoning_trace", "")

    st.session_state.pending["enriched"] = enriched
    st.session_state.pending["explanations"] = explanations
    st.session_state.pending["trace"] = trace

    if enriched:
        # Reveal first — let the user react before dumping techniques
        reveal = (
            "Plot twist — that whole narrative was **100% AI-generated and "
            "completely fictional.** It was designed to sound plausible and "
            "convincing. What's your reaction to finding that out?"
        )
        with st.chat_message("assistant"):
            show_avatar("truth")
            _stream_reply(_chars(reveal))
        messages.append({
            "role": "assistant", "content": reveal, "msg_type": "chat_reply",
        })
        log_event("reveal_shown", {"technique_count": len(enriched)})
        st.session_state.conversation_state = "awaiting_reveal_reaction"
    else:
        # No techniques detected — reveal and go straight to reflection
        with st.chat_message("assistant"):
            st.markdown("""
            <div class="pm-analysis-intro">
                <strong>That narrative was entirely AI-generated and fictional.</strong>
                Interestingly, the standard manipulation techniques didn't register strongly
                in this one — but it was still designed to sound plausible. Let me ask you
                something instead:
            </div>
            """, unsafe_allow_html=True)
        messages.append({
            "role": "assistant", "content": "", "msg_type": "combined_analysis",
            "data": {}, "techniques": [],
        })
        log_event("analysis_complete", {"technique_count": 0})
        with st.chat_message("assistant"):
            reflection = _stream_reply(_rate_limited_call(reflection_stream, client, narrative, []))
        messages.append({"role": "assistant", "content": reflection, "msg_type": "reflection"})
        st.session_state.conversation_state = "awaiting_reflection"


def handle_reveal_reaction(client, user_input: str, user_name: str = "friend"):
    """User reacted to the reveal — acknowledge, then show the techniques."""
    messages = st.session_state.messages
    enriched = st.session_state.pending.get("enriched", [])
    explanations = st.session_state.pending.get("explanations", {})
    trace = st.session_state.pending.get("trace", "")
    labels_str = ", ".join(t.get("label", t.get("technique_id", "")) for t in enriched)

    # Brief acknowledgement of their reaction to the reveal
    with st.chat_message("assistant"):
        ack = _stream_reply(_rate_limited_call(
            contextual_acknowledge_stream, client, user_input, labels_str, user_name,
        ))
    messages.append({"role": "assistant", "content": ack, "msg_type": "acknowledgement"})

    # Now show the techniques
    with st.chat_message("assistant"):
        show_avatar("truth")
        render_combined_analysis(enriched, explanations, trace)
    messages.append({
        "role": "assistant", "content": "", "msg_type": "combined_analysis",
        "data": {"explanations": explanations, "reasoning_trace": trace},
        "techniques": enriched,
    })
    log_event("analysis_complete", {"technique_count": len(enriched)})
    st.session_state.conversation_state = "awaiting_technique_reaction"


def handle_technique_reaction(client, user_input: str, user_name: str = "friend"):
    """User reacted to the techniques — acknowledge, then ask the reflection question."""
    messages = st.session_state.messages
    enriched = st.session_state.pending.get("enriched", [])
    narrative = st.session_state.pending.get("narrative", "")
    labels_str = ", ".join(t.get("label", t.get("technique_id", "")) for t in enriched)

    # Brief acknowledgement of their reaction
    with st.chat_message("assistant"):
        ack = _stream_reply(_rate_limited_call(
            contextual_acknowledge_stream, client, user_input, labels_str, user_name,
        ))
    messages.append({"role": "assistant", "content": ack, "msg_type": "acknowledgement"})

    # Reflection question
    with st.chat_message("assistant"):
        labels = [t.get("technique_id", "") for t in enriched]
        reflection = _stream_reply(_rate_limited_call(reflection_stream, client, narrative, labels))
    messages.append({"role": "assistant", "content": reflection, "msg_type": "reflection"})
    st.session_state.conversation_state = "awaiting_reflection"


def handle_reflection(client, user_input: str, user_name: str = "friend"):
    messages = st.session_state.messages
    enriched = st.session_state.pending.get("enriched", [])
    narrative = st.session_state.pending.get("narrative", "")
    topic = st.session_state.pending.get("topic", "")
    labels_str = ", ".join(t.get("label", t.get("technique_id", "")) for t in enriched)

    # Acknowledgement
    with st.chat_message("assistant"):
        ack = _stream_reply(_rate_limited_call(
            contextual_acknowledge_stream, client, user_input, labels_str, user_name,
        ))
    messages.append({"role": "assistant", "content": ack, "msg_type": "acknowledgement"})

    # Reality check
    with st.chat_message("assistant"):
        reality = _stream_reply(_rate_limited_call(reality_check_stream, client, topic, narrative))
    messages.append({"role": "assistant", "content": reality, "msg_type": "reality_check"})
    log_event("pipeline_complete", {"topic": topic})

    st.session_state.conversation_state = "discussing"


def handle_discussing(client, user_input: str, user_name: str = "friend"):
    messages = st.session_state.messages

    # First, check if the user is introducing a brand new topic
    with st.spinner("Verita is typing..."):
        intent = _rate_limited_call(classify_intent, client, user_input)

    if intent == "topic":
        st.session_state.conversation_state = "idle"
        st.session_state.pending = {}
        st.session_state.pending_input = user_input
        return

    pending = st.session_state.pending
    topic = pending.get("topic", "")
    enriched = pending.get("enriched", [])
    explanations = pending.get("explanations", {})
    techniques_summary = _build_techniques_summary(enriched, explanations)

    with st.chat_message("assistant"):
        reply = "".join(_rate_limited_call(
            discuss_reply_stream, client, user_input, topic, techniques_summary, user_name,
        ))
        is_new_topic = "[NEW_TOPIC]" in reply
        clean = reply.replace("[NEW_TOPIC]", "").strip()
        def _chars(text):
            for c in text:
                yield c
        _stream_reply(_chars(clean))

        if is_new_topic:
            messages.append({"role": "assistant", "content": clean, "msg_type": "chat_reply"})
            st.session_state.conversation_state = "idle"
            st.session_state.pending = {}
        else:
            messages.append({"role": "assistant", "content": clean, "msg_type": "chat_reply"})


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════════

def build_sidebar():
    with st.sidebar:
        st.markdown("## 🔍 Verita")
        st.markdown("*Propaganda Mirror*")
        st.markdown("---")

        # Participant ID
        pid = st.session_state.participant_id
        st.markdown(f"**Participant:** `{pid}`")
        st.caption("Anonymous — for research logging only.")

        # Interaction count
        count = st.session_state.interaction_count
        st.markdown(f"**Analyses completed:** {count}")

        st.markdown("---")

        # Theme toggle
        current_theme = st.session_state.theme
        new_theme = "light" if current_theme == "dark" else "dark"
        theme_label = "☀️ Light mode" if current_theme == "dark" else "🌙 Dark mode"
        if st.button(theme_label, use_container_width=True):
            st.session_state.theme = new_theme
            st.rerun()

        # Reset chat
        if st.button("🔄 New Session", use_container_width=True):
            reset_chat()
            st.rerun()

        # Post-survey trigger (only available after at least one analysis)
        if count > 0 and st.session_state.survey_stage == "chatting":
            if st.button("📋 Take Post-Assessment", use_container_width=True):
                st.session_state.survey_stage = "post"
                st.rerun()

        if st.session_state.survey_stage == "done":
            if st.button("📊 View Your Results", use_container_width=True):
                st.session_state.survey_stage = "results"
                st.rerun()

        # CUQ trigger (available after at least one analysis)
        if count > 0 and st.session_state.survey_stage in ("chatting", "done", "results"):
            cuq_done = st.session_state.get("cuq_survey") is not None
            if cuq_done:
                if st.button("📋 View CUQ Results", use_container_width=True):
                    st.session_state.survey_stage = "cuq_results"
                    st.rerun()
            else:
                if st.button("📋 Evaluate Chatbot (CUQ)", use_container_width=True):
                    st.session_state.survey_stage = "cuq"
                    st.rerun()

        st.markdown("---")

        # ── Admin Section (password-protected downloads) ──
        admin_pw = os.environ.get("ADMIN_PASSWORD", "")
        if not admin_pw:
            try:
                admin_pw = st.secrets.get("ADMIN_PASSWORD", "")
            except Exception:
                pass

        with st.expander("🔑 Admin"):
            pw_input = st.text_input(
                "Admin password", type="password",
                key="admin_pw_input", placeholder="Enter password to access data downloads",
            )
            is_admin = admin_pw and pw_input == admin_pw

            if is_admin:
                st.success("Authenticated ✓")
                st.caption("Download participant data below:")

                # CUQ stats
                cuq_csv = get_cuq_csv_download()
                if cuq_csv:
                    cuq_rows = max(0, cuq_csv.count('\n') - 1)
                    st.markdown(f"**CUQ participants:** {cuq_rows}")
                    st.download_button(
                        label="📊 Download CUQ Results (CSV)",
                        data=cuq_csv,
                        file_name="cuq_results.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                else:
                    st.caption("No CUQ data yet.")

                # Conversation log
                log_data = get_log_download()
                if log_data:
                    st.download_button(
                        label="📥 Download Conversation Log (JSONL)",
                        data=log_data,
                        file_name="conversation_log.jsonl",
                        mime="application/x-ndjson",
                        use_container_width=True,
                    )
            elif pw_input:
                st.error("Incorrect password")

        # Auto-save status (shown to admin only, but indicate logging is active)
        log_exists = os.path.exists(LOG_FILE)
        if log_exists:
            line_count = sum(1 for _ in open(LOG_FILE, "r", encoding="utf-8"))
        else:
            line_count = 0

        st.markdown("---")
        st.markdown("""
        <div style="font-size:0.62rem; color:var(--text-dim); text-align:center;
                    letter-spacing:0.06em; line-height:1.5;">
            FOR EDUCATIONAL AND<br>RESEARCH USE ONLY
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Main App
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    init_state()
    inject_styles()
    build_sidebar()

    # ── Header ──
    st.markdown("""
    <div class="pm-chat-header">
        <div class="pm-chat-title">🔍 VERITA</div>
        <div style="font-family:'Share Tech Mono',monospace; font-size:0.6rem;
                    color:var(--text-dim); letter-spacing:0.15em;
                    text-transform:uppercase; margin-top:0.2rem;">
            Propaganda Mirror
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── API client ──
    try:
        client = get_client()
    except RuntimeError as e:
        with st.chat_message("assistant"):
            render_error_msg(str(e))
        st.stop()

    # ── Survey gate ──
    if st.session_state.survey_stage == "pre":
        render_pre_survey()
        return

    if st.session_state.survey_stage == "post":
        render_post_survey()
        return

    if st.session_state.survey_stage == "results":
        render_survey_results()
        return

    if st.session_state.survey_stage == "cuq":
        render_cuq()
        return

    if st.session_state.survey_stage == "cuq_results":
        render_cuq_results()
        return

    # ── Chat mode ──
    # Display chat history
    for msg in st.session_state.messages:
        if msg["role"] == "assistant":
            emo = AVATAR_FOR_MSGTYPE.get(msg.get("msg_type", "chat_reply"), "listening")
        else:
            emo = None
        with st.chat_message(msg["role"]):
            if emo:
                show_avatar(emo)
            render_message(msg)

    # Topic suggestion chips (at start + when user asks for suggestions)
    if (st.session_state.show_chips
            and st.session_state.conversation_state == "idle"
            and not st.session_state.get("pending_input")):
        st.markdown('<div style="margin-top:0.5rem;"></div>', unsafe_allow_html=True)
        chip_topic = render_topic_chips()
        if chip_topic:
            st.session_state.messages.append({"role": "user", "content": chip_topic})
            st.session_state.pending_input = chip_topic
            st.rerun()

    # Cancel button — visible when a pipeline is in progress
    state = st.session_state.conversation_state
    if state != "idle":
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("✕ Cancel / New Topic", key="cancel_pipeline", use_container_width=True):
                st.session_state.conversation_state = "idle"
                st.session_state.pending = {}
                st.session_state.show_chips = True
                st.session_state.pending_input = None
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "Alright, let's switch gears. What topic would you like to explore?",
                    "msg_type": "chat_reply",
                })
                log_event("pipeline_cancelled", {"previous_state": state})
                st.rerun()

    # Chat input
    placeholders = {
        "idle": "Type a topic to explore...",
        "awaiting_feedback": "Be honest — did any part of that feel believable?",
        "awaiting_reveal_reaction": "How do you feel about finding out it was all fabricated?",
        "awaiting_technique_reaction": "Which technique caught you off guard the most?",
        "awaiting_reflection": "Share your thoughts on the reflection question...",
        "discussing": "Ask me anything — dig deeper, or try a new topic...",
    }
    prompt = st.chat_input(placeholders.get(state, "Type a message..."))

    if prompt and prompt.strip():
        st.session_state.messages.append({"role": "user", "content": prompt.strip()})
        st.session_state.pending_input = prompt.strip()
        st.rerun()

    # Process pending input
    if st.session_state.get("pending_input"):
        user_input = st.session_state.pending_input
        st.session_state.pending_input = None
        user_name = st.session_state.user_name or "friend"

        log_event("user_message", {"content": user_input, "state": state})

        try:
            if state == "idle":
                handle_idle(client, user_input, user_name)
            elif state == "awaiting_feedback":
                handle_feedback(client, user_input)
            elif state == "awaiting_reveal_reaction":
                handle_reveal_reaction(client, user_input, user_name)
            elif state == "awaiting_technique_reaction":
                handle_technique_reaction(client, user_input, user_name)
            elif state == "awaiting_reflection":
                handle_reflection(client, user_input, user_name)
            elif state == "discussing":
                handle_discussing(client, user_input, user_name)
        except Exception as e:
            msg = str(e)
            with st.chat_message("assistant"):
                render_error_msg(msg)
            st.session_state.messages.append({
                "role": "assistant", "content": msg, "msg_type": "error",
            })
            log_event("error", {"error": msg})
            st.session_state.conversation_state = "idle"
            st.session_state.pending = {}

        st.rerun()


if __name__ == "__main__":
    main()
