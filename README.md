# Verita: Propaganda Mirror

An interactive LLM chatbot that teaches people to recognise persuasion and misinformation by letting them experience it first.

The user picks a topic and Verita writes a short, persuasive (and entirely fictional) narrative about it. The user says how believable it felt, then Verita reveals that it was fabricated, shows which persuasion techniques were used, and asks a reflective question. Short pre- and post-surveys measure whether the user's confidence in spotting misinformation changes.

## Features

- **4-stage LLM pipeline:** narrative generator → persuasion-technique detector (JSON with confidence scores) → deconstructor (explains each technique) → reflection question
- **7-technique taxonomy:** fear appeal, false authority, secrecy framing, pattern illusion, emotional framing, us-vs-them, confirmation bias
- **Conversation state machine** with real turn-taking (narrative → feedback → reveal → techniques → reflection → open discussion)
- **Intent classification** to tell small talk from new topics, plus name extraction and confusion detection
- **Streaming responses**, topic suggestion chips, dark/light theme, mobile layout
- **Research logging:** anonymous participant IDs, pre/post Likert surveys and JSON-lines interaction logs
- **Docker** image ready for deployment

## Architecture

```
app.py        Streamlit chat UI, state machine, surveys, logging
pipeline.py   LLM client and all pipeline calls (streaming and non-streaming)
prompts.py    System and user prompt templates for every stage
```

## Run it

```bash
pip install -r requirements.txt
```

Set the API credentials as environment variables (or in `.streamlit/secrets.toml`, which is git-ignored):

```bash
export ANTHROPIC_BASE_URL="<api endpoint>"
export ANTHROPIC_AUTH_TOKEN="<your-api-key>"
export ANTHROPIC_MODEL="<model name>"
streamlit run app.py
```

Or with Docker:

```bash
docker build -t verita .
docker run -p 7860:7860 -e ANTHROPIC_AUTH_TOKEN=<your-api-key> verita
```

## Tech
Python · Streamlit · Anthropic SDK · prompt engineering · Docker
