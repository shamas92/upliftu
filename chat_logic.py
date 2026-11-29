"""Core retrieval + LLM logic for UpliftU (Streamlit version).

Refactored from the original Flask app (``app.py`` in the initial commit).
The pipeline is unchanged:

1. The EmpatheticDialogues dataset is loaded from the Hugging Face Hub and
   every training context is encoded with SentenceTransformer
   ``all-MiniLM-L6-v2``.
2. A user message is matched against those embeddings by cosine
   similarity (threshold 0.5).
3. The matched dataset response, the matched situation, and the last 10
   messages of history go to Groq's ``llama3-8b-8192`` with an empathetic
   system prompt, which writes the final reply. When nothing matches, the
   LLM answers directly.

Deliberate changes vs. the original Flask app:

* The dataset's ``context`` column holds one of 32 emotion labels
  (``afraid`` … ``trusting``) — the situation text lives in ``prompt``.
  So the value the original stored as ``emotions = [entry['context']]``
  genuinely *is* an emotion label. The rebuild keeps that and names it
  ``emotion_label`` throughout, and the UI shows the detected emotion.
* The per-request ``google.com`` connectivity ping is gone.
* Flask server-side sessions are replaced by Streamlit session state; the
  history is a plain list passed in by the caller (still capped at the
  last 10 messages).
* Duplicate contexts are encoded once. The original encoded every dataset
  row, but rows repeat the same 32 emotion labels, and duplicates share
  an embedding — so the argmax over unique labels returns exactly the
  same best score and the same first matching row. This only makes
  startup faster (32 encodings instead of ~76,000).
* ``format_response`` no longer strips ``**``: Streamlit renders Markdown,
  so bold is kept. It only trims whitespace now.
"""

from __future__ import annotations

import os

import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, util

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama3-8b-8192"
RETRIEVAL_THRESHOLD = 0.5
HISTORY_LIMIT = 10

SYSTEM_PROMPT = (
    "You are UpliftU, an empathetic support chatbot. "
    "Your goal is to provide encouraging, emotionally intelligent, and helpful responses. "
    "Feel free to validate the user's feelings, share understanding, and offer supportive thoughts. "
    "When appropriate, refer back to previous messages to maintain conversation continuity. "
    "Incorporate the provided emotion and context, but always tailor your final answer "
    "to the user's specific situation and words."
)

# The 30 motivational quotes from the original single-page UI, unchanged.
QUOTES = [
    "You are capable of amazing things.",
    "Embrace the journey, not just the destination.",
    "Your potential is limitless.",
    "Kindness makes you the most beautiful.",
    "The best is yet to come.",
    "You are worthy of happiness.",
    "Every moment is a fresh start.",
    "Find joy in the little things.",
    "Your mistakes don't define you.",
    "You have the power to create your own happiness.",
    "Sending you strength and positive vibes.",
    "You are a shining light in this world.",
    "May your day be filled with blessings and joy.",
    "Believe in yourself and all that you are.",
    "You are stronger than you think.",
    "Every day is a second chance.",
    "You are loved more than you know.",
    "Keep pushing, keep dreaming, and stay hopeful.",
    "Have faith in yourself and your journey.",
    "Your story is still being written.",
    "You are not alone on this path.",
    "Every step you take is a step forward.",
    "Believe in the power of your dreams.",
    "Trust the timing of your life.",
    "You are braver than you believe.",
    "The future holds wonderful possibilities.",
    "You are a gift to the world.",
    "Spread love wherever you go.",
    "Never underestimate your strength.",
    "Embrace the beauty of imperfection.",
]

# The five quick-reply actions from the original UI, unchanged.
QUICK_ACTIONS = [
    "Cheer me up",
    "Offer some advice",
    "What can I do next",
    "Help me stay positive",
    "Give me some motivation",
]


def preprocess_text(text: str) -> str:
    """Undo the EmpatheticDialogues placeholder tokens (as in the original)."""
    text = (
        text.replace("_comma_", ",")
        .replace("_period_", ".")
        .replace("_exclamation_", "!")
        .replace("_question_", "?")
        .replace("_quotation_", '"')
        .replace("_apostrophe_", "'")
    )
    return text.strip()


def load_retrieval_index():
    """Load the dataset, encode the unique contexts, return the index.

    Returns ``(model, embeddings, emotion_labels, responses, first_row)``
    where ``first_row[i]`` is the dataset row of the i-th emotion label,
    so the retrieved reply is the one the original code would have picked.
    Heavy (downloads the dataset + the ~90 MB model on first run), so the
    caller should cache it with ``@st.cache_resource``.

    The dataset is script-based, so ``datasets>=4`` refuses
    ``load_dataset("empathetic_dialogues")`` — and the Hub's URI parser
    rejects the namespace-less id for remote files. The Hub auto-converts
    the dataset to Parquet on its ``refs/convert/parquet`` branch, so the
    file is downloaded directly and loaded locally: same train split
    (76,673 rows), same columns.
    """
    from huggingface_hub import hf_hub_download

    parquet_path = hf_hub_download(
        repo_id="empathetic_dialogues",
        repo_type="dataset",
        filename="default/train/0000.parquet",
        revision="refs/convert/parquet",
    )
    rows = load_dataset("parquet", data_files=parquet_path)["train"]

    # The dataset's `context` column holds one of 32 emotion labels
    # (afraid … trusting); the situation text lives in `prompt`.
    emotion_labels = [preprocess_text(c) for c in rows["context"]]
    responses = [preprocess_text(u) for u in rows["utterance"]]

    unique_labels: list[str] = []
    first_row: list[int] = []
    seen: dict[str, int] = {}
    for i, label in enumerate(emotion_labels):
        if label not in seen:
            seen[label] = len(unique_labels)
            unique_labels.append(label)
            first_row.append(i)

    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(unique_labels, convert_to_tensor=True)
    return model, embeddings, unique_labels, responses, first_row


def find_best_match(model, embeddings, emotion_labels, responses, first_row,
                    user_input: str, threshold: float = RETRIEVAL_THRESHOLD):
    """Return ``(retrieved_response, emotion_label, score)``.

    The user message is matched against the 32 emotion-label embeddings;
    ``retrieved_response`` is the opening utterance of the first
    conversation tagged with the best-matching emotion. Both values are
    ``None`` when the best cosine similarity is below ``threshold`` —
    exactly as the original ``find_best_match`` behaved.
    """
    input_embedding = model.encode(user_input, convert_to_tensor=True)
    cosine_scores = util.pytorch_cos_sim(input_embedding, embeddings)
    best_score, best_idx = torch.max(cosine_scores, dim=1)
    best_score = best_score.item()

    if best_score < threshold:
        return None, None, best_score
    idx = best_idx.item()
    return responses[first_row[idx]], emotion_labels[idx], best_score


def get_groq_client():
    """Return a Groq client, or ``None`` when no key is configured.

    Reads ``GROQ_API_KEY`` from Streamlit secrets first, then from the
    environment. Never raises when the key is missing — the app renders
    without it and offers a retrieval-only fallback.
    """
    key = None
    try:
        import streamlit as st

        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None
    if not key:
        key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    from groq import Groq

    return Groq(api_key=key)


def conversation_context(history: list[dict]) -> str:
    """Render the last messages as 'Recent conversation:' text (as original)."""
    if not history:
        return ""
    context = "Recent conversation:\n"
    for msg in history[-HISTORY_LIMIT:]:
        speaker = "User" if msg["role"] == "user" else "Assistant"
        context += f"{speaker}: {msg['content']}\n"
    return context


def refine_with_groq(client, user_input: str, retrieved_response, emotion_label,
                     history: list[dict]) -> str:
    """Ask Groq's Llama 3 for a warm, empathetic reply (same prompt as original)."""
    system_prompt = SYSTEM_PROMPT
    context = conversation_context(history)
    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"{context}\n"
                    f"User's current message: '{user_input}'\n"
                    f"Detected emotion: '{emotion_label}'\n"
                    f"Retrieved response: '{retrieved_response}'\n\n"
                    "Please provide a warm, empathetic response that maintains conversation continuity."
                ),
            },
        ]
        chat_completion = client.chat.completions.create(
            messages=messages,
            model=GROQ_MODEL,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:  # noqa: BLE001 - surfaced to the user like the original
        return f"Error refining response: {str(e)}"


def format_response(content: str) -> str:
    """Light cleanup of a reply. Streamlit renders Markdown, so bold stays."""
    return content.strip()


def generate_reply(client, index, user_input: str, history: list[dict]):
    """One full turn of the pipeline. Returns ``(reply, match_info)``.

    ``match_info`` is ``{"similarity": float, "matched": bool,
    "emotion": str | None}`` for the UI. With no Groq key, falls back to
    the retrieved dataset response when one matches, and says so honestly
    instead of pretending the LLM replied.
    """
    model, embeddings, emotion_labels, responses, first_row = index
    retrieved, emotion_label, score = find_best_match(
        model, embeddings, emotion_labels, responses, first_row, user_input
    )
    matched = retrieved is not None
    match_info = {"similarity": round(score, 2), "matched": matched, "emotion": emotion_label}

    if client is None:
        if matched:
            return (
                "Here's something someone said in a past conversation where "
                f"they felt {emotion_label} — I'm running without an AI key "
                "right now, so this is a retrieved reply, not a fresh one:\n\n"
                f"{retrieved}",
                match_info,
            )
        return (
            "I'd like to answer that properly, but I'm running without a Groq "
            "API key, so I can't write a fresh reply right now. If you tell me "
            "a bit more about how you're feeling, I can look for a similar "
            "conversation from the ones I've learned from.",
            match_info,
        )

    if not matched:
        final_response = refine_with_groq(client, user_input, "", "neutral", history)
    else:
        refined = refine_with_groq(client, user_input, retrieved, emotion_label, history)
        if "Error refining response" in refined:
            final_response = (
                "I'm here to help. Here's something I found for you:\n\n" + retrieved
            )
        else:
            final_response = refined
    return format_response(final_response), match_info
