"""UpliftU — empathetic support chatbot, Streamlit version.

Rebuild of the original Flask app (preserved in the initial commit) as a
Streamlit chat app. The pipeline is unchanged — EmpatheticDialogues
retrieval with SentenceTransformer all-MiniLM-L6-v2 (cosine similarity,
threshold 0.5), then Groq llama3-8b-8192 writes the reply. See
``chat_logic.py`` for the pipeline and for what changed vs. the original.

Run locally:  ``streamlit run app.py``  (needs ``GROQ_API_KEY`` set in the
environment, or in ``.streamlit/secrets.toml``, for AI-written replies;
without it the app still runs and answers from retrieved conversations).
"""

from __future__ import annotations

import random
from datetime import datetime

import streamlit as st

from chat_logic import QUICK_ACTIONS, QUOTES, generate_reply, get_groq_client, load_retrieval_index

st.set_page_config(
    page_title="UpliftU — Empathetic Support Chatbot",
    page_icon="💛",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------- theme ---
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Emilys+Candy&display=swap');
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.app-header {text-align: center; margin-bottom: 0.25rem;}
.app-header h1 {
    font-family: 'Emilys Candy', cursive;
    font-size: 2.6rem; letter-spacing: 2px; margin-bottom: 0;
}
.app-header p {color: #6b6259; margin-top: 0.1rem;}
.quote-banner {
    background: linear-gradient(130deg, #53316a, #933f69, #c46258, #ff8c00);
    color: white; border-radius: 14px; padding: 14px 18px;
    text-align: center; font-style: italic; font-size: 1.05rem;
    margin: 0.75rem 0 1.25rem 0;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
}
.stChatMessage {border-radius: 16px;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_index():
    """Load dataset + embeddings once per session (see chat_logic)."""
    return load_retrieval_index()


def now() -> str:
    return datetime.now().strftime("%H:%M")


# ------------------------------------------------------- session state ----
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Welcome to UpliftU! How can I assist you today?",
            "time": now(),
            "match": None,
        }
    ]
if "quote" not in st.session_state:
    # One quote per session, so it doesn't change on every rerun.
    st.session_state.quote = random.choice(QUOTES)

client = get_groq_client()

# ------------------------------------------------------------ sidebar -----
with st.sidebar:
    st.header("About UpliftU")
    st.write(
        "UpliftU is an empathetic support chatbot built as a HITEC University "
        "7th-semester NLP course project (2024). It listens, finds a similar "
        "past conversation, and lets an AI write a warm, supportive reply."
    )
    st.subheader("How it works")
    st.write(
        "1. Your message is matched against the EmpatheticDialogues dataset "
        "with a SentenceTransformer (all-MiniLM-L6-v2).\n"
        "2. The closest match (cosine similarity ≥ 0.5) and the last 10 "
        "messages go to Groq's Llama 3, which writes the reply.\n"
        "3. With no match, the AI answers directly."
    )
    st.subheader("AI replies")
    if client is None:
        st.warning(
            "No Groq API key is set, so replies come from retrieved "
            "conversations only. Add `GROQ_API_KEY` as a Streamlit secret "
            "to enable AI-written replies."
        )
    else:
        st.success("Groq key configured — AI-written replies are on.")
    if st.button("Start a new conversation", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Welcome to UpliftU! How can I assist you today?",
                "time": now(),
                "match": None,
            }
        ]
        st.rerun()
    st.divider()
    st.caption(
        "Paper: “Emotional and Motivational Support Chatbot: UpliftU – A "
        "Hybrid Retrieval and LLM-Based Approach to Empathetic Dialogue”, "
        "Shamas Ur Rehman, Laiba Ehsan, Malik Talha Tariq, HITEC University "
        "Taxila (2024). Full text in the repo under docs/."
    )
    st.caption(
        "UpliftU is a course project, not a therapist. If you're struggling, "
        "please talk to someone you trust or a professional."
    )
    st.caption("Source: https://github.com/shamas92/upliftu")


# -------------------------------------------------------------- header ----
st.markdown(
    '<div class="app-header"><h1>💛 UpliftU</h1>'
    "<p>An empathetic support chatbot — here to listen.</p></div>",
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="quote-banner">“{st.session_state.quote}”</div>',
    unsafe_allow_html=True,
)

if client is None:
    st.info(
        "Running without a Groq API key — replies come from similar past "
        "conversations. Add `GROQ_API_KEY` as a Streamlit secret for "
        "AI-written replies."
    )


# ------------------------------------------------------ message helpers ---
def render_message(msg: dict) -> None:
    avatar = "💛" if msg["role"] == "assistant" else None
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        parts = [msg.get("time", "")]
        match = msg.get("match")
        if match and match.get("matched"):
            parts.append(f"detected emotion: {match['emotion']} · similarity {match['similarity']}")
        st.caption("  ·  ".join(p for p in parts if p))


def handle_user_message(text: str) -> None:
    """Append the user message, generate a reply, rerun."""
    st.session_state.messages.append({"role": "user", "content": text, "time": now()})
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant", avatar="💛"):
        with st.spinner("Wait… I got you!"):
            try:
                index = get_index()
            except Exception as e:  # noqa: BLE001 - shown to the user
                st.error(
                    "I couldn't load the conversation model and dataset. "
                    "Please check the internet connection and reload the page. "
                    f"({e})"
                )
                return
            reply, match_info = generate_reply(client, index, text, st.session_state.messages)
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "time": now(), "match": match_info}
    )
    st.rerun()


# ------------------------------------------------------------- history ----
for msg in st.session_state.messages:
    render_message(msg)

# --------------------------------------------------------- quick replies --
# A fresh widget key per message count, so the chips reset after each reply.
if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
    if hasattr(st, "pills"):
        choice = st.pills(
            "Quick replies",
            QUICK_ACTIONS,
            selection_mode="single",
            label_visibility="collapsed",
            key=f"quick-{len(st.session_state.messages)}",
        )
        if choice:
            handle_user_message(choice)
    else:  # fallback for older Streamlit versions
        cols = st.columns(len(QUICK_ACTIONS))
        for col, action in zip(cols, QUICK_ACTIONS):
            if col.button(action, key=f"quick-{len(st.session_state.messages)}-{action}"):
                handle_user_message(action)

# ------------------------------------------------------------ chat input --
prompt = st.chat_input("I'm here to listen! Type anything you want to share.")
if prompt:
    handle_user_message(prompt)
