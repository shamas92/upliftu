# UpliftU — Emotional and Motivational Support Chatbot

[![CI](https://github.com/shamas92/upliftu/actions/workflows/ci.yml/badge.svg)](https://github.com/shamas92/upliftu/actions/workflows/ci.yml)

An empathetic support chatbot built as a HITEC University 7th-semester NLP
course project (2024). It listens to what you share, finds a similar past
conversation, and lets an AI write a warm, supportive reply.

![UpliftU chat interface](docs/images/upliftu-chat.jpg)

## How it works

Hybrid retrieval + LLM, in three steps:

1. **Retrieve** — your message is matched against the EmpatheticDialogues
   dataset (Hugging Face Hub) with a SentenceTransformer
   (`all-MiniLM-L6-v2`). The closest match wins when its cosine similarity
   is at least 0.5.
2. **Refine** — the matched reply, the matched situation, and the last 10
   messages of history go to Groq's `llama3-8b-8192`, which writes the
   final empathetic reply with the system prompt "You are UpliftU, an
   empathetic support chatbot…". With no match above the threshold, the
   LLM answers directly.
3. **Chat** — the UI is a Streamlit app (`app.py`): chat bubbles, a
   rotating motivational quote, and quick-reply chips
   ("Cheer me up", "Offer some advice", …). History lives in
   `st.session_state`.

## Stack

- Python 3.12, Streamlit (UI)
- Hugging Face: `datasets` (EmpatheticDialogues), `sentence-transformers`
  (`all-MiniLM-L6-v2`), `torch` (CPU)
- Groq API (`llama3-8b-8192`) for the final reply
- `evaluation.py`: retrieval evaluation (word-overlap accuracy + BERTScore)
  against the local `empatheticdialogues/train.csv`

## Run locally

```bash
git clone https://github.com/shamas92/upliftu.git
cd upliftu
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The app needs a Groq API key for AI-written replies. Get one at
https://console.groq.com/keys, then either:

```bash
export GROQ_API_KEY="your-key-here"
streamlit run app.py
```

or copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml`
and fill it in (that file is gitignored — never commit a real key).

**Without a key the app still runs**: it answers from retrieved
conversations only and says so on screen.

On first run the app downloads the EmpatheticDialogues dataset and the
`all-MiniLM-L6-v2` model (~90 MB) from the Hugging Face Hub, so the first
message takes a while; the model is cached after that.

## Deploy to Streamlit Community Cloud

1. Use this public GitHub repository: `shamas92/upliftu`.
2. Go to https://share.streamlit.io → **Create app** (sign in with GitHub).
3. Pick repository `shamas92/upliftu`, branch `main`, main file path
   `app.py`. Leave the Python version at 3.12.
4. Before deploying, open **Advanced settings → Secrets** and add:
   `GROQ_API_KEY = "your-key-here"` (use a freshly rotated key — see
   below). Then **Deploy**.
5. The first load takes a few minutes (model + dataset download), then the
   app is live at `https://<your-app>.streamlit.app`.

> **Rotate the old Groq key first.** The key that shipped in the original
> upload sat in a link-shared Google Drive file, so treat it as exposed:
> delete it in the Groq console (https://console.groq.com/keys) and create
> a new one for the deployment. Never commit a key to the repo.

## Evaluation

```bash
python evaluation.py
```

Scores the retrieval on the first 10,000 rows of the local training split
(word-overlap accuracy + BERTScore precision/recall/F1). It is slow by
design — BERTScore runs per pair inside the loop — and prints the numbers
to stdout.

## Project history

- **2024** — original Flask version (`app.py` + `templates/index.html`),
  built for the HITEC NLP course. Preserved in the initial commit.
- **2026-11-30** — rebuilt as a Streamlit app (same retrieval + Groq
  pipeline): `app.py` is now the Streamlit entry point, the pipeline lives
  in `chat_logic.py`. Changes vs. the original: the dataset's `context`
  column holds one of 32 emotion labels, so the matched value is shown as
  the detected emotion; the per-request google.com ping is gone; Flask
  sessions became Streamlit session state; duplicate contexts are encoded
  once (same best match, faster startup — 32 encodings instead of
  ~76,000); `evaluation.py` uses a relative path instead of a hardcoded
  Windows path; the dataset now loads from the Hub's auto-converted
  Parquet file, since `datasets>=4` refuses the script-based dataset.

## Paper

“Emotional and Motivational Support Chatbot: UpliftU – A Hybrid Retrieval
and LLM-Based Approach to Empathetic Dialogue” — Shamas Ur Rehman,
Laiba Ehsan, Malik Talha Tariq, HITEC University Taxila (2024). Full text
(PDF + .docx) and the course presentation are in `docs/`.

## Notes

- UpliftU is a course project, not a therapist. The app says so in its
  sidebar.
- The local `empatheticdialogues/` CSVs are the dataset splits used by
  `evaluation.py`; the app itself loads the dataset from the Hugging Face
  Hub at startup.
