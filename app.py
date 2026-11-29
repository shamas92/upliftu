import os
from flask import Flask, render_template, request, jsonify, session
from dotenv import load_dotenv
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, util
import torch
import re
import requests
from groq import Groq

# Load environment variables
load_dotenv()

api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY is not set in the environment variables.")

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Required for session management

# Initialize Groq API client
client = Groq(api_key=api_key)

# Load dataset
dataset = load_dataset("empathetic_dialogues", trust_remote_code=True)

# --- Preprocessing Function ---
def preprocess_text(text):
    text = (text.replace("_comma_", ",")
                .replace("_period_", ".")
                .replace("_exclamation_", "!")
                .replace("_question_", "?")
                .replace("_quotation_", '"')
                .replace("_apostrophe_", "'"))
    return text.strip()

# Extract fields from the dataset
contexts = [preprocess_text(entry['context']) for entry in dataset['train']]
responses = [preprocess_text(entry['utterance']) for entry in dataset['train']]
emotions = [entry['context'] for entry in dataset['train']]  # Rough "emotion" label

# Load the sentence-transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')
context_embeddings = model.encode(contexts, convert_to_tensor=True)

def check_internet_connection():
    try:
        requests.get("https://www.google.com", timeout=5)
        return True
    except requests.ConnectionError:
        return False

def get_session_history():
    if 'chat_history' not in session:
        session['chat_history'] = []
    return session['chat_history']

def add_to_history(role, content):
    history = get_session_history()
    history.append({'role': role, 'content': content})
    # Keep only last 10 messages for context
    session['chat_history'] = history[-10:]

def get_conversation_context():
    history = get_session_history()
    if not history:
        return ""
    context = "Recent conversation:\n"
    for msg in history:
        speaker = "User" if msg['role'] == 'user' else "Assistant"
        context += f"{speaker}: {msg['content']}\n"
    return context

# --- Similarity-based retrieval with threshold ---
def find_best_match(user_input, threshold=0.5):
    """
    Returns (retrieved_response, emotion_label) if similarity is above threshold,
    otherwise returns (None, None).
    """
    input_embedding = model.encode(user_input, convert_to_tensor=True)
    cosine_scores = util.pytorch_cos_sim(input_embedding, context_embeddings)
    best_match_score, best_match_idx = torch.max(cosine_scores, dim=1)

    # Convert tensor to a Python float
    best_match_score = best_match_score.item()

    if best_match_score < threshold:
        # Skip dataset retrieval for low-similarity inputs
        return None, None
    else:
        return responses[best_match_idx], emotions[best_match_idx]

# --- Groq refinement ---
def refine_with_groq(user_input, retrieved_response, emotion_label):
    system_prompt = (
        "You are UpliftU, an empathetic support chatbot. "
        "Your goal is to provide encouraging, emotionally intelligent, and helpful responses. "
        "Feel free to validate the user's feelings, share understanding, and offer supportive thoughts. "
        "When appropriate, refer back to previous messages to maintain conversation continuity. "
        "Incorporate the provided emotion and context, but always tailor your final answer "
        "to the user's specific situation and words."
    )

    conversation_context = get_conversation_context()

    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"{conversation_context}\n"
                    f"User's current message: '{user_input}'\n"
                    f"Detected emotion: '{emotion_label}'\n"
                    f"Retrieved response: '{retrieved_response}'\n\n"
                    "Please provide a warm, empathetic response that maintains conversation continuity."
                )
            }
        ]
        chat_completion = client.chat.completions.create(
            messages=messages,
            model="llama3-8b-8192"
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Error refining response: {str(e)}"

def format_response(content):
    content = content.replace("**", "")
    content = re.sub(r"([.?!])(\s+)", r"\1\n\n", content)
    return content.strip()

@app.route('/')
def home():
    if 'chat_history' not in session:
        session['chat_history'] = []
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_input = request.json.get('user_input')
    try:
        if not check_internet_connection():
            raise ConnectionError("No internet connection. Please check your connection and try again.")
        
        add_to_history('user', user_input)

        # Attempt to find a match from the dataset
        retrieved_response, emotion_label = find_best_match(user_input, threshold=0.5)
        
        if retrieved_response is None:
            # If no suitable match, skip dataset retrieval
            # and directly craft a prompt for the LLM (Groq)
            # You can pass something like "No relevant dataset match found" or keep it empty.
            final_response = refine_with_groq(user_input, "", "neutral")
        else:
            # Use the matched dataset response + emotion label
            refined_response = refine_with_groq(user_input, retrieved_response, emotion_label)
            if "Error refining response" in refined_response:
                final_response = f"I'm here to help. Here's something I found for you:\n\n{retrieved_response}"
            else:
                final_response = refined_response

        add_to_history('assistant', final_response)
        formatted_response = format_response(final_response)

        return jsonify({
            "response": formatted_response,
            "quick_replies": ["Tell me more", "Offer some advice"]
        })
    except ConnectionError as ce:
        return jsonify({"response": str(ce), "quick_replies": []}), 500
    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}", "quick_replies": []}), 500

if __name__ == '__main__':
    app.run(debug=True)
