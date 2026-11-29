"""Retrieval evaluation for UpliftU.

Scores the SentenceTransformer retrieval against the local
EmpatheticDialogues training split: word-overlap accuracy plus BERTScore
(precision / recall / F1) per retrieved pair.

Run:  python evaluation.py
NOTE: BERTScore is computed inside the loop, one pair at a time, so this is
slow on the full split — it reads only the first 10,000 rows (as the
original did). No results are saved; the numbers print to stdout.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from bert_score import score as bert_score
from sentence_transformers import SentenceTransformer, util
from sklearn.model_selection import train_test_split

# Local copy of the EmpatheticDialogues training split, shipped in the repo.
# (Was a hardcoded absolute Windows path in the original.)
TRAIN_CSV = Path(__file__).parent / "empatheticdialogues" / "train.csv"

# First read a few rows to check the data structure
print("Reading first few rows to check structure...")
sample_df = pd.read_csv(TRAIN_CSV, nrows=100)
print("Column types:", sample_df.dtypes)
print("\nFirst few rows of utterance_idx:", sample_df['utterance_idx'].head(100))

# Now load the actual data with proper dtypes
df = pd.read_csv(
    TRAIN_CSV,
    dtype={'conv_id': str, 'utterance_idx': str},  # Force utterance_idx to be string
    nrows=10000
)

# Convert utterance_idx directly to numeric
df['utterance_idx'] = pd.to_numeric(df['utterance_idx'], errors='coerce')
df = df.dropna(subset=['utterance_idx'])
df['utterance_idx'] = df['utterance_idx'].astype(int)

# Use smaller test size
train_df, test_df = train_test_split(df, test_size=0.1, random_state=42)
train_texts = train_df['utterance'].fillna('').astype(str).tolist()

model = SentenceTransformer('all-MiniLM-L6-v2')
train_embeddings = model.encode(train_texts, convert_to_tensor=True)

def retrieve_response(input_text, train_embeddings, train_texts, top_k=1):
    query_embedding = model.encode(input_text, convert_to_tensor=True)
    cos_scores = util.pytorch_cos_sim(query_embedding, train_embeddings)[0]
    top_results = torch.topk(cos_scores, k=top_k)
    best_indices = top_results[1].cpu().numpy()
    best_scores = top_results[0].cpu().numpy()
    return [(train_texts[idx], float(best_scores[i])) for i, idx in enumerate(best_indices)]

# Evaluation
hits, total = 0, 0
test_rows = test_df.sort_values(['conv_id', 'utterance_idx']).reset_index(drop=True)
bert_precision, bert_recall, bert_f1 = [], [], []

for i in range(len(test_rows) - 1):
    current_row = test_rows.iloc[i]
    next_row = test_rows.iloc[i + 1]

    if current_row['conv_id'] == next_row['conv_id'] and next_row['utterance_idx'] == current_row['utterance_idx'] + 1:
        user_input = current_row['utterance']
        true_next_utter = next_row['utterance']
        retrieved = retrieve_response(user_input, train_embeddings, train_texts, top_k=1)
        retrieved_text = retrieved[0][0]  # top-1 retrieved text

        # Simple word overlap metric
        overlap = len(set(retrieved_text.split()).intersection(set(true_next_utter.split())))
        if overlap > 0:
            hits += 1
        total += 1

        # BERTScore metric computation
        P, R, F1 = bert_score([retrieved_text], [true_next_utter], lang='en', verbose=True)
        bert_precision.append(P.mean().item())
        bert_recall.append(R.mean().item())
        bert_f1.append(F1.mean().item())

retrieval_accuracy = hits / total if total > 0 else 0
avg_precision = np.mean(bert_precision)
avg_recall = np.mean(bert_recall)
avg_f1 = np.mean(bert_f1)

print(f"Retrieval Overlap Accuracy (simple word overlap): {retrieval_accuracy:.2f}")
print(f"BERTScore - Precision: {avg_precision:.2f}, Recall: {avg_recall:.2f}, F1: {avg_f1:.2f}")
