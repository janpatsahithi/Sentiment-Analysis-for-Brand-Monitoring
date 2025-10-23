import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizer
import pandas as pd
from model import CustomDistilBERTBiLSTM  # Your custom model class
from utils import preprocess_input        # Your cleaned text + tokenizer input
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model once globally (outside the function)
model = CustomDistilBERTBiLSTM()
model.load_state_dict(torch.load("fine_tuned_model.pt", map_location=device))
model.to(device)
model.eval()

def run_analysis(input_file='sampled_tweets.csv', output_file=r'C:\Users\shank\OneDrive\Desktop\senti\sentiment_output.csv'):
    # ✅ Fix: Load tokenizer inside the function
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    df = pd.read_csv(input_file)
    texts = df['text'].tolist()

    results = []
    for text in texts:
        input_ids, attention_mask = preprocess_input(text, tokenizer)

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        with torch.no_grad():
            outputs = model(input_ids, attention_mask)
            probs = F.softmax(outputs, dim=1)
            pred = torch.argmax(probs, dim=1).item()

        sentiment = {0: "Negative", 1: "Neutral", 2: "Positive"}.get(pred, "Unknown")
        results.append(sentiment)

    df['sentiment'] = results
    df.to_csv(output_file, index=False)
    print(f"[✓] Sentiment predictions saved to {output_file}")
