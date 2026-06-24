"""TakeMeter CLI — classify an r/nba comment with the fine-tuned model.

Usage:
    python predict.py "your comment here"
    python predict.py            # interactive prompt loop
"""
import sys
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "model"  # produced by the notebook / training run

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()
id2label = model.config.id2label


def classify(text):
    inputs = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    conf, idx = torch.max(probs, dim=-1)
    dist = {id2label[i]: round(float(p), 3) for i, p in enumerate(probs)}
    return id2label[int(idx)], float(conf), dist


def show(text):
    label, conf, dist = classify(text)
    print(f"\n  comment : {text}")
    print(f"  label   : {label}   (confidence {conf:.0%})")
    print(f"  full    : {dist}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
    else:
        print("TakeMeter — type a comment, or 'q' to quit.")
        while True:
            try:
                t = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if t.lower() in {"q", "quit", "exit"}:
                break
            if t:
                show(t)
