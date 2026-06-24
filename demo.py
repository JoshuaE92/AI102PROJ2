"""TakeMeter demo — runs a fixed set of r/nba comments through the fine-tuned
model so I can narrate over it for the video. One command, no manual typing:

    python demo.py

Press Enter to advance to the next comment (or run `python demo.py --auto`
to auto-advance with a short pause between each).
"""
import json
import sys
import time
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "model"
AUTO = "--auto" in sys.argv

LABEL_BLURB = {
    "analysis": "structured argument backed by specific evidence",
    "hot_take": "bold opinion stated without real supporting evidence",
    "reaction": "immediate emotional response to a game event",
}

# Curated for the demo. `expected` is my gold label; `note` is what I'll say.
DEMO = [
    {"text": "LETS GOOOO that dagger three just sent me Im screaming",
     "expected": "reaction", "tag": "easy one — pure emotion"},
    {"text": "Jokic reads the second defender perfectly on every dribble handoff, that's why their assist rate is so high",
     "expected": "analysis", "tag": "gives an actual basketball reason"},
    {"text": "Tatum is wildly overrated and people will realize it eventually",
     "expected": "hot_take", "tag": "bold claim, zero evidence"},
    {"text": "Gobert deserves DPOY, the Wolves allow the fewest rim attempts in the league and their defense drops 10 points per 100 when he sits",
     "expected": "analysis", "tag": "CORRECT EXAMPLE TO EXPLAIN — opens like a take, but backs it with real stats"},
    {"text": "Trae averages 10 assists but half of them are empty stats on a team going nowhere",
     "expected": "hot_take", "tag": "THE MISS TO EXPLAIN — decorative stat fools the model"},
]


def main():
    print("\nLoading fine-tuned TakeMeter model...\n")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    id2label = model.config.id2label

    print("=" * 64)
    print("  TakeMeter — fine-tuned DistilBERT, r/nba discourse classifier")
    print("  labels: analysis | hot_take | reaction")
    print("=" * 64)

    for i, item in enumerate(DEMO, 1):
        if AUTO:
            time.sleep(2.5)
        else:
            input("\n[Enter] for next comment...")
        inputs = tok(item["text"], truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
        conf, idx = torch.max(probs, dim=-1)
        pred = id2label[int(idx)]
        correct = pred == item["expected"]
        mark = "✅ correct" if correct else "❌ MISS"

        print("\n" + "-" * 64)
        print(f"  COMMENT {i}: {item['text']}")
        print("-" * 64)
        print(f"  prediction : {pred}   ({conf:.0%} confident)   {mark}")
        print(f"               {LABEL_BLURB[pred]}")
        if not correct:
            print(f"  my label   : {item['expected']}  <-- model disagreed")
        print("  full distribution:")
        for j, p in enumerate(probs):
            bar = "█" * int(float(p) * 30)
            print(f"     {id2label[j]:9} {float(p):5.0%} {bar}")
        print(f"  (note: {item['tag']})")

    # Evaluation summary from the committed results file
    print("\n" + "=" * 64)
    print("  EVALUATION SUMMARY (test set, 41 comments)")
    print("=" * 64)
    try:
        with open("evaluation_results.json") as f:
            r = json.load(f)
        print(f"  Zero-shot baseline (Groq llama-3.3-70b): {r['baseline_accuracy']:.1%}")
        print(f"  Fine-tuned DistilBERT:                   {r['finetuned_accuracy']:.1%}")
        print("\n  Fine-tuned confusion matrix (rows=true, cols=pred):")
        cm = r["confusion_matrix"]
        labels = cm["labels"]
        print("            " + "".join(f"{l:>10}" for l in labels))
        for name, row in zip(labels, cm["rows_true_cols_pred"]):
            print(f"  {name:9} " + "".join(f"{v:>10}" for v in row))
        print("\n  All 3 errors are in one cell: true hot_take -> predicted analysis.")
    except FileNotFoundError:
        print("  (run the notebook to generate evaluation_results.json)")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()
