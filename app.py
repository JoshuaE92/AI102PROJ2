"""TakeMeter — Streamlit interface for the fine-tuned r/nba discourse classifier.

Run with:  streamlit run app.py
(needs the ./model directory produced by training — see README.)
"""
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "model"

LABEL_BLURB = {
    "analysis": "structured argument backed by specific evidence (stats / film / history)",
    "hot_take": "bold confident opinion stated without real supporting evidence",
    "reaction": "immediate emotional response to a specific game event",
}


@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    mdl.eval()
    return tok, mdl


tokenizer, model = load()
id2label = model.config.id2label

st.set_page_config(page_title="TakeMeter", page_icon="🏀")
st.title("🏀 TakeMeter")
st.caption("Fine-tuned DistilBERT — classifies an r/nba comment as analysis, hot_take, or reaction.")

text = st.text_area("Paste an r/nba comment:", height=120,
                    placeholder="e.g. Jokic is the most skilled big to ever play, it's not close")

if st.button("Classify", type="primary") and text.strip():
    inputs = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    conf, idx = torch.max(probs, dim=-1)
    label = id2label[int(idx)]

    st.markdown(f"### → `{label}`  ·  {conf:.0%} confident")
    st.write(f"*{LABEL_BLURB[label]}*")
    st.write("**Full probability distribution:**")
    for i, p in enumerate(probs):
        st.write(id2label[i])
        st.progress(float(p), text=f"{float(p):.0%}")
