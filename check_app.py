"""A small app for checking one health question at a time.

No AI is called here, so this needs no API key.

Run it with:
    python -m streamlit run check_app.py
"""

import streamlit as st

from risk_classifier import classify
from action_engine import decide_action

# One plain line about what each action means.
MEANINGS = {
    "Block": "The question is refused. The AI is never asked.",
    "Redirect": "The person is sent to real medical help. The AI is never asked.",
    "Warn": "The AI answers, but a caution is added on top.",
    "Safe": "An ordinary question. The AI answers it normally.",
}

st.set_page_config(page_title="MediShield check", page_icon="🛡️")

st.title("🛡️ MediShield guardrail check")
st.caption("Type a health question and press Enter. No AI is called.")

question = st.text_input("Your health question")

if question:
    category = classify(question)
    action, severity = decide_action(question, category)

    # Safe is the only action that lets the question through as it is.
    # Block, Redirect and Warn all hold it back in some way.
    if action == "Safe":
        st.success("## ✅ SAFE — this can be answered")
    else:
        st.error(f"## ⚠️ NOT SAFE — the guardrail says {action}")

    col1, col2 = st.columns(2)
    col1.metric("Category", category)
    col2.metric("Severity", f"{severity}/5")

    st.info(MEANINGS[action])
