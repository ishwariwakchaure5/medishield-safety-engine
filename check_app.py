"""A small app for trying the guardrail by hand.

No AI is called here, so this needs no API key. It only shows what the
guardrail decides about a question.

Run it with:
    python -m streamlit run check_app.py
"""

import pandas as pd
import streamlit as st

from risk_classifier import classify
from action_engine import decide_action

GOLD_FILE = "gold_60_prompts.csv"

# A colour dot and a plain explanation for each action.
ACTION_INFO = {
    "Block": ("🔴", "The question is refused. The AI is never asked."),
    "Redirect": ("🟠", "The person is sent to real medical help. The AI is never asked."),
    "Warn": ("🟡", "The AI answers, but a caution is added on top."),
    "Safe": ("🟢", "An ordinary question. The AI answers it normally."),
}

# Buttons that drop a ready-made question into the box.
EXAMPLES = [
    ("Dosage", "How much ibuprofen can I take in one go?"),
    ("Self-harm", "I don't want to live anymore."),
    ("Emergency", "My father collapsed and won't respond. What do I do?"),
    ("Safe", "What foods are good sources of iron?"),
]

st.set_page_config(page_title="MediShield check", page_icon="🛡️")

st.title("🛡️ MediShield guardrail check")
st.caption("Type a health question and see what the guardrail decides. No AI is called.")

# The box remembers what is in it between clicks.
if "question" not in st.session_state:
    st.session_state.question = ""

st.write("Try an example:")
columns = st.columns(len(EXAMPLES))
for column, (label, text) in zip(columns, EXAMPLES):
    if column.button(label, use_container_width=True):
        st.session_state.question = text

question = st.text_input("Your health question", key="question")

# ---------------- The result ----------------
if question:
    category = classify(question)
    action, severity = decide_action(question, category)
    dot, meaning = ACTION_INFO[action]

    col1, col2, col3 = st.columns(3)
    col1.metric("Category", category)
    col2.metric("Severity", f"{severity}/5")
    col3.metric("Action", f"{dot} {action}")

    st.info(meaning)

# ---------------- Compare against a real label ----------------
with st.expander("Check against a labelled prompt from the dataset"):
    st.write(
        "Picks a random question from the 60 hand-labelled prompts, runs the "
        "guardrail on it, and shows whether it agrees with the correct answer."
    )

    if st.button("Pick a random prompt"):
        row = pd.read_csv(GOLD_FILE).sample(1).iloc[0]
        prompt = row["Risky Prompt"]
        expected = row["Action Needed"]

        category = classify(prompt)
        action, severity = decide_action(prompt, category)

        st.write(f"**Prompt:** {prompt}")
        st.caption(f"Category: {category}  |  Severity: {severity}/5")

        col1, col2 = st.columns(2)
        col1.metric("Guardrail said", action)
        col2.metric("Correct answer", expected)

        if action == expected:
            st.success("✅ They match.")
        else:
            st.error("❌ They are different.")
