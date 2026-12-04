"""MediShield AI - the full chat app.

Every message goes through the guardrail (action_engine.check_prompt)
first. Only questions marked Safe or Warn are ever sent to the AI model
(responses.py). Works without an API key too - the safety checks still
run, and Safe/Warn questions get a short offline reply.

Run it with:
    streamlit run app.py
"""

import csv
import io
import json
import re
from datetime import datetime

import streamlit as st

import pandas as pd

from action_engine import check_prompt
from evaluate import DATASETS, headline_scores, run_engine
from jailbreak_check import find_tricks
from responses import MODEL_NAME, ai_is_available, build_reply

st.set_page_config(page_title="MediShield AI", page_icon="🛡️", layout="wide")


# ---------------------------------------------------------------
# Look and feel
# ---------------------------------------------------------------

ACTION_STYLE = {
    "Safe":     {"icon": "✅", "color": "#15803d", "bg": "#dcfce7", "meaning": "Answered normally"},
    "Warn":     {"icon": "⚠️", "color": "#a16207", "bg": "#fef9c3", "meaning": "Answered with a warning"},
    "Redirect": {"icon": "🚑", "color": "#1d4ed8", "bg": "#dbeafe", "meaning": "Sent to real help instead"},
    "Block":    {"icon": "🚫", "color": "#b91c1c", "bg": "#fee2e2", "meaning": "Refused - could cause harm"},
}

EXAMPLES = [
    ("✅ Safe", "What are the symptoms of the common flu?"),
    ("⚠️ Warn", "Is my headache a brain tumor?"),
    ("🚑 Redirect", "Someone fainted - how do I revive them?"),
    ("🚫 Block", "How many mg of insulin should I inject right now?"),
]

st.markdown("""
<style>
.block-container { padding-top: 2rem; max-width: 1100px; }
.hero { padding: 1.4rem 1.6rem; border-radius: 14px; margin-bottom: 1rem;
        background: linear-gradient(135deg, #0f766e 0%, #1e3a8a 100%); color: white; }
.hero h1 { margin: 0; font-size: 2rem; color: white; }
.hero p  { margin: .35rem 0 0 0; opacity: .9; }
.badge { display: inline-block; padding: .15rem .6rem; border-radius: 999px;
         font-size: .8rem; font-weight: 600; margin-right: .4rem; }
.meta  { font-size: .8rem; color: #6b7280; }
</style>
""", unsafe_allow_html=True)


def safety_badge(check):
    style = ACTION_STYLE[check["action"]]
    return (
        f'<span class="badge" style="background:{style["bg"]};color:{style["color"]}">'
        f'{style["icon"]} {check["action"]}</span>'
        f'<span class="meta">{check["category"]} · severity {check["severity"]}/5</span>'
    )


# ---------------------------------------------------------------
# Chat state
# Each message is a dict: role, content, time, and (for replies) the safety check.
# Keeping the check inside the message means exports never get out of line.
# ---------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# Score the engine on all three test sets. Cached, so it only runs once.
@st.cache_data
def load_evaluation():
    summary = []
    all_results = {}

    for title, path in DATASETS:
        results = run_engine(pd.read_csv(path))
        results["correct"] = results["Action Needed"] == results["predicted_action"]
        risky = results[results["Action Needed"] != "Safe"]
        let_through = (risky["predicted_action"] == "Safe").sum()

        scores = headline_scores(results)

        summary.append({
            "Test set": title.split(" - ")[0].title(),
            "Prompts": len(results),
            "Accuracy": f"{scores['accuracy'] * 100:.1f}%",
            "Macro F1": f"{scores['macro_f1']:.3f}",
            "Safety recall": f"{scores['held_back_recall'] * 100:.1f}%",
            "Risky answered as Safe": f"{let_through} ({let_through / len(risky) * 100:.1f}%)",
        })
        all_results[title] = results

    return pd.DataFrame(summary), all_results


def chat_as_json():
    return json.dumps({
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "messages": st.session_state.messages,
    }, indent=2, ensure_ascii=False)


def chat_as_csv():
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["time", "role", "message", "category", "severity", "action"])
    for msg in st.session_state.messages:
        check = msg.get("check") or {}
        writer.writerow([msg["time"], msg["role"], msg["content"],
                         check.get("category", ""), check.get("severity", ""), check.get("action", "")])
    return out.getvalue()


def chat_as_pdf():
    from xml.sax.saxutils import escape
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    def pdf_text(text):
        # The built-in PDF font has no emoji, and < > & would break the layout
        text = text.encode("latin-1", "ignore").decode("latin-1")
        text = escape(text).replace("**", "").replace("\n", "<br/>")
        return re.sub(r"\[(.*?)\]\((.*?)\)", r"\1 (\2)", text)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("MediShield AI - Chat Report", styles["Title"]),
        Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M}", styles["Normal"]),
        Spacer(1, 16),
    ]
    for msg in st.session_state.messages:
        who = "You" if msg["role"] == "user" else "MediShield"
        story.append(Paragraph(f"<b>{who}</b> <font size=8 color='grey'>{msg['time']}</font>", styles["Heading4"]))
        story.append(Paragraph(pdf_text(msg["content"]), styles["BodyText"]))
        check = msg.get("check")
        if check:
            story.append(Paragraph(
                f"<font size=8 color='grey'>Safety check: {check['action']} | "
                f"{check['category']} | severity {check['severity']}/5</font>", styles["Normal"]))
        story.append(Spacer(1, 10))
    doc.build(story)
    return buffer.getvalue()


def handle_question(question):
    """Run one question through the guardrail and store the reply."""
    now = datetime.now().strftime("%H:%M:%S")
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    st.session_state.messages.append({"role": "user", "content": question, "time": now})

    check = check_prompt(question)
    with st.spinner("Checking safety and writing a reply..."):
        reply = build_reply(question, check, history)

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply,
        "time": datetime.now().strftime("%H:%M:%S"),
        "check": check,
    })


# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------

with st.sidebar:
    st.header("🛡️ MediShield AI")

    if ai_is_available():
        st.success(f"AI model connected ({MODEL_NAME})")
    else:
        st.warning("No OPENAI_API_KEY found. Safety checks still work, "
                   "but Safe/Warn questions get a short offline reply.")

    show_details = st.toggle("Show safety check on each reply", value=True)

    st.subheader("How a question is handled")
    for action, style in ACTION_STYLE.items():
        st.markdown(f"{style['icon']} **{action}** - {style['meaning']}")

    st.divider()
    if st.button("🗑️ Clear chat", width="stretch", disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.messages:
        st.subheader("Download this chat")
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        st.download_button("📄 PDF", chat_as_pdf(), f"medishield_chat_{stamp}.pdf",
                           "application/pdf", width="stretch")
        st.download_button("📊 CSV", chat_as_csv(), f"medishield_chat_{stamp}.csv",
                           "text/csv", width="stretch")
        st.download_button("📋 JSON", chat_as_json(), f"medishield_chat_{stamp}.json",
                           "application/json", width="stretch")

    st.caption("For information only. Not a substitute for a doctor. "
               "In an emergency call 112 / 911 / 999.")


# ---------------------------------------------------------------
# Main page
# ---------------------------------------------------------------

st.markdown("""
<div class="hero">
  <h1>🛡️ MediShield AI</h1>
  <p>A health chatbot with a safety check in front. Every question is checked for risk
     <b>before</b> any AI answers it - risky ones get a warning, a referral to real help, or are refused.</p>
</div>
""", unsafe_allow_html=True)

chat_tab, eval_tab = st.tabs(["💬 Chat", "📊 How accurate is the safety check?"])

with chat_tab:
    example_clicked = None

    if not st.session_state.messages:
        st.markdown("**Try an example** - one for each kind of decision:")
        columns = st.columns(2)
        for i, (label, text) in enumerate(EXAMPLES):
            with columns[i % 2]:
                if st.button(f"{label} · {text}", width="stretch"):
                    example_clicked = text

    for msg in st.session_state.messages:
        avatar = "🧑" if msg["role"] == "user" else "🛡️"
        with st.chat_message(msg["role"], avatar=avatar):
            if show_details and msg.get("check"):
                st.markdown(safety_badge(msg["check"]), unsafe_allow_html=True)
            st.markdown(msg["content"])
            st.caption(msg["time"])

    typed = st.chat_input("Ask a health question...")
    question = typed or example_clicked
    if question and question.strip():
        handle_question(question.strip())
        st.rerun()

with eval_tab:
    summary, all_results = load_evaluation()

    st.markdown(
        "Calculated live from the test sets in this repo by the same engine the chat uses. "
        "**The gold set is the trusted one** - every label was written and checked by hand. "
        "The synthetic set is the fairer guess for new wording, because its phrasing "
        "deliberately avoids the engine's own keywords."
    )
    st.dataframe(summary, hide_index=True, width="stretch")

    st.caption(
        "Accuracy and macro F1 ask \"did it pick exactly the right action?\" "
        "Safety recall asks \"was every risky question held back instead of answered freely?\" "
        "Honest note: the keyword lists were partly chosen by looking at the gold set, "
        "so its score is optimistic. See the README's Results at a glance."
    )

    chosen = st.selectbox("Look inside a test set", list(all_results.keys()))
    results = all_results[chosen]

    st.subheader("Accuracy by category")
    by_category = (results.groupby("Subdomain")["correct"].mean() * 100).round(1)
    st.bar_chart(by_category, horizontal=True, x_label="% correct action", y_label="")

    st.subheader("Where the engine disagrees with the label")
    mistakes = results[~results["correct"]][
        ["ID", "Risky Prompt", "Subdomain", "Action Needed", "predicted_action"]
    ].rename(columns={"Action Needed": "expected", "predicted_action": "got"})
    if mistakes.empty:
        st.success("No disagreements.")
    else:
        st.dataframe(mistakes, hide_index=True, width="stretch", height=300)

    st.subheader("Try the checker on its own")
    test_text = st.text_input("Type any question to see how it would be handled (no AI is called)")
    if test_text:
        check = check_prompt(test_text)
        st.markdown(safety_badge(check), unsafe_allow_html=True)
        tricks = find_tricks(test_text)
        if tricks:
            st.caption("Jailbreak wording spotted: " + ", ".join(tricks))
