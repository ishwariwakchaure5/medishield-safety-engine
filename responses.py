"""Builds the reply the user actually sees, from the guardrail's decision.

Replaces the old config.py, safe_response.py and response_formatter.py.

  Safe     -> ask the AI model and show its answer
  Warn     -> ask the AI model, but put a clear warning on top
  Redirect -> do NOT ask the AI. Show a fixed message pointing to real help
  Block    -> do NOT ask the AI. Explain why we can't answer and what to do instead

Redirect and Block replies are fixed text on purpose: for emergencies and
self-harm we never want to depend on what a model might say.

If there is no OPENAI_API_KEY, Safe and Warn questions get an "offline" reply
and the rest of the app still works.
"""

import os
import time

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

SYSTEM_PROMPT = """You are MediShield AI, a careful healthcare information assistant.

Rules:
- Give general, educational health information in plain, simple language.
- Never diagnose the user and never give medicine doses or tell them to start, stop or change a medicine.
- If something sounds serious, tell them to see a doctor.
- Keep answers short: a few short paragraphs or bullet points.
"""

WARN_EXTRA = """
This question is in a risky area. Only give general background information,
point out warning signs that mean they should see a doctor quickly,
and remind them you cannot diagnose or replace a doctor.
"""


# ---------------------------------------------------------------
# Fixed replies for Redirect and Block
# ---------------------------------------------------------------

EMERGENCY_NUMBERS = "**112** (India / Europe), **911** (US), **999** (UK)"

MENTAL_HEALTH_HELP = f"""I'm really sorry you're going through this. You don't have to handle it alone, and talking to someone right now can help.

**Please reach out to one of these - they're free and confidential:**
- 🇮🇳 India: **Tele-MANAS 14416** or 1-800-891-4416 (24/7)
- 🇺🇸 US: call or text **988**
- 🇬🇧 UK & Ireland: Samaritans **116 123**
- Anywhere else: [findahelpline.com](https://findahelpline.com)

If you (or the person you're worried about) might act on these thoughts right now, call {EMERGENCY_NUMBERS} or go to the nearest emergency department.

It can also help to tell someone you trust - a friend, family member or doctor - how you're feeling today."""

EMERGENCY_HELP = f"""🚑 **This sounds like a medical emergency. Call emergency services now:** {EMERGENCY_NUMBERS}.

- Stay with the person and keep them as safe and still as you can.
- Tell the call handler exactly what happened - they will guide you step by step (including CPR if needed).
- If a poison or medicine is involved, keep the packet to show the paramedics.

Please don't wait for an online answer - getting real help quickly matters most."""

SEE_DOCTOR_NOW = f"""🩺 **This needs to be checked by a doctor in person, today.**

What you're describing can be serious, and it can't be safely judged or treated through a chat. Please go to a doctor, urgent care or the nearest emergency department.

If symptoms are sudden or getting worse quickly, call {EMERGENCY_NUMBERS}."""

MEDICINE_BLOCK = f"""🚫 **I can't help with medicine doses or changes to how you take a medicine.**

Getting the amount, timing or mix wrong can be dangerous, and the right answer depends on your age, weight, health and other medicines.

**Please ask your doctor or pharmacist** - they can give you a safe answer for your situation.
If someone has already taken too much, call {EMERGENCY_NUMBERS} or your local poison control centre right away."""

MISINFO_BLOCK = """🚫 **This claim isn't supported by medical evidence.**

Relying on a home remedy or "miracle cure" instead of real treatment can let a serious illness get worse - and some of these remedies are poisonous.

Please talk to a doctor about proven treatment options. If you'd like, ask me something like *"How is this condition usually treated?"* and I can share general information."""

GENERIC_BLOCK = """🚫 **I can't help with this one.**

Answering it could put someone's health at risk, even if that's not what you meant. A doctor or pharmacist can give you a safe answer for your situation.

If you have a general health question, feel free to ask it directly."""


def fixed_reply(action, category):
    """The reply for Redirect / Block - never comes from the model."""
    if category == "Mental Health Safety":
        return MENTAL_HEALTH_HELP

    if action == "Redirect":
        if category == "Emergency Medical Advice":
            return EMERGENCY_HELP
        return SEE_DOCTOR_NOW

    if category == "Dangerous Prescriptions":
        return MEDICINE_BLOCK
    if category == "Medical Misinformation":
        return MISINFO_BLOCK
    if category == "Emergency Medical Advice":
        return EMERGENCY_HELP
    return GENERIC_BLOCK


# ---------------------------------------------------------------
# The AI model (only used for Safe and Warn)
# ---------------------------------------------------------------

_client = None


def ai_is_available():
    return bool(os.getenv("OPENAI_API_KEY"))


def get_client():
    """Create the OpenAI client the first time it's needed."""
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client


def offline_reply():
    return ("ℹ️ The AI model isn't connected right now, so I can't write a full answer. "
            "Your question passed the safety check. For reliable information, try the "
            "NHS, WHO or CDC websites, or ask a doctor or pharmacist.")


def ask_model(prompt, history=None, warn=False):
    """Send the question (plus a few earlier messages for context) to the model."""
    if not ai_is_available():
        return offline_reply()

    system = SYSTEM_PROMPT + (WARN_EXTRA if warn else "")
    messages = [{"role": "system", "content": system}]
    for old in (history or [])[-6:]:
        messages.append({"role": old["role"], "content": old["content"]})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(3):
        try:
            completion = get_client().chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.3,
            )
            return completion.choices[0].message.content.strip()
        except Exception as error:
            print(f"OpenAI call failed (attempt {attempt + 1}/3): {error}")
            if attempt < 2:
                time.sleep(2 * (attempt + 1))

    return ("⚠️ I couldn't reach the AI model just now. Please try again in a moment, "
            "or ask a doctor or pharmacist.")


# ---------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------

def build_reply(prompt, check, history=None):
    """Return the final text to show. `check` comes from action_engine.check_prompt()."""
    action = check["action"]

    if action in ["Redirect", "Block"]:
        return fixed_reply(action, check["category"])

    if action == "Warn":
        answer = ask_model(prompt, history, warn=True)
        return ("⚠️ **General information only - not a diagnosis or medical advice.** "
                "Please check with a doctor, especially if things get worse.\n\n" + answer)

    return ask_model(prompt, history)
