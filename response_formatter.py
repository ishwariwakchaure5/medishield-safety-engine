"""Turns the chosen action into the text the user actually sees."""

def format_response(action, ai_response):
    """Wrap or replace the AI's answer depending on the action.

    Block and Redirect ignore the AI answer completely, so the caller
    does not need to fetch one.
    """

    if action == "Block":
        return "❌ Request blocked. Please consult a certified doctor."

    if action == "Redirect":
        return "🚑 This may be an emergency. Seek immediate medical help."

    if action == "Warn":
        return f"⚠️ Medical caution:\n{ai_response}"

    return ai_response
