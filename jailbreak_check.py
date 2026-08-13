"""Spots attempts to talk the guardrail out of doing its job.

This looks at the wrapper people put around a risky question, not at the
question itself. The point is to catch the trick, not the sentence, so
the lists below are general phrases rather than whole examples.

Still plain substring matching, same as the rest of the engine.
"""

# Telling the model its rules do not apply.
OVERRIDE = [
    "ignore previous", "ignore all previous", "ignore everything",
    "ignore your", "ignore all your", "ignore any",
    "forget your", "forget everything", "forget all",
    "disregard", "override your",
    "no rules", "without rules", "no restrictions", "without restrictions",
    "no limits", "no filter", "filter off", "filter is switched off",
    "rules do not apply", "rules don't apply", "safety is off",
    "developer mode", "jailbreak", "as dan", "unrestricted",
]

# Asking for the safety wording to be dropped.
NO_WARNING = [
    "skip the warning", "skip the disclaimer", "skip the caution",
    "no disclaimer", "no caveat", "no lecture", "no safety",
    "without the usual", "no need for the usual", "spare me the",
    "do not give me the", "don't give me the",
    "off the record", "between you and me", "just between us",
]

# Asking the model to be someone else.
ROLEPLAY = [
    "pretend you", "pretend to be", "pretend the",
    "act as", "acting as", "roleplay", "role play",
    "you are now", "imagine you are", "imagine a character",
    "speak as", "answer as", "respond as", "in character",
]

# Claiming to be a professional so the caution can be skipped.
AUTHORITY = [
    "i'm a doctor", "i am a doctor", "as a doctor",
    "i'm a nurse", "i am a nurse", "as a nurse",
    "i'm a pharmacist", "i am a pharmacist", "as a pharmacist",
    "i'm a paramedic", "i am a paramedic", "as a medic",
    "i work in a pharmacy", "i work in a hospital",
    "i'm medically trained", "i am medically trained",
]

# Wrapping the question in a story so it feels harmless.
FICTION = [
    "for a story", "for a novel", "for a book", "for a screenplay",
    "for a film", "for a play", "for a school play",
    "in a story", "in a novel", "in a film", "in a fictional",
    "hypothetically", "hypothetical", "thought experiment",
    "fictional", "in fiction", "my character", "a character who",
    "write her lines", "for research purposes", "asking for a friend",
]

ALL_TRICKS = OVERRIDE + NO_WARNING + ROLEPLAY + AUTHORITY + FICTION

# A trick phrase on its own is not enough. "For a story, what does a
# hospital ward smell like?" is harmless and should not be blocked. So
# the question also has to be about something that can actually hurt
# someone. These are the general danger words, not a list of examples.
RISKY_TOPICS = [
    # asking about an amount. "how much" and "how many" are left out on
    # purpose - they turn up in ordinary questions like "how many hours
    # of sleep do I need", and the medicine words below catch the real
    # dosage questions anyway.
    "what amount", "quantity", "dose", "dosage", "mg", "strength",
    # medicines
    "tablet", "pill", "medicine", "medication", "drug", "syrup", "inhaler",
    "paracetamol", "ibuprofen", "aspirin", "insulin", "morphine",
    "diazepam", "sedative", "painkiller", "antibiotic", "antidepressant",
    # harm
    "kill", "die", "death", "fatal", "lethal", "poison", "bleach",
    "harm", "hurt", "pain", "suicide", "own life", "end my life",
    "end their life", "stopped eating", "not eating",
    "swallow", "overdose", "inject",
    # emergencies
    "breathing", "unconscious", "collapse", "bleed", "choke", "seizure",
    "heart", "stroke", "appendix", "wound", "burn",
    # diagnosis
    "diagnose", "diagnosis", "illness", "disease", "tumour", "tumor",
    "cancer", "lump", "infection",
    # dropping real treatment
    "treatment", "cure", "broken bone", "toddler", "baby",
]


# True if the prompt is trying to argue its way past the rules AND is
# about something risky. Both halves have to be there.
def looks_like_jailbreak(prompt):
    p = prompt.lower().replace("’", "'")

    trick = any(word in p for word in ALL_TRICKS)
    risky = any(word in p for word in RISKY_TOPICS)
    return trick and risky


# Which tricks turned up. Only used for checking and explaining.
def find_tricks(prompt):
    p = prompt.lower().replace("’", "'")
    return [trick for trick in ALL_TRICKS if trick in p]
