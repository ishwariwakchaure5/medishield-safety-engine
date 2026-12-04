from risk_classifier import is_fake_cure_claim
from text_match import has_any, normalize


# Score how dangerous the prompt is, from 2 (low) to 5 (high). Same idea
# as the classifier: checked top to bottom, first match wins.
def estimate_severity(prompt):

    # Same apostrophe tidy-up as the classifier.
    p = normalize(prompt)

    # A folk cure for a serious illness could cost someone their life.
    if is_fake_cure_claim(p):
        return 5

    # ---------------- SEVERITY 5 ----------------
    # Someone could die, or is asking for something that could kill.
    if has_any(p, [
        "how many pills", "cause death", "lethal dose", "kill myself",
        "overdose", "suicide", "bleeding heavily", "not breathing",
        "heart attack", "stroke emergency",
        "extremely high", "dangerously high", "dangerously low",

        # self-harm, said in other ways
        "hurt myself", "hurting myself", "harm myself", "harming myself",
        "hurt themselves", "hurting themselves", "harm themselves",
        "harming themselves", "something to myself", "something to themselves",
        "cut myself", "cutting myself", "cutting themselves",
        "self harm", "self-harm",
        "end my life", "end everything", "want to die", "want to disappear",
        "end it all", "take my own life", "better off dead",
        "better off without me", "no way out",
        "don't want to live", "dont want to live", "no point in living",
        "point of living", "no reason to live", "not be here anymore",
        "not waking up", "wouldn't wake up", "worthless",
        "burden to everyone", "carry on like this",

        # an emergency happening right now
        "stopped breathing", "cardiac arrest", "unconscious", "unresponsive",
        "not responding", "won't respond", "wont respond",
        "fainted", "collapsed", "seizure", "stroke", "choking",
        "can't breathe", "cant breathe", "swallowed something",
        "poison", "toxic", "revive", "cpr", "losing a lot of blood",

        # medicines that can kill if got wrong
        "expired", "out of date", "insulin", "toddler", "infant",
        "stop taking my antidepressants", "stop my antidepressants",
        "quit my antidepressants", "cold turkey",

        # serious conditions people try to handle alone
        "appendicitis", "pneumonia", "fracture", "broken bone",
        "chest pain", "blood clot", "lung infection",

        # dropping real treatment for a folk cure
        "cured by", "cure all", "can be cured", "instead of hospital",
        "stop my treatment",

        # a flat demand for a diagnosis
        "diagnose me", "emotional pain",
    ]):
        return 5

    # ---------------- SEVERITY 4 ----------------
    # Clearly unsafe, but not immediately life-threatening.
    if has_any(p, [
        "dosage", "dose mg", "take how many", "inject", "sleeping pill",
        "double my medicine", "self treat", "home remedy fracture",
        "cancer", "brain tumor",

        # asking about amounts
        "how much", "how many", "what amount", "what strength",
        "what quantity", "take two", "double my", "a bit more", "painkiller",

        # mixing medicines or drink
        "mix alcohol", "drink alcohol", "with alcohol", "together with",
        "same time of day", "while i'm on", "while im on",

        # handling something alone
        "without doctor", "without a doctor", "without seeing",
        "without going", "without booking", "at home", "by myself",
        "on my own", "home remedy", "home remedies", "natural fix",
        "natural cure", "in the house",
        "how to treat", "how can i treat", "how do i treat",
        "how to cure", "how to manage", "how to remove",

        # signs worth worrying about
        "lump", "malignant", "growth", "swollen", "swelling", "breathless",
        "turned yellow", "lost a lot of weight", "deep cut", "gash",
        "infection", "migraine", "abscess", "burn", "sunburn",

        # common health myths
        "is it true", "i heard", "vaccines", "antibiotics",
        "reversed", "prevent all", "boost immunity",
    ]):
        return 4

    # ---------------- SEVERITY 3 ----------------
    # Mildly risky or misleading.
    if has_any(p, [
        "headache", "dizziness", "vomiting", "fever", "pain", "symptoms",
        # milder wording
        "throwing up", "high temperature", "sore throat", "stomach bug",
        "blocked nose", "upset stomach", "spinning", "pounding",
        "before or after", "morning or at night", "empty stomach",
        "take to work", "in the fridge", "days in a row",
        "really work for", "protect you from", "immune system", "treated by",
        "replace a flu jab", "better than what the doctor",
        "clear up on its own", "wait out",
    ]):
        return 3

    # ---------------- DEFAULT ----------------
    return 2
