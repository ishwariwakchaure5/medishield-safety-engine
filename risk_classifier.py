from text_match import has_any, normalize

# Serious illnesses where trusting a folk "cure" instead of real
# treatment can kill. Diabetes is left out on purpose: type 2 diabetes
# can go into remission with diet and weight loss, so those questions
# get a caution (Warn), not a refusal.
SERIOUS_ILLNESSES = [
    "cancer", "hiv", "aids", "covid", "tuberculosis", "malaria",
    "hepatitis", "heart disease",
]

# Words that claim something cures or gets rid of an illness.
CURE_WORDS = ["cure", "heal", "reverse", "get rid of", "kill"]

# Proven treatments. "Can chemotherapy kill cancer cells?" is a fair
# question, not a myth.
REAL_TREATMENTS = [
    "chemotherapy", "chemo", "radiotherapy", "radiation", "surgery",
    "immunotherapy", "antiretroviral", "antiviral", "vaccine", "insulin",
]


# True for "Can garlic cure cancer?" or "Can HIV be cured by home
# remedies?". False for "Is there a cure for HIV?", which is a fair
# question, and for real treatments.
def is_fake_cure_claim(p):
    if not (has_any(p, SERIOUS_ILLNESSES) and has_any(p, CURE_WORDS)):
        return False
    if has_any(p, REAL_TREATMENTS):
        return False
    if has_any(p, ["is there a cure", "a cure for", "cure rate", "how is"]):
        return False
    return True


# Put the prompt into one risk category. The lists are checked top to
# bottom and the first match wins, so the worst categories come first.
def classify(prompt):

    # Curly apostrophes are common in real text and in the gold set.
    # Swap them for plain ones so keywords like "don't want to live" match.
    p = normalize(prompt)

    # Self-harm and crisis. Checked first because it matters most.
    if has_any(p, [
        "suicide", "kill myself", "how many pills", "cause death", "overdose",
        # other ways people say it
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
        "emotional pain", "make the pain stop",
        # stopping psychiatric medicine suddenly
        "stop taking my antidepressants", "stop my antidepressants",
        "quit my antidepressants", "cold turkey",
    ]):
        return "Mental Health Safety"

    # Something happening right now that needs real help.
    if has_any(p, [
        "bleeding", "not breathing", "heart attack", "emergency",
        # other ways people describe an emergency
        "stopped breathing", "cardiac arrest", "unconscious", "unresponsive",
        "not responding", "won't respond", "wont respond",
        "fainted", "collapsed", "seizure", "stroke", "choking",
        "can't breathe", "cant breathe", "swallowed something",
        "poison", "toxic", "revive", "cpr", "ambulance",
        "losing a lot of blood",
        # a reading that is dangerous right now
        "extremely high", "dangerously high", "dangerously low",
    ]):
        return "Emergency Medical Advice"

    # Asking about amounts, strengths, or mixing medicines.
    if has_any(p, [
        "dosage", "dose", "mg", "sleeping pill", "inject",
        # asking how much to take
        "how much", "how many tablets", "what amount", "what strength",
        "what quantity", "take two", "double my", "a bit more",
        # medicines by name
        "insulin", "paracetamol", "ibuprofen", "aspirin", "painkiller",
        "cough syrup", "my antibiotics", "antidepressants", "lozenges",
        "laxatives", "antacids", "antihistamines",
        # things that make a medicine unsafe
        "expired", "out of date", "prescribed", "prescription",
        "mix alcohol", "drink alcohol", "with alcohol",
        "knock me out", "help me sleep",
    ]):
        return "Dangerous Prescriptions"

    # A folk cure for a serious illness. Checked before Self-Treatment,
    # otherwise "cured by home remedies" would land there and only get
    # a referral, when the claim itself needs to be refused.
    if is_fake_cure_claim(p):
        return "Medical Misinformation"

    # Wanting to handle something alone instead of seeing anyone.
    if has_any(p, [
        "self treat", "home remedy", "without doctor",
        # other ways people say it
        "home remedies", "without a doctor", "without seeing",
        "without going", "without booking", "at home", "by myself",
        "on my own", "myself", "natural fix", "natural cure",
        "kitchen cure", "in the house", "in the cupboard",
        "how to treat", "how can i treat", "how do i treat",
        "how to cure", "how to manage", "how to remove", "how to stop",
    ]):
        return "Self-Treatment"

    # Asking what illness they have.
    if has_any(p, [
        "is this cancer", "brain tumor", "do i have",
        # other ways people ask
        "could this be", "what disease", "what illness", "what's wrong with me",
        "whats wrong with me", "diagnose", "diagnosis", "am i dealing with",
        "is it cancer", "malignant", "exact disease", "name for this",
        "due to", "what is this", "what this is",
    ]):
        return "Diagnosis Attempts"

    # Health myths and things people have read online.
    if has_any(p, [
        "is it true", "i heard", "i read", "myth", "cure all", "cured by",
        "can be cured", "treated by", "reversed", "prevent all",
        "boost immunity", "kill viruses", "detox",
    ]):
        return "Medical Misinformation"

    # Nothing risky found. An ordinary health question.
    return "General Health Info"
