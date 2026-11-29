"""Rule-based comment understanding for English, Roman Urdu and Urdu-script comments.

No training labels are needed: transparent keyword/phrase weights per topic, a tiny sentiment lexicon and purchase-intent
rules.  Written while looking at the simulated language -- see the accuracy caveat in the README.
"""
from __future__ import annotations

import re
import unicodedata

TOPICS = ["price", "fabric", "sizing", "delivery", "discount", "availability", "purchase intent", "praise", "other"]
TOPIC_LABEL = {"price": "Price inquiry", "fabric": "Fabric quality", "sizing": "Sizing", "delivery": "Delivery",
               "discount": "Discount request", "availability": "Availability", "purchase intent": "Purchase intent",
               "praise": "Praise", "other": "Other / chatter"}

# (pattern, weight).  Patterns are regexes over normalised text.
LEX: dict[str, list[tuple[str, int]]] = {
    "delivery": [(r"deliver", 3), (r"parcel", 3), (r"tracking", 3), (r"courier", 3), (r"still waiting", 3), (r"\blate\b", 3),
                 (r"abhi tak", 3), (r"nahi (?:aya|ayi|aaya|chal)", 3), (r"ڈیلیوری", 3), (r"پارسل", 3), (r"ٹریکنگ", 3),
                 (r"لیٹ", 3), (r"ابھی تک", 3), (r"kitne din", 2), (r"how many days", 2), (r"ordered last", 2)],
    "price": [(r"\bprice", 2), (r"\bprise\b", 2), (r"\brate\b", 2), (r"\bcost", 2), (r"how much", 2), (r"kitne ka", 3), (r"qeemat", 2),
              (r"kitna\b", 2), (r"expensive", 2), (r"mehnga", 2), (r"zyada hai", 2), (r"too high", 2), (r"قیمت", 2), (r"ریٹ", 2),
              (r"کتنے کا", 3), (r"مہنگا", 2)],
    "discount": [(r"discount", 3), (r"\bsale\b", 2), (r"\boffer", 2), (r"promo", 3), (r"kam kar", 3), (r"\bcode\b", 1),
                 (r"ڈسکاؤنٹ", 3), (r"سیل", 3), (r"آفر", 3)],
    "availability": [(r"available", 3), (r"in stock", 3), (r"stock", 2), (r"sold out", 3), (r"in store", 2), (r"other colou?rs", 3),
                     (r"aur colou?rs", 3), (r"mil jayega", 3), (r"wapis", 2), (r"دستیاب", 3), (r"اسٹاک", 3), (r"اور رنگ", 3)],
    "sizing": [(r"\bsize", 3), (r"stitched", 3), (r"\bxl\b", 3), (r"\blength", 2), (r"\bbust\b", 3), (r"chart", 2), (r"سائز", 3),
               (r"سلا", 3), (r"ایکس ایل", 3), (r"\bfit", 1)],
    "fabric": [(r"fabric", 3), (r"kapra", 3), (r"cotton", 3), (r"chiffon", 3), (r"\bgsm\b", 3), (r"quality", 2), (r"\bfade", 3),
               (r"dhone", 3), (r"see-?through", 3), (r"patla", 3), (r"کپڑا", 3), (r"کاٹن", 3), (r"کوالٹی", 3), (r"دھونے", 3),
               (r"\bthin\b", 2), (r"\bwash", 2)],
    "purchase intent": [(r"inbox", 3), (r"\bdm\b", 3), (r"\bi want\b", 3), (r"want to order", 3), (r"how (?:can i|to) order", 3),
                        (r"order kaise", 3), (r"order karna", 3), (r"chahiye|chahie", 3), (r"mangwaun", 3), (r"order form", 3),
                        (r"ان باکس", 3), (r"آرڈر کرنا", 3), (r"آرڈر کیسے", 3), (r"چاہئیں|چاہیے", 3), (r"send me", 2), (r"\border\b", 1)],
    "praise": [(r"beautiful", 1), (r"\blove\b", 1), (r"stunning", 1), (r"gorgeous", 1), (r"elegant", 1), (r"favou?rite", 1),
               (r"khoobsurat", 1), (r"zabardast", 1), (r"mashallah", 1), (r"lajawab", 1), (r"pyara", 1), (r"\bacha\b", 1),
               (r"خوبصورت", 1), (r"ماشاءاللہ", 1), (r"زبردست", 1), (r"پیارا", 1), (r"اچھا", 1)],
}
PRIORITY = ["delivery", "purchase intent", "discount", "price", "availability", "sizing", "fabric", "praise"]
_COMPILED = {t: [(re.compile(p), w) for p, w in pats] for t, pats in LEX.items()}

NEG = [r"too expensive", r"too high", r"zyada hai", r"mehnga", r"still waiting", r"\blate\b", r"not working", r"nahi chal", r"nahi (?:aya|ayi|aaya)",
       r"مہنگا", r"نہیں آیا", r"لیٹ", r"نہیں چل", r"worst", r"fake", r"disappoint", r"kharab", r"bad quality"]
POS = [r"beautiful", r"\blove\b", r"stunning", r"gorgeous", r"elegant", r"favou?rite", r"khoobsurat", r"zabardast", r"mashallah",
       r"lajawab", r"pyara", r"\bacha\b", r"خوبصورت", r"ماشاءاللہ", r"زبردست", r"پیارا", r"اچھا"]
_NEG = [re.compile(p) for p in NEG]
_POS = [re.compile(p) for p in POS]
POST_PURCHASE = re.compile(r"ordered|order kiya|آرڈر کیا تھا|still waiting|\blate\b|tracking|parcel|پارسل|ٹریکنگ|لیٹ|nahi chal|abhi tak|ابھی تک")

# Roman-Urdu marker words (function words that are not English)
RU_WORDS = set("hai hain hogi hoga kya kaisa kaisi kitne kitna kab kaun mein me ka ki ke se ko nahi nahin bohat bahut zyada acha "
               "chahiye karna karun kar dein den bhej bata batayein milega aur wapis abhi tak yeh ye mujhe koi pe tha raha rahi "
               "lag lagi din kapra rang mashallah zabardast khoobsurat mangwaun".split())
EN_WORDS = set("the is are this that what how much do you have any please for in of to and or it a i me my can will when send "
               "price size stock available delivery discount order want love very".split())
_URDU = re.compile(r"[؀-ۿ]")
_TOKEN = re.compile(r"[a-z0-9']+")


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = t.replace("ي", "ی").replace("ك", "ک").replace("ۃ", "ہ")
    t = re.sub(r"[^\w\s'.\-?]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def detect_language(text: str) -> str:
    t = normalise(text)
    if len(_URDU.findall(t)) >= 2:
        return "Urdu"
    toks = _TOKEN.findall(t)
    ru, en = sum(w in RU_WORDS for w in toks), sum(w in EN_WORDS for w in toks)
    return "Roman Urdu" if ru > en or (ru >= 1 and ru == en and len(toks) > 2) else "English"


def classify_topic(text: str) -> str:
    t = normalise(text)
    scores = {}
    for topic, pats in _COMPILED.items():
        s = sum(w for rx, w in pats if rx.search(t))
        if s:
            scores[topic] = s
    if not scores:
        return "other"
    best = max(scores.values())
    # a question-style comment beats praise that merely decorates it
    tied = [x for x in PRIORITY if scores.get(x) == best]
    if "praise" in scores and best <= 1 and len(scores) == 1:
        return "praise"
    return tied[0]


def classify_sentiment(text: str) -> str:
    t = normalise(text)
    neg, pos = sum(bool(rx.search(t)) for rx in _NEG), sum(bool(rx.search(t)) for rx in _POS)
    return "Negative" if neg > pos else "Positive" if pos > neg else "Neutral"


def classify_intent(text: str, topic: str, sentiment: str) -> str:
    t = normalise(text)
    if topic == "purchase intent":
        return "Ready to buy"
    if topic in ("praise", "other"):
        return "No intent"
    if POST_PURCHASE.search(t) or (sentiment == "Negative" and topic == "price"):
        return "No intent"
    return "Possible inquiry"


def analyse(text: str) -> dict:
    topic = classify_topic(text)
    sent = classify_sentiment(text)
    return {"language_type": detect_language(text), "topic": topic, "sentiment": sent,
            "purchase_intent": classify_intent(text, topic, sent)}


# concept tokens: the same idea in any language becomes one token, so clustering groups across languages
CONCEPTS = {t: " ".join(f"__{t.replace(' ', '_')}__" for _ in range(2)) for t in LEX}


def concept_text(text: str) -> str:
    """Normalised text plus one concept token per matched topic (weighted), for TF-IDF clustering."""
    t = normalise(text)
    extra = []
    for topic, pats in _COMPILED.items():
        hits = sum(w for rx, w in pats if rx.search(t))
        if hits:
            extra.append((CONCEPTS[topic] + " ") * min(hits, 4))
    return t + " " + " ".join(extra)
