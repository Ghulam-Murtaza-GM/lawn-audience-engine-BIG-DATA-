"""Simulate Table A (posts) and Table B (comments) for a Lahore lawn-suit brand.

EVERYTHING produced here is synthetic (is_synthetic=True, fictional "Brand A-D").  Platforms restrict scraping and
comments are personal data, so no real records are bundled.  The generator plants known structure so that the
engine's findings can be checked against ground truth (columns starting with gen_ are that planted truth and are
never read by the engine except in the accuracy check).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEED = 42

BRANDS = {"Brand A": 1.00, "Brand B": 0.55, "Brand C": 0.35, "Brand D": 0.20}            # follower scale
FOLLOWERS = {"Instagram": 1_800_000, "TikTok": 900_000, "Facebook": 1_200_000}
PLATFORM_MIX = {"Instagram": 0.45, "TikTok": 0.25, "Facebook": 0.30}
BASE_RATE = {"Instagram": 0.034, "TikTok": 0.060, "Facebook": 0.012}                      # likes / followers (mature post)
COMMENT_RATIO = {"Instagram": 0.020, "TikTok": 0.012, "Facebook": 0.028}                 # comments / likes
VIEW_RATIO = {"Instagram": 14.0, "TikTok": 22.0, "Facebook": 11.0}                       # views / likes (video posts)
CONTENT = {   # content type: (mix, likes multiplier)
    "Reel": (0.22, 1.10), "Product photo": (0.28, 0.50), "Influencer post": (0.16, 1.65),
    "Styling video": (0.12, 1.05), "Sale announcement": (0.12, 0.80), "Eid campaign": (0.10, 1.25)}
VIDEO_TYPES = {"Reel", "Styling video", "Influencer post"}
CAMPAIGNS = {"Everyday": 0.30, "Summer Lawn": 0.20, "Eid Collection": 0.20, "11.11 Sale": 0.15, "12.12 Sale": 0.15}
ANOMALY_KINDS = ["viral", "comment_spike", "delivery_spike", "price_spike", "stockout_spike"]

# --------------------------------------------------------------------------- comment templates
# prefix: "-" complaint/negative, "+" positive, "?" none; text after.  Delivery templates starting with "~" are
# post-purchase (an existing customer), the rest are pre-purchase questions.
T = {
 "EN": {
  "price": ["Price please?", "What is the price of this suit?", "How much for the 3 piece?", "Price?", "Kindly share the price", "What's the cost?",
            "-Too expensive for lawn", "-Price is way too high"],
  "fabric": ["Is this pure cotton lawn?", "What is the fabric quality?", "Does the colour fade after wash?", "Is the dupatta chiffon or lawn?",
             "Fabric looks thin, is it see-through?", "What is the GSM of this lawn?"],
  "sizing": ["What size is available?", "Is it stitched or unstitched?", "Do you have XL?", "Size chart please", "Will medium fit a 36 bust?", "What is the shirt length?"],
  "delivery": ["How many days for delivery?", "Do you deliver to Karachi?", "Delivery charges?", "~-Ordered last week, still waiting.", "~-My parcel is late",
               "~-Tracking id is not working"],
  "discount": ["Any discount on this suit?", "Is there a sale going on?", "Any promo code?", "Will there be a discount on 12.12?",
               "Can you give a discount for 3 suits?", "Any offer on bulk order?"],
  "availability": ["Is this available in Karachi?", "Is it in stock?", "Do you have this in other colours?", "When will it be back in stock?",
                   "Available in store?", "Sold out already?"],
  "intent": ["Inbox me details", "I want to order this", "How can I order?", "Please DM the link", "Send me the order form", "I want 2 pieces"],
  "praise": ["+Very beautiful dress!", "+Love this colour", "+Stunning collection", "+Gorgeous print", "+So elegant", "+This is my favourite"],
  "other": ["First!", "Follow back please", "Who is the model?", "Which song is this?", "Visit my page", "Details?", "Info please"],
 },
 "RU": {
  "price": ["Price kya hai?", "Rate bata dein", "Kitne ka hai yeh suit?", "Qeemat kya hai", "Price batayein please", "-Price bohat zyada hai.", "-Bohat mehnga hai"],
  "fabric": ["Fabric kaisa hai?", "Kapra kaisa hai, patla to nahi?", "Kya yeh pure cotton hai?", "Rang dhone se nikal jata hai?", "Quality kaisi hai?"],
  "sizing": ["Size kya kya available hai?", "XL size hai?", "Stitched hai ya unstitched?", "Size chart bhej dein", "Length kitni hai?"],
  "delivery": ["Delivery kitne din mein hogi?", "Lahore mein delivery kitne din?", "Delivery charges kitne hain?", "~-Order kiya tha, abhi tak nahi aya",
               "~-Parcel late ho gaya", "~-Tracking nahi chal rahi"],
  "discount": ["Koi discount milega?", "Sale kab lag rahi hai?", "Discount code hai?", "3 suits pe kuch kam karein", "Offer kab tak hai?"],
  "availability": ["Karachi mein available hai?", "Stock mein hai?", "Aur colours hain?", "Kab tak wapis aayega stock?", "Store mein mil jayega?"],
  "intent": ["Inbox me details send kar dein.", "Mujhe order karna hai", "Order kaise karun?", "DM me link bhej dein", "2 suits chahiye", "Mujhe yeh chahiye, kaise mangwaun"],
  "praise": ["+Bohat khoobsurat!", "+Zabardast collection", "+Rang bohat pyara hai", "+Mashallah bohat acha", "+Lajawab design"],
  "other": ["Pehla comment", "Follow back kar dein", "Model kaun hai?", "Yeh song konsa hai?", "Meri page visit karein", "Details?"],
 },
 "UR": {
  "price": ["قیمت کیا ہے؟", "اس سوٹ کی قیمت بتائیں", "ریٹ کیا ہے", "کتنے کا ہے؟", "-بہت مہنگا ہے"],
  "fabric": ["کپڑا کیسا ہے؟", "کیا یہ خالص کاٹن ہے؟", "رنگ دھونے سے نکلتا ہے؟", "کوالٹی کیسی ہے"],
  "sizing": ["سائز کون سے دستیاب ہیں؟", "ایکس ایل سائز ہے؟", "سلا ہوا ہے یا ان سٹچڈ؟", "سائز چارٹ بھیجیں"],
  "delivery": ["ڈیلیوری کتنے دن میں ہوگی؟", "~-آرڈر کیا تھا ابھی تک نہیں آیا", "~-پارسل لیٹ ہو گیا", "~-ٹریکنگ نہیں چل رہی"],
  "discount": ["کوئی ڈسکاؤنٹ ملے گا؟", "سیل کب لگے گی؟", "آفر کب تک ہے؟", "ڈسکاؤنٹ کوڈ ہے؟"],
  "availability": ["کراچی میں دستیاب ہے؟", "اسٹاک میں ہے؟", "اور رنگ ہیں؟", "اسٹاک کب آئے گا؟"],
  "intent": ["مجھے آرڈر کرنا ہے", "ان باکس میں تفصیل بھیجیں", "آرڈر کیسے کروں؟", "مجھے دو سوٹ چاہئیں"],
  "praise": ["+بہت خوبصورت!", "+ماشاءاللہ بہت اچھا", "+زبردست کلیکشن", "+رنگ بہت پیارا ہے"],
  "other": ["پہلا کمنٹ", "فالو بیک کریں", "ماڈل کون ہے؟"],
 },
}
LANG_NAME = {"EN": "English", "RU": "Roman Urdu", "UR": "Urdu"}
LANG_MIX = {"EN": 0.40, "RU": 0.45, "UR": 0.15}
TOPIC_BASE = {"price": .14, "availability": .11, "sizing": .10, "intent": .10, "discount": .09, "delivery": .08,
              "fabric": .08, "praise": .20, "other": .10}
EMOJI = ["😍", "❤️", "🔥", "👌", "🙏", "✨"]


def topic_weights(campaign: str, content: str, kind: str | None) -> dict[str, float]:
    w = dict(TOPIC_BASE)
    if content == "Sale announcement":
        w["discount"] *= 2.5; w["price"] *= 1.6
    if campaign in ("Eid Collection",) or content == "Eid campaign":
        w["delivery"] *= 2.2; w["availability"] *= 1.3
    if campaign in ("11.11 Sale", "12.12 Sale"):
        w["delivery"] *= 2.0; w["discount"] *= 1.8
    if content in ("Reel", "Styling video"):
        w["praise"] *= 1.5; w["fabric"] *= 1.3
    if content == "Influencer post":
        w["praise"] *= 1.6; w["other"] *= 1.5
    if content == "Product photo":
        w["price"] *= 1.3; w["sizing"] *= 1.3
    if kind == "delivery_spike":
        w["delivery"] *= 7
    if kind == "price_spike":
        w["price"] *= 5
    if kind == "stockout_spike":
        w["availability"] *= 6
    return w


def _typo(s: str, rng) -> str:
    if len(s) > 6 and rng.random() < 0.5:
        i = int(rng.integers(1, len(s) - 2))
        return s[:i] + s[i + 1:]                       # drop a letter
    return s


def make_comment(rng, topic: str, lang: str, neg_delivery_p: float):
    """Return (text, language_type, topic, sentiment, purchase_intent)."""
    pool = T[lang][topic]
    if topic == "delivery":                              # complaint vs pre-purchase question
        post = [t for t in pool if t.startswith("~")]
        pre = [t for t in pool if not t.startswith("~")]
        raw = rng.choice(post) if rng.random() < neg_delivery_p else rng.choice(pre)
    else:
        raw = rng.choice(pool)
    post_purchase = raw.startswith("~")
    raw = raw.lstrip("~")
    sent = "Neutral"
    if raw.startswith("-"):
        sent, raw = "Negative", raw[1:]
    elif raw.startswith("+"):
        sent, raw = "Positive", raw[1:]
    if topic == "intent":
        intent = "Ready to buy"
    elif topic in ("praise", "other") or post_purchase or sent == "Negative" and topic == "price":
        intent = "No intent"
    else:
        intent = "Possible inquiry"
    text = raw
    # noise: a second sentence, emojis, typos -- so a keyword reader cannot be perfect
    if topic not in ("praise", "other") and rng.random() < 0.10:
        praise = T[lang]["praise"]
        p = str(rng.choice(praise)).lstrip("+")
        text = f"{p} {text}"
        if sent == "Neutral":
            sent = "Positive"
    if rng.random() < 0.08:
        text += " " + str(rng.choice(EMOJI))
    if lang != "UR":
        if rng.random() < 0.15:
            text = text.lower()
        if rng.random() < 0.06:
            text = " ".join(_typo(w, rng) for w in text.split())
    if sent == "Positive" and topic == "praise":
        intent = "No intent"
    return text, LANG_NAME[lang], topic, sent, intent


# --------------------------------------------------------------------------- generator
def generate(n_posts: int = 3000, seed: int = SEED, max_comments: int = 20):
    rng = np.random.default_rng(seed)
    brands = rng.choice(list(BRANDS), n_posts, p=_norm(BRANDS.values()))
    plats = rng.choice(list(PLATFORM_MIX), n_posts, p=_norm(PLATFORM_MIX.values()))
    contents = rng.choice(list(CONTENT), n_posts, p=_norm([v[0] for v in CONTENT.values()]))
    camps = rng.choice(list(CAMPAIGNS), n_posts, p=_norm(CAMPAIGNS.values()))
    days = np.minimum(60, 1 + rng.gamma(1.4, 9.0, n_posts)).astype(int)
    followers = np.array([FOLLOWERS[p] * BRANDS[b] for p, b in zip(plats, brands)]) * rng.lognormal(0, .08, n_posts)
    cmult = np.array([CONTENT[c][1] for c in contents])
    age = 1 - np.exp(-days / 1.6)
    rate = np.array([BASE_RATE[p] for p in plats])
    likes = followers * rate * cmult * age * rng.lognormal(0, .55, n_posts)
    ratio = np.array([COMMENT_RATIO[p] for p in plats]) * rng.lognormal(0, .35, n_posts)
    comments = likes * ratio
    shares = likes * 0.05 * rng.lognormal(0, .5, n_posts)
    views = likes * np.array([VIEW_RATIO[p] for p in plats]) * rng.lognormal(0, .35, n_posts)

    kinds = np.array([None] * n_posts, dtype=object)
    chosen = rng.choice(n_posts, 90, replace=False)
    for i, idx in enumerate(chosen):
        kinds[idx] = ANOMALY_KINDS[i % 5]
    for i in np.where(kinds == "viral")[0]:
        m = rng.uniform(6, 12)
        likes[i] *= m; shares[i] *= m * 1.2; views[i] *= m; comments[i] *= m * 0.9
    for i in np.where(kinds == "comment_spike")[0]:
        comments[i] *= rng.uniform(5, 9)

    likes, comments = np.maximum(likes, 3).round().astype(int), np.maximum(comments, 2).round().astype(int)
    shares, views = shares.round(), views.round()
    is_video = np.array([c in VIDEO_TYPES for c in contents]) | (plats == "TikTok")
    hide_shares = (plats == "Instagram") & (rng.random(n_posts) < 0.9)
    base = pd.Timestamp("2026-11-29")
    posts = pd.DataFrame({
        "post_id": [f"P{i + 1:04d}" for i in range(n_posts)], "brand": brands, "platform": plats, "campaign": camps,
        "content_type": contents, "product_category": "Lawn suit",
        "product_price_pkr": (rng.choice([3200, 3800, 4500, 5200, 6500, 8900], n_posts)),
        "followers": followers.round().astype(int), "likes": likes, "comments_count": comments,
        "shares": np.where(hide_shares, np.nan, shares), "views": np.where(is_video, views, np.nan),
        "days_since_post": days, "post_date": (base - pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d"),
        "source_url": [f"synthetic://lawnlab/seed{seed}/P{i + 1:04d}" for i in range(n_posts)],
        "collection_date": base.strftime("%Y-%m-%d"), "data_provenance": "simulated by src/lawnlab/generate_data.py",
        "is_synthetic": True, "reuse_permission": "n/a (simulated, free to share)", "gen_anomaly": kinds})
    posts["gen_anomaly"] = posts["gen_anomaly"].fillna("")

    rows = []
    cid = 0
    langs, lw = list(LANG_MIX), _norm(LANG_MIX.values())
    for r in posts.itertuples():
        n = int(min(max_comments, max(3, r.comments_count)))
        w = topic_weights(r.campaign, r.content_type, r.gen_anomaly or None)
        topics, p = list(w), _norm(w.values())
        neg_p = 0.46 if (r.campaign in ("Eid Collection", "11.11 Sale") or r.content_type == "Eid campaign") else 0.15
        if r.gen_anomaly == "delivery_spike":
            neg_p = 0.7
        for _ in range(n):
            cid += 1
            t = rng.choice(topics, p=p)
            lang = rng.choice(langs, p=lw)
            text, lt, topic, sent, intent = make_comment(rng, str(t), str(lang), neg_p)
            rows.append((r.post_id, f"C{cid:06d}", text, lt, topic, sent, intent))
    comments_df = pd.DataFrame(rows, columns=["post_id", "comment_id", "comment_text", "language_type",
                                              "gen_topic", "gen_sentiment", "gen_intent"])
    comments_df["gen_language"] = comments_df["language_type"]
    return posts, comments_df


def _norm(v):
    a = np.array(list(v), dtype=float)
    return a / a.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posts", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(ROOT / "data" / "synthetic"))
    a = ap.parse_args()
    posts, comments = generate(a.posts, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    posts.to_csv(out / "posts.csv", index=False)
    comments.to_csv(out / "comments_raw.csv", index=False, encoding="utf-8")
    print(f"wrote {len(posts)} posts and {len(comments)} comments to {out}")


if __name__ == "__main__":
    main()
