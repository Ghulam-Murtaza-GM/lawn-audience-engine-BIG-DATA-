import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lawnlab import engine, generate_data, topics  # noqa: E402
from lawnlab.recommend import sample_size_two_proportions  # noqa: E402


@pytest.fixture(scope="module")
def small():
    return generate_data.generate(n_posts=600, seed=3)


@pytest.fixture(scope="module")
def analysed(small):
    return engine.run_analysis(*small)


def test_generator_schema_and_flags(small):
    posts, comments = small
    assert len(posts) == 600 and len(comments) > 5000
    assert posts["is_synthetic"].all()
    assert {"source_url", "collection_date", "data_provenance", "reuse_permission"} <= set(posts.columns)
    assert posts["post_id"].is_unique
    assert set(comments["post_id"]) <= set(posts["post_id"])


def test_generator_reproducible():
    a, ca = generate_data.generate(n_posts=120, seed=11)
    b, cb = generate_data.generate(n_posts=120, seed=11)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ca, cb)


def test_generator_has_missing_values_and_planted_anomalies(small):
    posts, _ = small
    assert posts["views"].isna().any() and posts["shares"].isna().any()
    assert posts["gen_anomaly"].notna().any()


@pytest.mark.parametrize("text,lang", [
    ("Beautiful fabric, loved it", "English"),
    ("Delivery kitne din mein hogi?", "Roman Urdu"),
    ("یہ کتنے کا ہے", "Urdu"),
])
def test_language_detection(text, lang):
    assert topics.detect_language(text) == lang


@pytest.mark.parametrize("text,topic", [
    ("Delivery kitne din mein hogi?", "delivery"),
    ("price kitni hai?", "price"),
    ("Is there any discount on this?", "discount"),
    ("Is this in large size?", "sizing"),
])
def test_topic_examples(text, topic):
    assert topics.analyse(text)["topic"] == topic


def test_intent_and_sentiment():
    assert topics.analyse("I want to buy this, inbox me please")["purchase_intent"] != "No intent"
    assert topics.analyse("Very bad quality, never again")["sentiment"] == "Negative"
    assert topics.analyse("Love this, so pretty")["sentiment"] == "Positive"


def test_engagement_index_median_is_about_one(small):
    pe = engine.add_engagement(small[0])
    med = pe.groupby("platform")["index"].median()
    assert ((med > 0.8) & (med < 1.25)).all()


def test_holm_is_monotone_and_bounded():
    p = [0.001, 0.01, 0.04, 0.5]
    adj = engine.holm(p)
    assert all(a >= b for a, b in zip(adj, p))
    assert max(adj) <= 1.0
    assert adj[0] == pytest.approx(0.004)


def test_content_effect_detected(analysed):
    c = analysed["content"]
    assert c["kruskal"]["p"] < 1e-6
    assert c["kruskal"]["epsilon2"] > 0.05
    names = [r["content_type"] for r in c["table"]]
    assert names[0] == "Influencer post" or "Influencer post" in names[:2]


def test_planted_anomalies_mostly_found(analysed):
    u = analysed["unusual"]
    assert u["check"]["recall"] > 0.5
    assert u["n_flagged"] > 0


def test_clusters_in_range_and_recover_topics(analysed):
    n = analysed["needs"]
    assert 6 <= n["k"] <= 12
    assert n["check_ari"] > 0.5


def test_recommendations_carry_evidence(analysed):
    recs = analysed["recommendations"]
    assert len(recs) >= 6
    for r in recs:
        assert r["action"] and r["evidence"] and r["check"]


def test_accuracy_check_present_for_synthetic(analysed):
    acc = analysed["accuracy"]
    assert all(acc[k] > 0.85 for k in ("topic", "sentiment", "intent"))


def test_sample_size_sanity():
    n = sample_size_two_proportions(0.10, 0.20)
    assert 3000 < n < 8000
    assert sample_size_two_proportions(0.10, 0.40) < n


def test_loader_rejects_bad_files(tmp_path):
    pd.DataFrame({"post_id": ["a"]}).to_csv(tmp_path / "posts.csv", index=False)
    pd.DataFrame({"post_id": ["a"], "comment_text": ["x"]}).to_csv(tmp_path / "comments_raw.csv", index=False)
    with pytest.raises(ValueError):
        engine.load(tmp_path)


def test_api(tmp_path):
    from lawnlab.app import create_app
    posts, comments = generate_data.generate(n_posts=400, seed=5)
    posts.to_csv(tmp_path / "posts.csv", index=False)
    comments.to_csv(tmp_path / "comments_raw.csv", index=False)
    client = create_app(str(tmp_path)).test_client()
    for url in ("/", "/web/app.js", "/api/meta", "/api/content", "/api/wants", "/api/unusual", "/api/needs", "/api/recommendations"):
        assert client.get(url).status_code == 200, url
    r = client.post("/api/classify", json={"text": "Delivery kitne din mein hogi?"})
    assert r.status_code == 200 and r.get_json()["topic"] == "delivery"
    assert client.post("/api/classify", json={"text": "  "}).status_code == 400
