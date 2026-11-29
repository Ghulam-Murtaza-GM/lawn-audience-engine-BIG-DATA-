"""Analysis engine: the five questions.  Pure pandas / scipy / scikit-learn; no external services."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import Normalizer

from . import topics as T

ROOT = Path(__file__).resolve().parents[2]
AGE_BINS = [0, 1, 2, 4, 9, 19, 10_000]
RNG = 7


def data_dir() -> Path:
    return Path(os.environ.get("LAWN_DATA_DIR") or ROOT / "data" / "synthetic")


def load(path: str | Path | None = None):
    d = Path(path) if path else data_dir()
    posts = pd.read_csv(d / "posts.csv")
    comments = pd.read_csv(d / "comments_raw.csv", encoding="utf-8")
    need = {"post_id", "brand", "platform", "campaign", "content_type", "likes", "comments_count", "days_since_post"}
    if need - set(posts.columns):
        raise ValueError(f"posts.csv is missing columns: {sorted(need - set(posts.columns))}")
    if not {"post_id", "comment_text"} <= set(comments.columns):
        raise ValueError("comments_raw.csv needs post_id and comment_text")
    if "followers" not in posts:
        posts["followers"] = posts.groupby(["brand", "platform"])["likes"].transform("median") / 0.03
    return posts, comments


# ------------------------------------------------------------------------------------------------ labelling
def label_comments(comments: pd.DataFrame) -> pd.DataFrame:
    """Add language_detected, topic, sentiment, purchase_intent (each distinct text is classified once)."""
    c = comments.copy()
    c["_text"] = c["comment_text"].astype(str)
    uniq = c["_text"].unique()
    lab = pd.DataFrame([T.analyse(t) for t in uniq])
    lab.insert(0, "_text", uniq)
    lab = lab.rename(columns={"language_type": "language_detected"})
    c = c.merge(lab, on="_text", how="left").drop(columns="_text")
    if "language_type" not in c.columns:                 # real data may not carry it; fall back to detection
        c["language_type"] = c["language_detected"]
    return c


# ------------------------------------------------------------------------------------------------ Q1 content
def add_engagement(posts: pd.DataFrame) -> pd.DataFrame:
    p = posts.copy()
    p["interactions"] = p["likes"] + 3 * p["comments_count"]
    p["eng_rate"] = p["interactions"] / p["followers"]
    p["age_bucket"] = pd.cut(p["days_since_post"], AGE_BINS, labels=False, include_lowest=True)
    med = p.groupby(["platform", "age_bucket"])["eng_rate"].transform("median")
    p["index"] = p["eng_rate"] / med
    return p


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def bootstrap_ci(x: np.ndarray, n: int = 1000, seed: int = RNG):
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, (n, len(x))), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def content_attention(posts: pd.DataFrame) -> dict:
    p = add_engagement(posts)
    rows = []
    for ct, g in p.groupby("content_type"):
        lo, hi = bootstrap_ci(g["index"].to_numpy())
        rows.append(dict(content_type=ct, posts=len(g), index_median=float(g["index"].median()), ci_low=lo, ci_high=hi,
                         likes_median=float(g["likes"].median()), comments_median=float(g["comments_count"].median()),
                         shares_median=float(g["shares"].median()) if g["shares"].notna().any() else None,
                         views_median=float(g["views"].median()) if g["views"].notna().any() else None,
                         shares_available=float(g["shares"].notna().mean()), views_available=float(g["views"].notna().mean())))
    table = pd.DataFrame(rows).sort_values("index_median", ascending=False).reset_index(drop=True)
    groups = [g["index"].to_numpy() for _, g in p.groupby("content_type")]
    h, pv = stats.kruskal(*groups)
    k, n = len(groups), len(p)
    eps2 = float((h - k + 1) / (n - k))
    names = sorted(p["content_type"].unique())
    pairs, ps = [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = p[p.content_type == names[i]]["index"], p[p.content_type == names[j]]["index"]
            u = stats.mannwhitneyu(a, b, alternative="two-sided")
            pairs.append((names[i], names[j], float(a.median() - b.median()))); ps.append(u.pvalue)
    adj = holm(ps)
    pairwise = [dict(a=a, b=b, median_diff=d, p_holm=pa) for (a, b, d), pa in zip(pairs, adj)]
    by_platform = (p.groupby(["platform", "content_type"])["index"].median().unstack().round(2)
                   .reset_index().to_dict("records"))
    return dict(table=table.to_dict("records"), kruskal=dict(H=float(h), p=float(pv), epsilon2=eps2, groups=k, n=n),
                pairwise=pairwise, by_platform=by_platform, posts=p)


# ------------------------------------------------------------------------------------------------ Q2 wants
def audience_wants(posts: pd.DataFrame, comments: pd.DataFrame) -> dict:
    c = comments.merge(posts[["post_id", "campaign", "content_type", "platform"]], on="post_id", how="left")
    share = c["topic"].value_counts(normalize=True)
    out = dict(n_comments=int(len(c)), topic_share={k: float(v) for k, v in share.items()},
               language_share={k: float(v) for k, v in c["language_type"].value_counts(normalize=True).items()},
               sentiment_share={k: float(v) for k, v in c["sentiment"].value_counts(normalize=True).items()},
               intent_share={k: float(v) for k, v in c["purchase_intent"].value_counts(normalize=True).items()})
    for dim in ("campaign", "content_type", "platform"):
        out[f"by_{dim}"] = (pd.crosstab(c[dim], c["topic"], normalize="index").round(4).reset_index().to_dict("records"))
    d = c[c["topic"] == "delivery"]
    out["delivery_negative_by_campaign"] = {k: float(v) for k, v in
                                             d.groupby("campaign")["sentiment"].apply(lambda s: (s == "Negative").mean()).items()}
    out["delivery_negative_overall"] = float((d["sentiment"] == "Negative").mean()) if len(d) else 0.0
    return out


# ------------------------------------------------------------------------------------------------ Q3 unusual
FEATURES = {"log_index": "engagement vs comparable posts", "log_comment_ratio": "comments per like",
            "price_share": "price questions", "delivery_share": "delivery comments", "availability_share": "availability questions",
            "discount_share": "discount requests"}
MIN_SCALE = {"log_index": 0.15, "log_comment_ratio": 0.15, "price_share": 0.07, "delivery_share": 0.07,
             "availability_share": 0.07, "discount_share": 0.07}


def robust_z(x: pd.Series, floor: float) -> pd.Series:
    med = x.median()
    mad = 1.4826 * (x - med).abs().median()
    return (x - med) / max(mad, floor)


def unusual_posts(posts_e: pd.DataFrame, comments: pd.DataFrame, z_cut: float = 3.5) -> dict:
    p = posts_e.set_index("post_id").copy()
    n = comments.groupby("post_id").size().rename("n_sampled")
    p = p.join(n)
    for t in ("price", "delivery", "availability", "discount"):
        s = comments[comments["topic"] == t].groupby("post_id").size().rename(f"{t}_share")
        p = p.join(s)
        p[f"{t}_share"] = (p[f"{t}_share"].fillna(0) / p["n_sampled"].replace(0, np.nan)).fillna(0)
    p["log_index"] = np.log(p["index"].clip(lower=1e-3))
    p["log_comment_ratio"] = np.log((p["comments_count"] + 1) / (p["likes"] + 1))
    z = pd.DataFrame(index=p.index)
    p["_grp"] = p["platform"] + "|" + p["content_type"]               # engagement: comparable = same platform and format
    p["_cgrp"] = p["campaign"] + "|" + p["content_type"]              # comment mix: also same campaign
    for f in ("log_index", "log_comment_ratio"):
        z[f] = p.groupby("_grp")[f].transform(lambda x, f=f: robust_z(x, MIN_SCALE[f]))
    pos_only = ["price_share", "delivery_share", "availability_share", "discount_share"]
    for f in pos_only:                                                  # binomial z: is this share too high for n sampled comments?
        p0 = p.groupby("_cgrp")[f].transform("mean").clip(0.04, 0.5)
        z[f] = ((p[f] - p0) / np.sqrt(p0 * (1 - p0) / p["n_sampled"].clip(lower=1))).where(p["n_sampled"] >= 8, 0.0)
    zmax = pd.concat([z[["log_index", "log_comment_ratio"]].abs(), z[pos_only]], axis=1).max(axis=1)
    X = z.clip(-8, 8).to_numpy()
    iso = IsolationForest(n_estimators=200, contamination=0.04, random_state=RNG).fit(X)
    iso_flag = iso.predict(X) == -1
    flagged = (zmax > z_cut) | (iso_flag & (zmax > 2.5))
    p["max_z"], p["flagged"] = zmax, flagged
    reasons = {}
    for pid in p.index[flagged]:
        r = []
        row, zr = p.loc[pid], z.loc[pid]
        grp = p.loc[p["_cgrp"] == row["_cgrp"]]
        if abs(zr["log_index"]) > 3:
            r.append(f"engagement is {row['index']:.1f}× that of comparable {row['content_type']}s on {row['platform']}")
        if zr["log_comment_ratio"] > 3:
            r.append(f"{row['comments_count']:,} comments for {row['likes']:,} likes (unusually many comments per like)")
        elif zr["log_comment_ratio"] < -3:
            r.append("far fewer comments per like than comparable posts")
        for t in ("delivery", "price", "availability", "discount"):
            if zr[f"{t}_share"] > 3:
                r.append(f"{row[f'{t}_share']:.0%} of sampled comments are about {t} (usual: {grp[f'{t}_share'].median():.0%})")
        reasons[pid] = r or ["combination of features unlike comparable posts (isolation forest)"]
    out_rows = []
    for pid in p.index[flagged]:
        row = p.loc[pid]
        out_rows.append(dict(post_id=pid, brand=row["brand"], platform=row["platform"], campaign=row["campaign"],
                             content_type=row["content_type"], likes=int(row["likes"]), comments=int(row["comments_count"]),
                             index=round(float(row["index"]), 2), max_z=round(float(row["max_z"]), 1), reasons=reasons[pid]))
    out_rows.sort(key=lambda r: -r["max_z"])
    res = dict(n_flagged=int(flagged.sum()), n_posts=int(len(p)), flagged=out_rows, z_cut=z_cut)
    if "gen_anomaly" in p.columns:
        truth = p["gen_anomaly"].fillna("") != ""
        tp = int((truth & flagged).sum())
        res["check"] = dict(planted=int(truth.sum()), found=tp, recall=tp / max(1, int(truth.sum())),
                            precision=tp / max(1, int(flagged.sum())),
                            by_kind={k: float((flagged[p["gen_anomaly"] == k]).mean()) for k in p["gen_anomaly"].dropna().unique() if k})
    return res


# ------------------------------------------------------------------------------------------------ Q4 needs
def audience_needs(comments: pd.DataFrame, posts: pd.DataFrame, k_range=range(6, 13), seed: int = RNG) -> dict:
    c = comments.reset_index(drop=True)
    texts = c["comment_text"].astype(str).map(T.concept_text)
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, token_pattern=r"(?u)[\w']+")
    X = tf.fit_transform(texts)
    Z = Normalizer().fit_transform(TruncatedSVD(40, random_state=seed).fit_transform(X))
    rng = np.random.default_rng(seed)
    samp = rng.choice(len(c), min(6000, len(c)), replace=False)
    best = None
    scores = {}
    for k in k_range:
        km = KMeans(k, n_init=3, random_state=seed).fit(Z)
        s = float(silhouette_score(Z[samp], km.labels_[samp]))
        scores[k] = s
        if best is None or s > best[0]:
            best = (s, k, km)
    _, k, km = best
    c["cluster"] = km.labels_
    c = c.merge(posts[["post_id", "campaign", "content_type", "platform"]], on="post_id", how="left")
    overall_camp = c["campaign"].value_counts(normalize=True)
    segs = []
    for cl, g in c.groupby("cluster"):
        tshare = g["topic"].value_counts(normalize=True)
        dom, dshare = tshare.index[0], float(tshare.iloc[0])
        neg = float((g["sentiment"] == "Negative").mean())
        post_pur = float(g["comment_text"].astype(str).str.contains(T.POST_PURCHASE).mean())
        camp = g["campaign"].value_counts(normalize=True)
        lift = (camp / overall_camp).sort_values(ascending=False)
        segs.append(dict(cluster=int(cl), size=int(len(g)), share=float(len(g) / len(c)), dominant_topic=dom, purity=dshare,
                         negative_share=neg, post_purchase_share=post_pur,
                         ready_to_buy=float((g["purchase_intent"] == "Ready to buy").mean()),
                         inquiry=float((g["purchase_intent"] == "Possible inquiry").mean()),
                         top_campaign=str(lift.index[0]), top_campaign_lift=float(lift.iloc[0]),
                         languages={a: float(b) for a, b in g["language_type"].value_counts(normalize=True).items()},
                         examples=[str(x) for x in g["comment_text"].astype(str).value_counts().head(4).index],
                         top_terms=_top_terms(tf, X, g.index.to_numpy())))
    names = {"price": "Price-focused shoppers", "discount": "Discount seekers", "delivery": "Delivery-concerned shoppers",
             "availability": "Availability askers", "purchase intent": "Ready-to-buy leads", "fabric": "Fabric & quality askers",
             "sizing": "Size & fit askers", "praise": "Fans (praise)", "other": "Chatter / off-topic"}
    used = {}
    for s in sorted(segs, key=lambda s: -s["size"]):
        base = names.get(s["dominant_topic"], s["dominant_topic"])
        used[base] = used.get(base, 0) + 1
        s["name"] = base if used[base] == 1 else f"{base} ({_dominant_lang(s)}-heavy)"
    segs.sort(key=lambda s: -s["size"])
    res = dict(k=int(k), silhouette=scores[k], silhouette_by_k={int(a): float(b) for a, b in scores.items()}, segments=segs)
    if "gen_topic" in c.columns:
        truth = c["gen_topic"].replace({"intent": "purchase intent"})
        res["check_ari"] = float(adjusted_rand_score(truth, c["cluster"]))
    res["_labels"] = c["cluster"].to_numpy()
    return res


def _dominant_lang(s):
    return max(s["languages"], key=s["languages"].get)


def _top_terms(tf, X, idx, n=6):
    m = np.asarray(X[idx].mean(axis=0)).ravel()
    vocab = np.array(tf.get_feature_names_out())
    out = [w for w in vocab[np.argsort(-m)[:n * 3]] if not w.startswith("__")]
    return out[:n]


# ------------------------------------------------------------------------------------------------ accuracy
def accuracy_check(comments: pd.DataFrame) -> dict | None:
    if "gen_topic" not in comments.columns:
        return None
    t = comments["gen_topic"].replace({"intent": "purchase intent"})
    return dict(topic=float((comments["topic"] == t).mean()), sentiment=float((comments["sentiment"] == comments["gen_sentiment"]).mean()),
                intent=float((comments["purchase_intent"] == comments["gen_intent"]).mean()),
                language=float((comments["language_detected"] == comments["gen_language"]).mean()))


# ------------------------------------------------------------------------------------------------ everything
def run_analysis(posts: pd.DataFrame, comments: pd.DataFrame) -> dict:
    lab = label_comments(comments)
    q1 = content_attention(posts)
    pe = q1.pop("posts")
    q2 = audience_wants(posts, lab)
    q3 = unusual_posts(pe, lab)
    q4 = audience_needs(lab, posts)
    labels = q4.pop("_labels")
    lab["cluster"] = labels
    res = dict(overview=dict(n_posts=int(len(posts)), n_comments=int(len(lab)),
                             synthetic=bool(posts.get("is_synthetic", pd.Series([False])).all()),
                             brands=sorted(posts["brand"].unique().tolist()), platforms=sorted(posts["platform"].unique().tolist())),
               content=q1, wants=q2, unusual=q3, needs=q4, accuracy=accuracy_check(lab))
    from .recommend import recommend
    res["recommendations"] = recommend(res)
    res["_labelled"] = lab
    res["_posts"] = pe
    return res
