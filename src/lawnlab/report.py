from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_report(res: dict, out: Path):
    out = Path(out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    t = out / "tables"
    res["_labelled"].to_csv(t / "table_b_comments_labelled.csv", index=False, encoding="utf-8")
    pd.DataFrame(res["content"]["table"]).to_csv(t / "content_types.csv", index=False)
    pd.DataFrame(res["content"]["pairwise"]).to_csv(t / "content_pairwise_holm.csv", index=False)
    pd.Series(res["wants"]["topic_share"], name="share").rename_axis("topic").to_csv(t / "topic_shares.csv")
    pd.DataFrame([{**r, "reasons": " | ".join(r["reasons"])} for r in res["unusual"]["flagged"]]).to_csv(t / "unusual_posts.csv", index=False)
    pd.DataFrame([{k: v for k, v in s.items() if k not in ("languages", "examples", "top_terms")} | {"examples": " | ".join(s["examples"])}
                  for s in res["needs"]["segments"]]).to_csv(t / "audience_segments.csv", index=False)
    pd.DataFrame([{**r, "evidence": " | ".join(r["evidence"])} for r in res["recommendations"]]).to_csv(t / "recommendations.csv", index=False)

    o, c, w, u, n = res["overview"], res["content"], res["wants"], res["unusual"], res["needs"]
    L = []
    L.append("# Lawn Audience Engine — report\n")
    if o["synthetic"]:
        L.append("> **All data is simulated** (`is_synthetic=True`). Findings describe the simulator, not any real brand.\n")
    L.append(f"{o['n_posts']:,} posts · {o['n_comments']:,} comments · brands {', '.join(o['brands'])} · platforms {', '.join(o['platforms'])}\n")
    L.append("## 1. Which content attracts attention?\n")
    L.append("Engagement index = (likes + 3×comments)/followers, divided by the median of posts on the same platform and age. 1.00 = a typical post.\n")
    L.append("| Content type | Posts | Index (median) | 95% CI | Median likes | Median comments |\n|---|---|---|---|---|---|")
    for r in c["table"]:
        L.append(f"| {r['content_type']} | {r['posts']} | {r['index_median']:.2f} | {r['ci_low']:.2f}–{r['ci_high']:.2f} | {r['likes_median']:,.0f} | {r['comments_median']:,.0f} |")
    k = c["kruskal"]
    L.append(f"\nKruskal-Wallis H={k['H']:.0f}, p={k['p']:.1e}, ε²={k['epsilon2']:.2f}. Pairs significant after Holm correction (p<0.05): "
             f"{sum(p['p_holm'] < 0.05 for p in c['pairwise'])} of {len(c['pairwise'])}.\n")
    L.append("## 2. What does the audience want?\n")
    L.append("| Topic | Share of comments |\n|---|---|")
    for tpc, s in w["topic_share"].items():
        L.append(f"| {tpc} | {s:.1%} |")
    L.append("\nLanguages: " + ", ".join(f"{a} {b:.0%}" for a, b in w["language_share"].items()) + ". Intent: " +
             ", ".join(f"{a} {b:.0%}" for a, b in w["intent_share"].items()) + ".\n")
    L.append("Delivery complaints (share of delivery comments that are negative): " +
             ", ".join(f"{a} {b:.0%}" for a, b in sorted(w["delivery_negative_by_campaign"].items(), key=lambda x: -x[1])) + ".\n")
    L.append(f"## 3. Unusual posts\n\n{u['n_flagged']} of {u['n_posts']} posts flagged. Top 10:\n")
    L.append("| Post | Platform / type | Reason |\n|---|---|---|")
    for r in u["flagged"][:10]:
        L.append(f"| {r['post_id']} | {r['platform']} {r['content_type']} | {r['reasons'][0]} |")
    L.append(f"\n## 4. Audience needs ({n['k']} groups, silhouette {n['silhouette']:.2f})\n")
    L.append("| Group | Share | Dominant topic | Negative | Examples |\n|---|---|---|---|---|")
    for s in n["segments"]:
        L.append(f"| {s['name']} | {s['share']:.0%} | {s['dominant_topic']} ({s['purity']:.0%}) | {s['negative_share']:.0%} | {'; '.join(s['examples'][:2])} |")
    L.append("\n## 5. What should the team do next?\n")
    for i, r in enumerate(res["recommendations"], 1):
        L.append(f"**{i}. [{r['area']}] {r['action']}**")
        for e in r["evidence"]:
            L.append(f"- {e}")
        L.append(f"- *How to check:* {r['check']}\n")
    a = res.get("accuracy")
    if a:
        L.append("## Accuracy check against planted truth (simulated data only)\n")
        L.append(f"Topic {a['topic']:.1%} · sentiment {a['sentiment']:.1%} · intent {a['intent']:.1%} · language {a['language']:.1%}. ")
        ch = u.get("check")
        if ch:
            L.append(f"Unusual posts: found {ch['found']} of {ch['planted']} planted (recall {ch['recall']:.0%}), precision {ch['precision']:.0%}. ")
        if "check_ari" in n:
            L.append(f"Audience groups vs planted topics: adjusted Rand index {n['check_ari']:.2f}.")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
