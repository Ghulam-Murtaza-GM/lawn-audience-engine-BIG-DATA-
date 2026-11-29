"""Turn the analysis results into evidence-carrying recommendations for the marketing team.
Every recommendation says what to do, why (numbers from the data) and how to check that it worked."""
from __future__ import annotations

import math

from scipy import stats


def sample_size_two_proportions(p1: float, rel_lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Visitors/impressions needed per arm to detect a relative lift in a rate (two-sided z-test)."""
    p2 = p1 * (1 + rel_lift)
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    n = ((za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (p2 - p1) ** 2
    return int(math.ceil(n))


def _pct(x):
    return f"{100 * x:.0f}%"


def recommend(res: dict) -> list[dict]:
    recs = []
    syn = res["overview"].get("synthetic")
    tag = " (simulated data)" if syn else ""
    content = res["content"]["table"]
    kw = res["content"]["kruskal"]
    wants, needs, unusual = res["wants"], res["needs"], res["unusual"]
    top, bottom = content[0], content[-1]
    sig = kw["p"] < 0.01

    recs.append(dict(area="Content", priority=1,
        action=f"Shift budget and creator time towards {top['content_type'].lower()}s; fix or de-prioritise {bottom['content_type'].lower()}s.",
        evidence=[f"{top['content_type']}: {top['index_median']:.2f}× a typical post on the same platform (95% CI {top['ci_low']:.2f}–{top['ci_high']:.2f}), n={top['posts']}",
                  f"{bottom['content_type']}: {bottom['index_median']:.2f}× (CI {bottom['ci_low']:.2f}–{bottom['ci_high']:.2f}), n={bottom['posts']}",
                  f"Kruskal-Wallis across content types: p={kw['p']:.1e}, effect size ε²={kw['epsilon2']:.2f}" + ("" if sig else " (not significant: treat as a hint)")],
        check="Run the next two weekly drops with a 50/50 split of the top and bottom formats and compare the engagement index." + tag))

    ts = wants["topic_share"]
    if ts.get("price", 0) + ts.get("discount", 0) > 0.15:
        recs.append(dict(area="Promotions", priority=1,
            action="Put the price (and any ongoing offer) in the first line of every caption and pin it; answer 'price?' comments with a template reply.",
            evidence=[f"Price questions are {_pct(ts.get('price', 0))} and discount requests {_pct(ts.get('discount', 0))} of all comments",
                      f"Price/discount-focused groups: " + ", ".join(f"{s['name']} ({_pct(s['share'])})" for s in needs["segments"] if s["dominant_topic"] in ("price", "discount"))],
            check="Track the share of 'price?' comments per post before/after; it should fall."))

    dn = wants["delivery_negative_by_campaign"]
    if dn:
        worst = max(dn, key=dn.get)
        recs.append(dict(area="Customer service", priority=1,
            action=f"Before and during {worst}: pin a delivery-times FAQ, add live tracking links, and staff a reply desk for 'where is my order' comments.",
            evidence=[f"{_pct(wants['delivery_negative_overall'])} of delivery comments are complaints overall; in {worst} it is {_pct(dn[worst])}",
                      f"Delivery is {_pct(ts.get('delivery', 0))} of all comments"],
            check="Complaint share among delivery comments in the next campaign vs this one; target at least a third lower."))

    rtb = [s for s in needs["segments"] if s["dominant_topic"] == "purchase intent"]
    leads = wants["intent_share"].get("Ready to buy", 0)
    recs.append(dict(area="Sales follow-up", priority=1,
        action="DM every 'ready to buy' commenter within the hour with the product link and payment/COD options.",
        evidence=[f"{_pct(leads)} of comments are ready-to-buy signals (about {int(leads * wants['n_comments']):,} in this sample)"
                  + (f"; segment '{rtb[0]['name']}' is {_pct(rtb[0]['share'])} of comments" if rtb else "")],
        check="Count DM-to-order conversion for a week; compare with leads that were not contacted (hold out 20%)."))

    av = ts.get("availability", 0)
    if av > 0.06:
        recs.append(dict(area="Content", priority=2,
            action="Add 'available sizes / colours / cities' to captions and a 'notify me' link; post a restock story when a hot item returns.",
            evidence=[f"Availability questions are {_pct(av)} of comments", f"Sizing questions are {_pct(ts.get('sizing', 0))}"],
            check="Share of availability/sizing comments per post."))

    lang = wants["language_share"]
    ru = lang.get("Roman Urdu", 0) + lang.get("Urdu", 0)
    recs.append(dict(area="Customer service", priority=2,
        action="Write replies and FAQs in Roman Urdu (with English product terms); keep an Urdu-script template for key answers.",
        evidence=[f"{_pct(ru)} of comments are Roman Urdu or Urdu script (Roman Urdu {_pct(lang.get('Roman Urdu', 0))}, Urdu {_pct(lang.get('Urdu', 0))})"],
        check="Reply-to-resolution time and follow-up question rate."))

    fb = ts.get("fabric", 0)
    if fb > 0.05:
        recs.append(dict(area="Content", priority=3,
            action="Add a fabric close-up and wash-test clip to every launch (GSM, 'does not fade', see-through test).",
            evidence=[f"Fabric/quality questions are {_pct(fb)} of comments"], check="Share of fabric questions on posts that carry the clip vs not."))

    if unusual["n_flagged"]:
        fl = unusual["flagged"][:5]
        recs.append(dict(area="Campaign review", priority=2,
            action=f"Review the {unusual['n_flagged']} flagged posts; start with " + ", ".join(f["post_id"] for f in fl) + ". Copy what made viral posts work; fix what caused complaint spikes.",
            evidence=[f"{f['post_id']} ({f['platform']} {f['content_type']}): {f['reasons'][0]}" for f in fl[:3]],
            check="Re-run the detector after each campaign; the flagged list is a to-investigate list, not proof of cause."))

    base = max(0.01, wants["intent_share"].get("Possible inquiry", 0.2) / 10)
    n = sample_size_two_proportions(base, 0.20)
    recs.append(dict(area="Campaign testing", priority=2,
        action="A/B test the caption opener (price-first vs story-first) on the same content type and time slot, equal budget.",
        evidence=[f"To detect a 20% relative lift on a {base:.1%} click-through-to-inquiry rate (α=0.05, power 80%) you need about {n:,} impressions per arm"],
        check="Stop only after the planned sample is reached; use a two-proportion z-test."))

    disc = [s for s in needs["segments"] if s["dominant_topic"] == "discount"]
    if disc:
        s = disc[0]
        recs.append(dict(area="Promotions", priority=3,
            action=f"Use targeted offers (bundle '3 suits' deal, code in DM) for '{s['name']}' rather than blanket discounts.",
            evidence=[f"{s['name']}: {_pct(s['share'])} of comments, most over-represented in {s['top_campaign']} ({s['top_campaign_lift']:.1f}× its overall share)"],
            check="Margin per order for DM-code orders vs site-wide sale orders."))
    recs.sort(key=lambda r: r["priority"])
    return recs
