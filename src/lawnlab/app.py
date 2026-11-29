"""Flask app: serves web/ and a small JSON API over the analysis results."""
from __future__ import annotations

import threading
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory

from . import engine
from . import topics as T

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"


def create_app(data_dir: str | None = None) -> Flask:
    app = Flask(__name__, static_folder=None)
    state = {"res": None}
    lock = threading.Lock()

    def results():
        with lock:
            if state["res"] is None:
                posts, comments = engine.load(data_dir)
                res = engine.run_analysis(posts, comments)
                p = res["_posts"]
                flagged = {r["post_id"] for r in res["unusual"]["flagged"]}
                res["_points"] = [dict(id=r.post_id, x=round(float(r.index), 3), y=round(float(r.comments_count / max(1, r.likes)), 4),
                                       t=r.content_type, f=r.post_id in flagged) for r in p.itertuples()]
                state["res"] = res
            return state["res"]

    @app.get("/")
    def index():
        return send_from_directory(WEB, "index.html")

    @app.get("/web/<path:name>")
    def static_files(name):
        return send_from_directory(WEB, name)

    @app.get("/api/meta")
    def meta():
        r = results()
        return jsonify(overview=r["overview"], accuracy=r["accuracy"], topic_labels=T.TOPIC_LABEL)

    @app.get("/api/content")
    def content():
        return jsonify(results()["content"])

    @app.get("/api/wants")
    def wants():
        return jsonify(results()["wants"])

    @app.get("/api/unusual")
    def unusual():
        r = results()
        return jsonify(dict(r["unusual"], points=r["_points"]))

    @app.get("/api/needs")
    def needs():
        return jsonify(results()["needs"])

    @app.get("/api/recommendations")
    def recs():
        return jsonify(results()["recommendations"])

    @app.post("/api/classify")
    def classify():
        text = (request.get_json(silent=True) or {}).get("text", "")
        if not isinstance(text, str) or not text.strip():
            abort(400, "text is required")
        a = T.analyse(text[:500])
        segs = results()["needs"]["segments"]
        seg = next((s for s in segs if s["dominant_topic"] == a["topic"]), None)
        return jsonify(dict(a, topic_label=T.TOPIC_LABEL[a["topic"]], segment=seg["name"] if seg else None))

    @app.errorhandler(400)
    def bad(e):
        return jsonify(error=str(e.description)), 400

    return app
