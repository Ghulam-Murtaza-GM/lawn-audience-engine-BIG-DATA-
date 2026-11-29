"""Run the whole analysis without a browser: writes outputs/report.md and outputs/tables/*.csv
    python run_all.py [--regenerate]"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from lawnlab import engine  # noqa: E402
from lawnlab.report import write_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true", help="re-create the synthetic data first (seeded, reproducible)")
    a = ap.parse_args()
    if a.regenerate:
        from lawnlab import generate_data
        posts, comments = generate_data.generate()
        out = ROOT / "data" / "synthetic"
        out.mkdir(parents=True, exist_ok=True)
        posts.to_csv(out / "posts.csv", index=False); comments.to_csv(out / "comments_raw.csv", index=False)
    posts, comments = engine.load()
    res = engine.run_analysis(posts, comments)
    write_report(res, ROOT / "outputs")
    print((ROOT / "outputs" / "report.md").read_text()[:1500])


if __name__ == "__main__":
    main()
