"""Regenerate docs/screens/*.png (needs playwright + Chrome/Chromium):  python scripts/screenshots.py"""
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screens"
TABS = [("content", "1_content"), ("wants", "2_wants"), ("unusual", "3_unusual"), ("needs", "4_needs"), ("recs", "5_recs"), ("try", "6_try")]


def chrome():
    return next((p for p in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser") if os.path.exists(p)), None)


def main():
    from playwright.sync_api import sync_playwright
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    proc = subprocess.Popen([sys.executable, "run_app.py"], cwd=ROOT, env={**os.environ, "PORT": str(port)})
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meta", timeout=30); break
            except Exception:
                time.sleep(1)
        OUT.mkdir(parents=True, exist_ok=True)
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=chrome(), args=["--no-sandbox"]) if chrome() else p.chromium.launch()
            pg = b.new_page(viewport={"width": 1180, "height": 820})
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            for tab, name in TABS:
                if not pg.url.startswith("http"):
                    pg.goto(f"http://127.0.0.1:{port}/")
                    pg.wait_for_selector("main .card", timeout=60000)
                pg.click(f'#tabs button[data-tab="{tab}"]')
                pg.wait_for_selector("main .card", timeout=60000)
                pg.wait_for_timeout(1200)
                pg.screenshot(path=str(OUT / f"{name}.png"), full_page=(tab in ("wants", "needs", "recs")))
            b.close()
        assert not errors, errors
        print("wrote", sorted(p.name for p in OUT.glob("*.png")))
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
