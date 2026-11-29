"""Start the web app:  python run_app.py   ->  http://127.0.0.1:5000
Use your own data with:  LAWN_DATA_DIR=data/real python run_app.py"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from lawnlab.app import create_app  # noqa: E402

if __name__ == "__main__":
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")), threaded=True)
