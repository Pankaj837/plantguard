"""The demo page on the small bundle in this folder: no data download, no GPU.

Run:  pip install -r demo/requirements.txt   then   streamlit run demo/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.plantguard.app import page  # noqa: E402

page(small=True)
