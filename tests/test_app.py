"""The app starts, runs the demo and shows the evidence page without errors."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_demo_run():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception
    next(b for b in at.sidebar.button if b.label == "Run forecast").click().run()
    assert not at.exception and not at.error
    fc, _ = at.session_state["result"]
    assert fc.best == "LightGBM" and len(fc.future) == 36 * 4


def test_evidence_page():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Evidence on real data").run()
    assert not at.exception and at.title[0].value == "Results on real data"
