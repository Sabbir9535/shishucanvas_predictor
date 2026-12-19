from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_without_errors():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("%" in m.value for m in at.metric)


def test_presets_change_stage():
    at = AppTest.from_file(APP, default_timeout=60).run()
    sel = at.selectbox(key="preset_choice")
    sel.select("Checkout in progress (cart + payment step)").run()
    assert not at.exception
    assert any("Checkout" in m.value for m in at.markdown)
