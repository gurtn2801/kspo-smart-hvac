from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_all_dashboard_pages_render_without_exception():
    for page in ("home", "simulation", "optimization", "prediction"):
        app = AppTest.from_file(APP, default_timeout=30)
        app.query_params["page"] = page
        app.run()
        assert not app.exception, page
