from pathlib import Path
import pytest

pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest


def test_beginner_interface_renders_and_changes_geometry():
    app = AppTest.from_file(str(Path(__file__).parents[1] / 'app.py'), default_timeout=30).run()
    assert not app.exception
    assert len(app.tabs) == 4
    assert app.button[0].label == 'Estimate with the model'
    app.slider[0].set_value(3.0).run()
    assert not app.exception
    assert app.slider[0].value == 3.0
