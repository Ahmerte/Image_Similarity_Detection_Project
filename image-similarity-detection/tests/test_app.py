"""Runs the real Streamlit app headlessly and checks every mode without a browser."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


def run():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def score(at):
    return int(at.metric[0].value.split(" / ")[0])


@pytest.mark.parametrize("example, same", [
    ("Rotated copy", True),
    ("Cropped copy", True),
    ("Copy with text added", True),
    ("Rotated, resized and cropped copy", True),
    ("Two different lighthouses", False),
    ("Unrelated photos", False),
])
def test_examples(example, same):
    at = run()
    at.selectbox[0].select(example).run()
    assert not at.exception
    assert (score(at) >= 40) == same


def test_edit_mode():
    at = run()
    at.radio[0].set_value("Edit one image").run()
    assert not at.exception
    assert score(at) >= 40
    for name, value in [("Rotate (degrees)", 90), ("Resize (%)", 50), ("Brightness", 40),
                        ("Keep after crop (%)", 70), ("JPEG quality", 20)]:
        next(s for s in at.slider if s.label == name).set_value(value)
    at.text_input[0].set_value("hello")
    at.run()
    assert not at.exception
    assert score(at) >= 40


def test_upload_mode_waits_for_files():
    at = run()
    at.radio[0].set_value("Upload two images").run()
    assert not at.exception
    assert at.info


def test_all_weights_zero_shows_message():
    at = run()
    for key in ("w_in", "w_ss", "w_hi"):
        at.slider(key=key).set_value(0.0)
    at.run()
    assert not at.exception
    assert at.error
    at.button[0].click().run()
    assert not at.error
