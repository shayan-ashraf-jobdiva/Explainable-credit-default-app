from streamlit.testing.v1 import AppTest

def test_predict():
    at = AppTest.from_file("app.py", default_timeout=120).run()
    at.button[0].click().run()
    assert not at.exception and len(at.metric) == 3

def test_validation():
    at = AppTest.from_file("app.py", default_timeout=120).run()
    next(n for n in at.number_input if n.label.startswith("Age")).set_value(5)
    at.button[0].click().run()
    assert at.error and not at.metric
