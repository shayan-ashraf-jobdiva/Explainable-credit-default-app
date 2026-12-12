from streamlit.testing.v1 import AppTest


def fresh():
    return AppTest.from_file("app.py", default_timeout=180).run()


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()


def test_assess_typical():
    at = fresh()
    click(at, "Assess customer")
    assert not at.exception and len(at.metric) == 3 and len(at.tabs) == 3 and len(at.dataframe) == 1


def test_examples():
    at = fresh()
    click(at, "Example: high risk")
    assert not at.exception and at.error and "Higher risk" in at.error[0].value
    click(at, "Example: reliable payer")
    assert at.success and "Lower risk" in at.success[0].value


def test_validation():
    at = fresh()
    at.number_input(key="in_AGE").set_value(5)
    click(at, "Assess customer")
    assert at.error and not at.metric


def test_results_page():
    at = fresh()
    at.sidebar.radio[0].set_value("Model results (analysts)").run()
    assert not at.exception and len(at.dataframe) == 6
