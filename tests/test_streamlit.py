"""Exercise the actual Streamlit script against the offline FastAPI test client."""
from pathlib import Path
from urllib.parse import urlsplit

from streamlit.testing.v1 import AppTest


def test_streamlit_requirements_analysis_and_document_generation(client, coord, monkeypatch):
    coord.ingest_file("sample_docs/requirements_review.md", "PRD")

    class Response:
        def __init__(self, response):
            self.status_code = response.status_code
            self.response, self.ok, self.text = response, response.is_success, response.text
        def json(self):
            return self.response.json()
        def raise_for_status(self):
            self.response.raise_for_status()

    monkeypatch.setattr("requests.get", lambda url, **kwargs: Response(client.get(urlsplit(url).path)))
    monkeypatch.setattr("requests.post", lambda url, **kwargs: Response(client.post(urlsplit(url).path, json=kwargs.get("json"))))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app_streamlit.py"), default_timeout=30).run()
    app.text_input[0].set_value("teacher")
    app.text_input[1].set_value("lesson-secret")
    app.button[0].click().run()
    assert not app.exception
    app.selectbox(key="extract_doc").select("requirements_review.md").run()
    app.button(key="extract_requirements").click().run()
    assert not app.exception
    report = app.session_state["requirements_report"]
    assert len(report["requirements"]) == 13 and report["findings"]
    original = report["requirements"]
    app.button(key="analyze_requirements").click().run()
    assert not app.exception and app.session_state["requirements_report"]["requirements"] == original
    app.radio(key="generate_mode").set_value("Complete documents").run()
    app.selectbox(key="generate_doc").select("requirements_review.md").run()
    app.button(key="generate_run").click().run()
    assert not app.exception
    run = app.session_state["run"]
    assert run["scope"]["mode"] == "document" and len(run["requirements"]) == 13
    assert run["requirement_coverage"]["requirements_without_stories"]
    assert any(metric.label == "Requirements with tests" for metric in app.metric)


def test_streamlit_hybrid_search_versions_and_evaluation_controls(client, coord, monkeypatch):
    coord.ingest_file("sample_docs/sample_brd.md")
    calls = []
    class Response:
        def __init__(self, response):
            self.status_code = response.status_code
            self.response, self.ok, self.text = response, response.is_success, response.text
        def json(self):
            return self.response.json()
        def raise_for_status(self):
            self.response.raise_for_status()
    def get(url, **kwargs):
        path = urlsplit(url).path
        calls.append(("GET", path))
        return Response(client.get(path))
    def post(url, **kwargs):
        path = urlsplit(url).path
        calls.append(("POST", path, kwargs.get("json")))
        return Response(client.post(path, json=kwargs.get("json")))
    monkeypatch.setattr("requests.get", get)
    monkeypatch.setattr("requests.post", post)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app_streamlit.py"), default_timeout=30).run()
    app.text_input[0].set_value("teacher")
    app.text_input[1].set_value("lesson-secret")
    app.button[0].click().run()
    app.selectbox(key="search_retrieval").select("keyword").run()
    app.text_input(key="search_requirement_ref").set_value("FR-5").run()
    app.text_input(key="search_query").set_value("FR-5").run()
    assert not app.exception
    payload = [call[2] for call in calls if call[:2] == ("POST", "/search")][-1]
    assert payload["mode"] == "keyword" and payload["requirement_ref"] == "FR-5"
    app.selectbox(key="versions_doc").select("sample_brd.md").run()
    app.button(key="show_versions").click().run()
    assert ("GET", "/documents/sample_brd.md/versions") in calls
    app.button(key="evaluate_retrieval").click().run()
    assert not app.exception
    assert set(app.session_state["retrieval_evaluation"]["results"]) == {"vector", "keyword", "hybrid"}
