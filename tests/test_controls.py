from src import rag


def test_abstention(monkeypatch):
    for result in [("", []), ("text", [{"source": "Unknown"}])]:
        monkeypatch.setattr(rag, "retrieve_context", lambda *_: result)
        response = rag.query_daktari("sample", None)
        assert response["review_required"] and response["urgent"] and not response["sources"]


def test_danger_stops_before_retrieval(monkeypatch):
    monkeypatch.setattr(rag, "DANGER_SIGNS", ["alert"])
    assert rag.query_daktari("ALERT", None)["urgent"]
