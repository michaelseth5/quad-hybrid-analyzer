"""API integration test. Needs trained artifacts (scripts/train_tfidf.py + build_hybrid.py); skipped otherwise."""
import os
from pathlib import Path

import pytest

ART = Path(os.environ.get("QUAD_ARTIFACTS", "artifacts"))
pytestmark = pytest.mark.skipif(not (ART / "hybrid" / "routing.json").exists(), reason="no trained artifacts")

SAMPLE = """CONSULTING AGREEMENT

This Consulting Agreement (the "Agreement") is entered into as of March 1, 2020 between Acme Corp., a Delaware
corporation ("Company"), and Beta Advisors LLC ("Consultant").

1. Term. This Agreement shall commence on the Effective Date and continue for one year, and shall automatically
renew for successive five (5) year periods unless either party gives notice of non-renewal.

2. Termination. Company may terminate this Agreement at any time upon written notice to Consultant.

3. Governing Law. This Agreement shall be governed by and construed in accordance with the laws of the State of
New York, without regard to its conflict of laws principles.

4. Non-Competition. During the term and for two (2) years thereafter, Consultant shall not, anywhere in the world,
engage in any business that competes with the Company.
"""


@pytest.fixture(scope="module")
def client():
    os.environ.setdefault("QUAD_LOAD_TRANSFORMER", "0")
    from fastapi.testclient import TestClient

    from api.main import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_analyze_returns_41_categories_with_statuses(client):
    r = client.post("/analyze", json={"text": SAMPLE, "title": "Acme Consulting Agreement"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["clauses"]) == 41
    assert body["contract_type"] == "services"
    assert body["clauses"]["Governing Law"]["status"] in ("present", "possible")
    gl = body["clauses"]["Governing Law"]["evidence"][0]
    assert "New York" in SAMPLE[gl["char_start"]:gl["char_end"]]
    for lab in ("Most Favored Nation", "Price Restrictions"):          # experimental: never a confident "absent"
        assert body["clauses"][lab]["status"] != "not_detected"
    assert body["risk"]["level"] in ("Low", "Medium", "High") and body["disclaimer"]


def test_file_upload_and_validation(client):
    r = client.post("/analyze/file", files={"file": ("c.txt", SAMPLE.encode(), "text/plain")})
    assert r.status_code == 200
    assert client.post("/analyze", json={"text": "short"}).status_code == 422
    assert client.post("/analyze/file", files={"file": ("c.exe", b"MZ....", "application/octet-stream")}).status_code == 422
