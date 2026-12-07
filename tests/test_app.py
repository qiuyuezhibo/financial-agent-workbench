import io
import json
import time
from dataclasses import replace
from zipfile import ZipFile

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent_defs import validate_decision
from app.main import create_app
from app.ollama import ModelError
from app.settings import BASE_DIGEST, BASE_MODEL


def valid_response(ratio=.3, ids=None):
    return {
        "proposed_hedge_ratio": ratio, "predicted_market_condition": "down", "risk_level": "moderate",
        "decision_rationale": "The candidate reduces estimated downside while keeping a substantial long exposure.",
        "evidence_ids": ids or ["E11", "E09", "E10"],
        "expected_limitations": ["Historical correlations may change in the next holding period."],
    }


@pytest.mark.parametrize("change", [
    {"ratio": True}, {"ratio": "0.3"}, {"ratio": 1.1}, {"ratio": .37},
    {"ids": ["unknown"]}, {"ids": ["E11", "E11", "E09", "E10"]}, {"ids": ["E11"]},
])
def test_rejects_off_grid_or_unverified_agent_output(change):
    with pytest.raises(ModelError):
        validate_decision(json.dumps(valid_response(**change)), [0, .3, 1], {"E09", "E10", "E11"}, ["E11", "E09", "E10"])


def test_accepts_constrained_decision_and_rejects_placeholder():
    ids = {"E09", "E10", "E11"}
    raw = valid_response()
    assert validate_decision(json.dumps(raw), [0, .3, 1], ids, ids)["proposed_hedge_ratio"] == .3
    raw["decision_rationale"] = "Supply a short string for the proposed decision."
    with pytest.raises(ModelError, match="substantive"):
        validate_decision(json.dumps(raw), [0, .3, 1], ids, ids)


def test_ollama_masking_validation_and_replay_cache(study):
    settings, _, manifest = study
    calls = []

    def respond(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": BASE_MODEL, "digest": BASE_DIGEST}]})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "test-fixture"})
        assert request.url.path == "/api/generate"
        sent = json.loads(request.content)
        assert sent["raw"] is True and "tools" not in sent and "context" not in sent
        assert sent["model"] == BASE_MODEL
        assert sent["options"]["temperature"] == 0 and sent["options"]["seed"] == 42
        prompt = sent["prompt"]
        assert "SIM-" not in prompt and "2020-03-02" not in prompt and "private question" not in prompt
        evidence = json.loads(prompt.split("Evidence (JSON):\n", 1)[1].split("\n\nRequired citations", 1)[0])
        assert sent["format"]["properties"]["evidence_ids"]["const"] == evidence["required_evidence_ids"]
        assert evidence["allowed_ratios"][3] == .3
        calls.append(evidence)
        return httpx.Response(200, json={"model": BASE_MODEL, "done": True, "done_reason": "stop",
                                        "response": json.dumps(valid_response(ids=evidence["required_evidence_ids"]))})

    client = TestClient(create_app(settings, model_transport=httpx.MockTransport(respond)))
    body = {"dataset": manifest["id"], "as_of": "2020-03-02", "backend": "ollama", "mask": True,
            "question": "private question"}
    review = client.post("/api/review", json=body)
    assert review.status_code == 200, review.text
    result = review.json()["review"]
    assert result["backend_used"] == "ollama" and result["fallback"] is None
    assert result["selected_candidate"]["ratio"] == .3
    assert result["evidence_consistent"] is True and result["decision_valid"] is True
    replay = client.post("/api/review", json={**body, "cache_only": True}).json()["review"]
    assert replay["cached"] is True
    assert replay["decision"] == result["decision"]
    assert replay["cache_key"] == result["cache_key"]
    assert len(calls) == 1


def test_ollama_digest_mismatch_falls_back(study):
    settings, _, manifest = study

    def respond(request):
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": BASE_MODEL, "digest": "0" * 64}]})

    client = TestClient(create_app(settings, model_transport=httpx.MockTransport(respond)))
    body = {"dataset": manifest["id"], "as_of": "2020-03-02", "backend": "ollama"}
    review = client.post("/api/review", json=body).json()
    assert "digest differs" in review["review"]["fallback"]
    assert review["review"]["backend_used"] == "rules"
    assert review["review"]["decision_valid"] is False
    assert review["tool_calls"][-1]["tool"] == "hedging.propose_ratio"


def test_optional_api_uses_the_same_decision_validation(study):
    settings, _, manifest = study
    settings = replace(settings, api_base="https://example.test/v1", api_key="fake-key-for-test",
                       api_model="stub-version-1")

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fake-key-for-test"
        sent = json.loads(request.content)
        assert sent["response_format"] == {"type": "json_object"}
        assert sent["model"] == "stub-version-1"
        evidence = json.loads(sent["messages"][-1]["content"])
        assert evidence["decision_date"] == "2020-03-02"
        outcome = valid_response(ratio=.37, ids=evidence["required_evidence_ids"])
        return httpx.Response(200, json={"model": "stub-version-1", "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(outcome)}}
        ]})

    client = TestClient(create_app(settings, model_transport=httpx.MockTransport(respond)))
    body = {"dataset": manifest["id"], "as_of": "2020-03-02", "backend": "api"}
    review = client.post("/api/review", json=body).json()["review"]
    assert review["backend_used"] == "rules"
    assert review["decision_valid"] is False
    assert review["evidence_consistent"] is True
    assert "hedge-grid checks" in review["fallback"]


def test_api_workspace_snapshot_and_manual_apply(study):
    settings, _, manifest = study
    client = TestClient(create_app(settings))
    assert "Portfolio &amp; Hedging" in client.get("/").text
    assert "Financial AI Agent Workbench" in client.get("/").text
    assert client.get("/assets/plotly.js").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert len(client.get("/api/meta").json()["agents"]) == 3
    bad = client.post("/api/data/csv", data={"label": "Broken", "source": "example"},
                      files={"file": ("bad.csv", b"wrong\nheader", "text/csv")})
    assert bad.status_code == 422
    body = {"dataset": manifest["id"], "as_of": "2020-03-02", "chart_start": "2020-02-10"}
    snapshot = client.post("/api/snapshot", json=body)
    assert snapshot.status_code == 200, snapshot.text
    view = snapshot.json()
    assert view["as_of"] == view["history"]["dates"][-1]
    assert view["forecast"]["horizon"] == 5
    assert len(view["positions"]) == 3
    review = client.post("/api/review", json={**body, "agent": "portfolio", "question": "What are the weights?"})
    assert review.status_code == 200, review.text
    assert len(review.json()["tool_calls"]) == 12
    ident = review.json()["review"]["id"]
    applied = client.post("/api/portfolio/apply", json={**body, "proposal": ident})
    assert applied.status_code == 200, applied.text
    assert len(applied.json()["realized"]["applied"]) == 5
    manual = client.post("/api/portfolio/apply", json={**body, "ratio": .3})
    assert manual.json()["ratio"] == .3
    stale = client.post("/api/portfolio/apply", json={**body, "as_of": "2020-03-03", "proposal": ident})
    assert stale.status_code == 422
    assert (settings.home / "logs" / "audit.jsonl").read_text(encoding="utf-8").count("\n") == 3


def test_api_experiment_exports_and_replay_cutoff(study):
    settings, _, manifest = study
    client = TestClient(create_app(settings))
    result = client.post("/api/experiments", json={
        "dataset": manifest["id"], "start": "2020-02-10", "end": "2020-02-28",
        "forecast_models": ["ewma"], "policy_model": "ewma", "strategies": ["fixed", "forecast_rules"],
    })
    assert result.status_code == 202
    base = "/api/experiments/" + result.json()["id"]
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = client.get(base).json()
        if job["status"] in {"complete", "failed"}:
            break
        time.sleep(.03)
    assert job["status"] == "complete", job
    report = client.get(base + "/report").json()
    assert "tool_calls" not in report and len(report["metrics"]) == 2
    full = client.get(base + "/export/json").json()
    assert full["tool_calls"] and full["forecast_metrics"] and full["configuration"]
    bundle = client.get(base + "/export/csv")
    with ZipFile(io.BytesIO(bundle.content)) as archive:
        assert set(archive.namelist()) >= {"tool_calls.csv", "forecasts.csv", "decisions.csv", "configuration.csv", "performance.csv"}
    replay = client.get(base + "/replay", params={"strategy": "fixed"}).json()
    assert replay["rows"] == [] and replay["hedges"] == []
    assert len(replay["history"]["dates"]) == 1
    assert all(row["as_of"] <= replay["as_of"] for row in replay["tool_calls"])
    early = replay["timeline"][3]
    replay = client.get(base + "/replay", params={"strategy": "fixed", "as_of": early}).json()
    assert replay["rows"] and all(row["date"] <= early for row in replay["rows"])
    assert all(row["date"] <= early for row in replay["hedges"])
    assert all(row["as_of"] <= early for row in replay["decisions"])
