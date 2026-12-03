import time

from fastapi.testclient import TestClient

import agent_eval.api.app as api_module
import agent_eval.evaluation.runner as runner_module


def test_api_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(api_module, "RUNS_ROOT", tmp_path / "runs")

    with TestClient(api_module.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert any(item["id"] == "two_sum" for item in client.get("/api/tasks").json())

        response = client.post(
            "/api/evaluations",
            json={"config_name": "react_mock", "task_ids": ["two_sum"]},
        )
        assert response.status_code == 202
        run_id = response.json()["run_id"]

        data = {}
        for _ in range(100):
            data = client.get(f"/api/evaluations/{run_id}").json()
            if data["status"]["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        assert data["status"]["status"] == "completed", data
        assert data["metrics"]["task_count"] == 1

        report = client.get(f"/api/evaluations/{run_id}/report")
        assert report.status_code == 200
        assert "评测报告" in report.text

        listing = client.get("/api/evaluations").json()
        assert any(item["run_id"] == run_id for item in listing)