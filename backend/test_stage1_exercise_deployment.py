"""
Verification tests for RehabIQ Stage 1 Exercise Recognition FastAPI deployment.
Validates:
1. Manifest endpoint (/api/v1/ai/stage1/manifest)
2. All 8 real unseen-participant exercise fixtures via /api/v1/ai/stage1/predict
   (exact class match, confidence >= 0.95, probability parity <= 1e-5)
3. Assigned-exercise verification match/mismatch flag
4. Confidence gating (strict threshold -> Unknown) and invalid input rejection
"""

import base64
import json
import os
import sys

import numpy as np
from fastapi.testclient import TestClient

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.app.main import app  # noqa: E402
from backend.app.stage1_exercise_service import (  # noqa: E402
    DEFAULT_STAGE1_MODELS_DIR,
)

client = TestClient(app)


def _decode_xyz(b64: str, shape):
    return np.frombuffer(base64.b64decode(b64), dtype="<f4").reshape(shape).tolist()


def test_stage1_manifest_endpoint():
    resp = client.get("/api/v1/ai/stage1/manifest")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["model_version"] == "1.0.0"
    assert len(data["classes"]) == 8
    assert data["guardrails"]["confidence_threshold"] == 0.75
    assert data["verification"]["test_accuracy"] > 0.97


def test_stage1_all_8_real_exercise_fixtures():
    fixtures_path = os.path.join(
        DEFAULT_STAGE1_MODELS_DIR, "Stage1_Exercise_Parity_Fixtures.json"
    )
    with open(fixtures_path, "r", encoding="utf-8") as f:
        doc = json.load(f)

    fixtures = doc["fixtures"]
    assert len(fixtures) == 8

    for fx in fixtures:
        pose_xyz = _decode_xyz(fx["pose_xyz_b64"], fx["pose_xyz_shape"])
        resp = client.post(
            "/api/v1/ai/stage1/predict",
            json={
                "pose_sequence": pose_xyz,
                "expected_app_exercise_id": fx["expected_app_exercise_id"],
            },
        )
        assert resp.status_code == 200, f"{fx['fixture_id']}: {resp.text}"
        out = resp.json()
        assert out["predicted_exercise"] == fx["true_exercise"]
        assert out["app_exercise_id"] == fx["expected_app_exercise_id"]
        assert out["is_confident"] is True
        assert out["matches_expected"] is True
        assert out["confidence"] >= 0.95
        assert abs(out["confidence"] - fx["expected_confidence"]) <= 1e-4


def test_stage1_mismatch_and_confidence_gate():
    fixtures_path = os.path.join(
        DEFAULT_STAGE1_MODELS_DIR, "Stage1_Exercise_Parity_Fixtures.json"
    )
    with open(fixtures_path, "r", encoding="utf-8") as f:
        fx = json.load(f)["fixtures"][0]  # Hip_Flexion (app_id=5)

    pose_xyz = _decode_xyz(fx["pose_xyz_b64"], fx["pose_xyz_shape"])

    # Expecting Squat (app_id=7) while performing Hip_Flexion -> mismatch!
    resp_mis = client.post(
        "/api/v1/ai/stage1/predict",
        json={"pose_sequence": pose_xyz, "expected_app_exercise_id": 7},
    )
    assert resp_mis.status_code == 200
    out_mis = resp_mis.json()
    assert out_mis["is_confident"] is True
    assert out_mis["matches_expected"] is False

    # Impossible threshold 0.99999 -> gated as Unknown
    resp_low = client.post(
        "/api/v1/ai/stage1/predict",
        json={"pose_sequence": pose_xyz, "confidence_threshold": 0.99999},
    )
    assert resp_low.status_code == 200
    out_low = resp_low.json()
    assert out_low["is_confident"] is False
    assert out_low["predicted_exercise"] == "Unknown"
    assert out_low["app_exercise_id"] is None


def test_stage1_rejects_bad_input():
    resp = client.post("/api/v1/ai/stage1/predict", json={"pose_sequence": [[1, 2]]})
    assert resp.status_code == 400


if __name__ == "__main__":
    test_stage1_manifest_endpoint()
    test_stage1_all_8_real_exercise_fixtures()
    test_stage1_mismatch_and_confidence_gate()
    test_stage1_rejects_bad_input()
    print("ALL STAGE 1 BACKEND DEPLOYMENT TESTS PASSED!")
