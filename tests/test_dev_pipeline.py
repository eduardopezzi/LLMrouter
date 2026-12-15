import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

CHECK = Path(__file__).resolve().parents[1] / "skills/dev-pipeline/scripts/check_delivery.py"


@pytest.mark.parametrize("case", ["ok", "missing", "fallback", "stale", "qa", "po", "red", "extra"])
def test_delivery(tmp_path: Path, case: str) -> None:
    patch = tmp_path / "candidate.patch"
    patch.write_bytes(b"candidate")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"request_id": "r1", "criteria": {"CA-01": "Rejeitar vazio"}}))
    identity = {
        "request_id": "r1",
        "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
    }
    evidence = {
        **identity,
        "baseline": True,
        "green": True,
        "checks": True,
        "dev_families": ["kimi", "glm"],
        "qa_families": ["glm" if case == "fallback" else "deepseek"],
        "qa_isolated": True,
        "qa": "rework" if case == "qa" else "approved",
        "criteria": {"CA-01": {"red": "" if case == "red" else "log#1", "test": "test_empty"}},
    }
    po = {
        **identity,
        "criteria": {"CA-01": {"accepted": case != "po", "demo": "demo#1"}},
    }
    if case == "missing":
        po["criteria"] = {}
    if case == "extra":
        evidence["criteria"] = {"CA-02": {"red": "log", "test": "test_empty"}}
    if case == "stale":
        patch.write_bytes(b"changed")
    for name, record in [("host", evidence), ("po", po)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(record))
    result = subprocess.run([sys.executable, str(CHECK), str(tmp_path)], capture_output=True)
    assert result.returncode == (0 if case == "ok" else 1), result.stderr
