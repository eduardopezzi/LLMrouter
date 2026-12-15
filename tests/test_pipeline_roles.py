from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_routes() -> None:
    skills = ROOT / "skills"
    coordinator = (skills / "dev-pipeline/SKILL.md").read_text()
    config = yaml.safe_load((skills / "dev-pipeline/model-map.example.yaml").read_text())
    routes = config["delegation"]["backends"]["model_map"]["options"]
    models = {
        item["name"]: item
        for item in yaml.safe_load((ROOT / "config/models.example.yaml").read_text())["models"]
        if item.get("enabled", True) and item.get("rollout_percentage", 100) > 0
    }
    names = {route["name"] for route in routes}
    assert len(names) == len(routes) == 8
    for route in routes:
        name = route["name"]
        assert name in coordinator
        body = (skills / name / "SKILL.md").read_text()
        meta = yaml.safe_load(body.split("---", 2)[1])
        assert meta["name"] == name
        assert meta["metadata"]["task_role"] in models[route["model"]]["roles"]
    mapping = {item["name"]: item["model"] for item in routes}
    assert mapping["dev-qa"] not in {mapping["dev-code"], mapping["dev-refactor"]}
