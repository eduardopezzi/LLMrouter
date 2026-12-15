"""Check consistency of trusted host and PO records for a frozen delivery."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def present(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def families(values: list[str]) -> set[str]:
    require(isinstance(values, list) and bool(values), "famílias ausentes")
    require(all(present(v) for v in values), "família inválida")
    result = {v.strip().casefold() for v in values}
    require(result.isdisjoint({"auto", "unknown"}), "família não verificada")
    return result


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record = dict(pairs)
    require(len(record) == len(pairs), "chave JSON repetida")
    return record


def check(folder: Path) -> None:
    raw = (folder / "plan.json").read_bytes()
    plan = json.loads(raw, object_pairs_hook=unique)
    patch = (folder / "candidate.patch").read_bytes()
    require(bool(patch.strip()), "patch vazio")
    require(present(plan["request_id"]), "solicitação inválida")
    criteria = plan["criteria"]
    require(isinstance(criteria, dict) and bool(criteria), "sem critérios")
    host, po = [
        json.loads((folder / name).read_bytes(), object_pairs_hook=unique)
        for name in ("host.json", "po.json")
    ]
    for record in (host, po):
        require(record["request_id"] == plan["request_id"], "solicitação divergente")
        require(record["plan_sha256"] == hashlib.sha256(raw).hexdigest(), "plano divergente")
        require(record["patch_sha256"] == hashlib.sha256(patch).hexdigest(), "patch divergente")
        require(
            isinstance(record["criteria"], dict) and record["criteria"].keys() == criteria.keys(),
            "critérios divergentes",
        )
    for gate in ("baseline", "green", "checks", "qa_isolated"):
        require(host[gate] is True, gate)
    require(host["qa"] == "approved", "QA pendente ou reprovado")
    require(
        families(host["dev_families"]).isdisjoint(families(host["qa_families"])),
        "QA compartilha família com desenvolvimento",
    )
    for key, description in criteria.items():
        require(present(key) and present(description), "critério vazio")
        test, acceptance = host["criteria"][key], po["criteria"][key]
        require(present(test["red"]) and present(test["test"]), f"{key} sem RED ou teste")
        require(
            acceptance["accepted"] is True and present(acceptance["demo"]),
            f"{key} sem aceite demonstrado",
        )


if __name__ == "__main__":
    try:
        check(Path(sys.argv[1]))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        print(f"Bloqueado — {error}", file=sys.stderr)
        sys.exit(1)
    print("Registros consistentes")
