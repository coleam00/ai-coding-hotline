from pathlib import Path

import pytest
import yaml

import agent

ROOT = Path(__file__).parent.parent


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def test_core_scenarios_have_unique_ids_and_stay_few() -> None:
    core = load("scenarios.yaml")
    ids = [scenario.get("id") for scenario in core["scenarios"]]

    assert core["id"]
    assert all(ids)
    assert len(set(ids)) == len(ids)
    assert len(ids) <= 25


def test_smoke_set_is_three_core_scenarios_with_the_disclosure() -> None:
    core, smoke = load("scenarios.yaml"), load("scenarios-smoke.yaml")
    core_by_id = {scenario["id"]: scenario for scenario in core["scenarios"]}
    smoke_by_id = {scenario["id"]: scenario for scenario in smoke["scenarios"]}

    assert smoke["id"] and smoke["id"] != core["id"]
    assert len(smoke["scenarios"]) == len(smoke_by_id) == 3
    assert smoke_by_id == {i: core_by_id.get(i) for i in smoke_by_id}
    greeting = smoke_by_id["SCN_NVrKUvmut7zd"]
    assert agent.DISCLOSURE in greeting["agent_expectations"]


def test_deploys_smoke_test_the_agent_this_code_registers() -> None:
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    config = tomllib.loads((ROOT / "livekit.toml").read_text(encoding="utf-8"))

    assert config["agent"]["name"] == agent.AGENT_NAME
