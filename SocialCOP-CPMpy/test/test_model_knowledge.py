from socialcop_web.flexible_input import model_catalog
from socialcop_web.model_knowledge import knowledge_graph, rule_context


def test_snapshot_uses_current_scenario_and_is_isolated():
    scenario = {
        "participants": [{"name": "A", "preferences": [5]}],
        "resources": [{"name": "Desk", "day": "2026-11-19", "capacity": 1}],
        "planning": {"mode": "daily", "days": ["2026-11-19"]},
        "custom_constraints": [{"type": "forbid", "participant": "A", "resources": ["Desk"], "minimum": None}],
    }
    snapshot = model_catalog(scenario)
    assert "pro Planungstag" in snapshot["semantics"]
    assert snapshot["slots"][0]["day"] == "2026-11-19"
    assert snapshot["existing_constraints"] == scenario["custom_constraints"]
    snapshot["existing_constraints"][0]["resources"].clear()
    assert scenario["custom_constraints"][0]["resources"] == ["Desk"]
    scenario["participants"][0]["name"] = "B"
    assert model_catalog(scenario)["projects"] == ["B"]


def test_weekly_snapshot_describes_single_assignment():
    snapshot = model_catalog({"participants": [], "resources": []})
    assert "genau einen Slot" in snapshot["semantics"]
    assert snapshot["existing_constraints"] == []


def test_context_links_platform_and_group_to_related_rules():
    scenario = {
        "participants": [{"name": "Alpha"}, {"name": "Beta"}],
        "project_groups": [{"name": "Antrieb", "projects": ["Alpha"]}],
        "resources": [
            {"name": "Labor KW 12", "platform": "Labor", "week_label": "KW 12"},
            {"name": "Halle KW 12", "platform": "Halle", "week_label": "KW 12"},
        ],
        "custom_constraints": [
            {"type": "intent", "kind": "platform_count", "platform": "Labor", "scope": "weekly", "limit": 1},
            {"type": "expression", "expression": {"op": "not", "arg": {
                "op": "assigned", "project": "Alpha", "resources": ["Labor KW 12"],
            }}},
            {"type": "forbid", "participant": "Beta", "resources": ["Halle KW 12"]},
        ],
    }

    context = rule_context(scenario, "Wie viele Projekte aus Antrieb dürfen ins Labor?")

    assert [item["id"] for item in context["related_rules"]] == ["custom:0", "custom:1"]
    assert context["related_rules"][0]["rule"]["scope"] == "weekly"
    assert [["group", "Antrieb"], ["project", "Alpha"]] in context["links"]
    assert [["slot", "Labor KW 12"], ["week", "KW 12"]] in context["links"]
    graph = knowledge_graph(scenario)
    graph_nodes = {node["key"]: node for node in graph["nodes"]}
    assert (("rule", "custom:0"), ("platform", "Labor")) in graph["edges"]
    assert (("group", "Antrieb"), ("project", "Alpha")) in graph["edges"]
    assert (("slot", "Labor KW 12"), ("week", "KW 12")) in graph["edges"]
    assert "Pro Kalenderwoche" in graph_nodes["rule", "custom:0"]["description"]


def test_sil_example_connects_domain_activities_and_supplies_matching_context():
    scenario = {
        "participants": [{"name": "DigitalCar"}],
        "resources": [
            {"name": "SIL KW 12", "platform": "SIL-Testumgebung"},
            {"name": "Fahrzeug KW 13", "platform": "Versuchsträger A"},
        ],
    }

    graph = knowledge_graph(scenario)
    evidence = rule_context(scenario, "DigitalCar soll auf Versuchsträger A eingeplant werden.")

    assert (("activity", "Fahrzeugtest"), ("activity", "SIL-Freigabe"), "Setzt voraus") in graph["edges"]
    assert evidence["planning_knowledge"][0]["title"] == "SIL-Freigabe vor dem Fahrzeugtest"
    assert "früherer Termin" in evidence["planning_knowledge"][0]["scope_question"]
    assert rule_context(scenario, "Höchstens 1 Projekt auf Versuchsträger A")["planning_knowledge"] == []
