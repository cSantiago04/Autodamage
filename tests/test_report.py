from unittest.mock import patch

from src.gemma import report

RESULT = {
    "vehicle": {"year": 2017, "make": "HONDA", "model": "Civic", "trim": "Si"},
    "damage": [{"action_basis": "part extent + collision"}],
    "estimate": {
        "vehicle_class": "standard",
        "line_items": [
            {"part": "bumper", "location": ["front"], "damage_types": ["crack"], "action": "replace",
             "total": [610, 2115], "notes": []},
            {"part": "headlight", "location": ["front"], "damage_types": ["broken"], "action": "replace",
             "total": [130, 1358], "notes": []},
        ],
        "total": [740, 3473],
        "unpriced": [],
        "assumptions": {"labor_rate_per_hour": [60, 105]},
    },
}


def test_facts_and_allowed_amounts():
    facts = report.facts_from_result(RESULT)
    assert facts["vehicle"] == "2017 HONDA Civic Si"
    assert facts["collision_signs"]
    assert {740, 3473, 610, 2115, 130, 1358, 60, 105} == report.allowed_amounts(facts)


def test_dollar_amounts_parsing():
    assert report.dollar_amounts("costs $1,250 to $ 3,000, about 40%") == {1250, 3000}


def test_gemma_text_used_when_amounts_check_out():
    good = "Your Civic needs a new front bumper ($610 to $2,115) and headlight ($130 to $1,358); total $740 to $3,473."
    with patch.object(report, "ask_text", return_value=good):
        text, source = report.write_report(RESULT)
    assert source == "gemma" and text == good


def test_invented_dollar_amount_falls_back_to_template():
    bad = "Total about $5,000."
    with patch.object(report, "ask_text", return_value=bad):
        text, source = report.write_report(RESULT)
    assert source == "template"
    assert "$740 - $3,473" in text


def test_ollama_unavailable_falls_back_to_template():
    with patch.object(report, "ask_text", side_effect=ConnectionError("no ollama")):
        text, source = report.write_report(RESULT)
    assert source == "template" and "Front bumper" in text


def test_no_damage_report():
    empty = {**RESULT, "estimate": {**RESULT["estimate"], "line_items": [], "total": [0, 0]}}
    text, source = report.write_report(empty)
    assert source == "template" and "No repairable damage" in text
