import pytest
from fastapi import HTTPException

from app.services.strategy_service import _reject_invalid_rules, rule_size_problems


def _definition(**rule):
    return {"strategy": {"rules": [{"name": "entry", "action": "buy", "conditions": [], **rule}]}}


@pytest.mark.parametrize("size", [None, 0, -1, float("nan"), float("inf"), "", "  ", True, [1]])
def test_entry_size_that_cannot_open_a_trade_is_reported(size):
    assert rule_size_problems(_definition(size=size)) == [
        f"rule 'entry': size {size!r} must be a positive number or an expression"
    ]


@pytest.mark.parametrize("rule", [{}, {"size": 1}, {"size": 0.01}, {"size": "position.size * 2"}])
def test_default_number_and_expression_sizes_are_accepted(rule):
    assert rule_size_problems(_definition(**rule)) == []


@pytest.mark.parametrize("action", ["close", "ask_agent"])
def test_size_is_not_checked_on_rules_that_do_not_open(action):
    assert rule_size_problems(_definition(action=action, size=None)) == []


def test_legacy_actions_and_flat_definitions_are_checked():
    assert rule_size_problems({"rules": [{"action": "SHORT", "size": None}]}) == [
        "rule '#1': size None must be a positive number or an expression"
    ]


def test_saving_is_refused():
    with pytest.raises(HTTPException) as error:
        _reject_invalid_rules(_definition(size=None))
    assert error.value.status_code == 400
    assert "size None" in error.value.detail
