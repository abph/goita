"""Regression for retaining the last royal against an approaching reach."""

import pytest

from goita_ai2.decision_check import replay
from goita_ai2.experimental_ai2 import RuleBasedAgent


PASS = ("pass", None, None)
ROYAL = ("attack", None, "8")
SHI = ("attack", None, "1")
REPORTED_HANDS = {"A": "11113445", "B": "11234589", "C": "13456677", "D": "11122235"}
PUBLIC_PREFIX = (
    ("C", ("attack_after_block", "7", "6")),
    ("D", PASS), ("A", PASS), ("B", PASS),
    ("C", ("attack_after_block", "3", "6")),
    ("D", PASS), ("A", PASS),
    ("B", ("receive", "9", None)),
)


def position(hands=REPORTED_HANDS, history=PUBLIC_PREFIX, *, risk=False):
    agent = RuleBasedAgent()
    agent.TIME_SEARCH_ENABLED = agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent._relative_hand_rank_table = {}
    agent.final_shi_risk = risk
    state = replay({
        "initial_hands": {seat: list(cards) for seat, cards in hands.items()},
        "dealer": "C", "player": "B",
        "history": [{"player": seat, "action": action} for seat, action in history],
    }, agent)
    return state, agent


@pytest.mark.parametrize("hands", [
    REPORTED_HANDS,
    dict(REPORTED_HANDS, A="11134455", C="11346677"),
])
def test_royal_receive_retains_cover_and_compares_both_purposes(hands):
    state, agent = position(hands)
    chosen = agent.select_action(state, "B", state.legal_actions("B"))
    assert chosen == SHI
    assert agent.last_rule_search_authority == "strong"
    assert agent.last_score_fallback_detail == "attack_royal_receive_keep_cover"
    evidence = agent.last_attack_candidate_snapshot["royal_receive_followup"]
    assert evidence["royal_unanswered_finish_mass"] == 0
    assert evidence["previous_action"] == list(ROYAL)
    shi = next(candidate for candidate in evidence["candidates"] if candidate["action"] == SHI)
    assert shi["enemy_last_shi_cover_mass"] > shi["ally_receive_opportunity_mass"] > 0
    assert evidence["purpose"] == "spend_enemy_shi"
    silver = next(candidate for candidate in evidence["candidates"] if candidate["action"][2] == "4")
    assert silver["unsupported_pair_signal"]
    tracker = agent._track[id(state)]
    assert tracker["my_attack_count"] == 1
    assert tracker["planned_attack_intent"]["kind"] == "spend_enemy_shi"


def test_proven_royal_finish_takes_precedence(monkeypatch):
    state, agent = position()
    original = agent._forced_win_result_after_attack_action
    def proof(current, seat, action):
        if current is state and seat == "B" and action == ROYAL:
            return agent._forced_win_proven(50)
        return original(current, seat, action)

    monkeypatch.setattr(agent, "_forced_win_result_after_attack_action", proof)
    assert agent.select_action(state, "B", state.legal_actions("B")) == ROYAL
    assert "royal_receive_followup" not in agent.last_attack_candidate_snapshot


def test_royal_is_available_if_the_continuation_has_strong_support(monkeypatch):
    state, agent = position()
    monkeypatch.setattr(agent, "_royal_followup_route_support", lambda *args: 0.75)
    assert agent.select_action(state, "B", state.legal_actions("B")) == ROYAL
    assert "royal_receive_followup" not in agent.last_attack_candidate_snapshot


def test_royal_followup_review_applies_only_to_safe_thinking():
    state, agent = position(risk=True)
    assert agent.select_action(state, "B", state.legal_actions("B")) == ROYAL
    assert "royal_receive_followup" not in agent.last_attack_candidate_snapshot
