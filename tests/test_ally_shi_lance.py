"""Compare three routes rather than always passing the ally's shi with three shi."""

import pytest

from goita_ai2.decision_check import apply_action, replay
from goita_ai2.experimental_ai2 import RuleBasedAgent
from goita_ai2.experimental_ai2.ally_shi_lance import ATTACK_LANCE, PASS, RECEIVE_SHI, ROUTES


HANDS = {"A": "11113445", "B": "11234589", "C": "13456677", "D": "11122235"}
PREFIX = (
    ("C", ("attack_after_block", "7", "6")), ("D", PASS), ("A", PASS), ("B", PASS),
    ("C", ("attack_after_block", "3", "6")), ("D", PASS), ("A", PASS),
    ("B", ("receive", "9", None)), ("B", ("attack", None, "1")),
    ("C", RECEIVE_SHI), ("C", ("attack", None, "7")), ("D", PASS), ("A", PASS),
    ("B", ("receive", "8", None)), ("B", ("attack", None, "1")), ("C", PASS),
)


def position(holder="B", *, risk=False):
    hands = dict(HANDS)
    if holder == "A":
        hands.update(A="11112445", B="11334589")
    elif holder == "C":
        hands.update(B="11344589", C="12356677")
    agent = RuleBasedAgent()
    agent.TIME_SEARCH_ENABLED = agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent.ALLY_SHI_LANCE_MAX_SECONDS = 5.0
    agent._relative_hand_rank_table = {}
    agent.final_shi_risk = risk
    state = replay({
        "initial_hands": {seat: list(cards) for seat, cards in hands.items()},
        "dealer": "C", "player": "D",
        "history": [{"player": seat, "action": action} for seat, action in PREFIX],
    }, agent)
    return state, agent


def choose(state, agent):
    return agent.select_action(state, "D", state.legal_actions("D"))


@pytest.mark.parametrize("holder", ["B", "A", "C"])
def test_same_public_position_compares_three_routes_without_seeing_the_last_lance(holder):
    state, agent = position(holder)
    assert choose(state, agent) == RECEIVE_SHI
    review = agent.last_attack_candidate_snapshot["ally_shi_lance_routes"]
    assert tuple(row["route"] for row in review["routes"]) == ROUTES
    assert review["chosen"] == (RECEIVE_SHI, ATTACK_LANCE)
    lance = review["routes"][2]
    assert 0 < lance["direct_loss"] < 1
    assert 0 < lance["counterattack_covered"] < lance["enemy_interception"]
    assert lance["continued_after_lap"] > 0


def test_lance_continues_after_a_lap_and_reserves_legal_blocks():
    state, agent = position()
    apply_action(state, "D", choose(state, agent), agent)
    for _ in range(3):
        move = choose(state, agent)
        assert move[2] == "2"
        apply_action(state, "D", move, agent)
        for seat in "ABC":
            apply_action(state, seat, PASS, agent)
    assert state.hands["D"] == ["1", "5"]
    apply_action(state, "D", choose(state, agent), agent)
    assert state.finished and state.winner == "D" and state.team_score["BD"] == 30


def test_lance_interception_clears_the_plan_and_tests_the_counterattack():
    state, agent = position("A")
    tracker = agent._track[id(state)]
    _, _, intercepted, covered, direct_loss = agent._shi_lance_rollout(
        state, "D", ROUTES[2], tracker["public_seen_counts"], patient=False,
    )
    assert intercepted and covered and not direct_loss
    apply_action(state, "D", choose(state, agent), agent)
    apply_action(state, "D", choose(state, agent), agent)
    apply_action(state, "A", ("receive", "2", None), agent)
    assert "ally_shi_lance_plan" not in agent._track[id(state)]


def test_ready_enemys_lance_is_an_immediate_loss():
    state, agent = position("C")
    tracker = agent._track[id(state)]
    end, _, intercepted, covered, direct_loss = agent._shi_lance_rollout(
        state, "D", ROUTES[2], tracker["public_seen_counts"], patient=False,
    )
    assert intercepted and direct_loss and not covered and end.winner == "C"


def test_risk_profile_keeps_its_own_choice():
    state, agent = position(risk=True)
    assert choose(state, agent) == PASS
    assert "ally_shi_lance_routes" not in agent.last_attack_candidate_snapshot
