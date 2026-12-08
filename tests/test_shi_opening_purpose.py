"""The first shi can keep both royals available without starting a shi attack."""

import pytest

from goita_ai2.decision_check import apply_action
from goita_ai2.experimental_ai2 import RuleBasedAgent
from goita_ai2.state import GoitaState


HANDS = {"A": "11146789", "B": "11223455", "C": "11112456", "D": "12333457"}
OPENING = ("attack_after_block", "1", "1")
TO_SECOND_ATTACK = (
    ("B", ("receive", "1", None)),
    ("B", ("attack", None, "5")),
    ("C", ("pass", None, None)),
    ("D", ("receive", "5", None)),
    ("D", ("attack", None, "3")),
    ("A", ("pass", None, None)),
    ("B", ("pass", None, None)),
    ("C", ("pass", None, None)),
    ("D", ("attack_after_block", "4", "3")),
    ("A", ("receive", "9", None)),
)


def opening_position(*, risk=False, hands=HANDS):
    state = GoitaState({seat: list(hand) for seat, hand in hands.items()}, dealer="A")
    agent = RuleBasedAgent()
    agent.bind_player("A")
    agent.TIME_SEARCH_ENABLED = False
    agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent._relative_hand_rank_table = {}
    agent.final_shi_risk = risk
    agent._ensure_trackers(state)
    return state, agent


@pytest.mark.parametrize("choose_opening", [True, False])
def test_second_attack_replans_after_receive_width_opening(choose_opening):
    state, agent = opening_position()
    if choose_opening:
        assert agent.select_action(state, "A", state.legal_actions("A")) == OPENING
        assert agent.last_score_fallback_detail == "king_gyoku_keep_receive_width"
    apply_action(state, "A", OPENING, agent)

    tracker = agent._track[id(state)]
    assert tracker["opening_shi_receive_probe"]
    assert not tracker["shi_attack_mode"]

    for seat, action in TO_SECOND_ATTACK:
        apply_action(state, seat, action, agent)

    assert state.hands["A"].count("1") == 1
    selected = agent.select_action(state, "A", state.legal_actions("A"))
    assert selected in {("attack", None, "6"), ("attack", None, "7")}
    scores = {row["action"][2]: row["score"] for row in agent.last_attack_candidate_scores}
    assert scores["1"] < min(scores["6"], scores["7"])
    assert "opening_shi_keep_receive_width" in agent.last_attack_candidate_snapshot["live_plan_review"]["reasons"]
    apply_action(state, "A", selected, agent)
    assert "opening_shi_receive_probe" not in tracker


def test_ally_shi_response_can_establish_a_continuation():
    state, agent = opening_position()
    for seat, action in (
        ("A", OPENING),
        ("B", ("pass", None, None)),
        ("C", ("receive", "1", None)),
        ("C", ("attack", None, "1")),
    ):
        apply_action(state, seat, action, agent)

    tracker = agent._track[id(state)]
    assert tracker["ally_shi_signal"] == "returned_shi"
    assert tracker["shi_attack_mode"]
    assert agent._weak_shi_attack_plan_value(state, "A") > 0


@pytest.mark.parametrize("risk,four_shi", [(True, False), (False, True)])
def test_risk_play_and_opening_with_two_shi_in_reserve_keep_their_plan(risk, four_shi):
    hands = dict(HANDS, A="11116789", B="12423455") if four_shi else HANDS
    state, agent = opening_position(risk=risk, hands=hands)
    apply_action(state, "A", OPENING, agent)
    tracker = agent._track[id(state)]
    assert "opening_shi_receive_probe" not in tracker
    assert tracker["shi_attack_mode"]
