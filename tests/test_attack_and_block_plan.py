"""Regression for allocating spare attackers to blocks and keeping receivers."""

from collections import Counter

import pytest

from goita_ai2.constants import PIECE_TOTALS
from goita_ai2.current_ai.attack_planning import AttackPlanningMixin
from goita_ai2.experimental_ai2 import RuleBasedAgent
from goita_ai2.instruction_case_audit import apply_action
from goita_ai2.state import GoitaState


PASS = ("pass", None, None)
OPEN = ("attack_after_block", "3", "5")
HANDS = {"A": "57315463", "B": "21168113", "C": "21134275", "D": "91124154"}
ROYAL_ONLY_OPENING_HANDS = {
    "A": "11113445", "B": "11234589", "C": "13456677", "D": "11122235",
}


def position(rotation=0, swap_middle=False, hands=None):
    seats = {seat: "ABCD"[(i + rotation) % 4] for i, seat in enumerate("ABCD")}
    swap = {"3": "4", "4": "3"} if swap_middle else {}
    mapped = {seats[seat]: [swap.get(piece, piece) for piece in hand]
              for seat, hand in (hands or HANDS).items()}
    assert Counter(piece for hand in mapped.values() for piece in hand) == Counter(PIECE_TOTALS)
    state = GoitaState(mapped, dealer=seats["A"])
    agent = RuleBasedAgent()
    agent.bind_player(seats["A"])
    agent.TIME_SEARCH_ENABLED = agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent._relative_hand_rank_table = {}
    agent._ensure_trackers(state)
    return state, agent


def play(state, agent, seat, action):
    assert action in state.legal_actions(seat)
    apply_action(state, seat, action)
    agent.on_public_action(state, seat, action)


@pytest.mark.parametrize("rotation,swap_middle", [(0, False), (2, True)])
def test_opening_assigns_a_spare_middle_piece_to_the_block(rotation, swap_middle):
    state, agent = position(rotation=rotation, swap_middle=swap_middle)
    seat = state.turn
    spare = "4" if swap_middle else "3"
    before = Counter(state.hands[seat])
    chosen = agent.select_action(state, seat, state.legal_actions(seat))
    assert chosen == ("attack_after_block", spare, "5")
    plan = agent.last_attack_candidate_snapshot["attack_and_block_plan"]
    assert plan["receive_reserves"] == ["1", "6", "7"]
    attacks = [attack for _, attack in plan["steps"]]
    assert attacks[0] == attacks[2] == "5" and attacks[1] in ("6", "7")
    assert Counter(piece for step in plan["steps"] for piece in step) == before
    assert agent.last_score_fallback_detail == "attack_and_block_plan_opening"
    assert not agent.last_neural_shadow["safety_locked"]


def test_all_pass_uses_next_attack_and_block_and_keeps_gold_for_later():
    state, agent = position()
    chosen = agent.select_action(state, "A", state.legal_actions("A"))
    play(state, agent, "A", chosen)
    for seat in "BCD":
        play(state, agent, seat, PASS)
    followup = agent.select_action(state, "A", state.legal_actions("A"))
    assert followup[0:2] == ("attack_after_block", "3") and followup[2] in ("6", "7")
    assert agent.last_score_fallback_detail == "attack_and_block_plan_review"
    plan = agent.last_attack_candidate_snapshot["attack_and_block_plan"]
    assert plan["steps"][1][1] == "5" and "1" in plan["receive_reserves"]


def test_ally_gold_changes_the_attack_order_and_reallocates_blocks(monkeypatch):
    state, agent = position()
    play(state, agent, "A", agent.select_action(state, "A", state.legal_actions("A")))
    def unexpected_search(*args, **kwargs):
        pytest.fail("A public move must not launch a new search")
    monkeypatch.setattr(agent, "_search_future_attack_plan", unexpected_search)
    monkeypatch.setattr(agent, "_time_limited_search_action", unexpected_search)
    tracker = agent._track[id(state)]["round_strategy"]
    before = tracker["live_review"]["attack_and_block_plan"]["steps"]
    assert before[0][1] in ("6", "7")
    for seat, action in [
        ("B", ("receive", "8", None)), ("B", ("attack", None, "1")),
        ("C", ("receive", "1", None)), ("C", ("attack", None, "5")),
    ]:
        play(state, agent, seat, action)
    review = tracker["live_review"]
    plan = review["attack_and_block_plan"]
    assert review["status"] == "updated"
    assert plan["steps"][0] == ("3", "5")
    assert plan["steps"][1][1] in ("6", "7")
    assert plan["steps"][1] != before[1]
    assert plan["receive_reserves"] == ["1", "6", "7"]


def test_two_pairs_are_needed_to_set_aside_one_of_them():
    hands = dict(HANDS)
    hands.update(A=HANDS["A"].replace("3", "2", 1), B=HANDS["B"].replace("2", "3", 1))
    state, agent = position(hands=hands)
    agent.select_action(state, "A", state.legal_actions("A"))
    assert "attack_and_block_plan" not in agent.last_attack_candidate_snapshot


def royal_only_opening(hands=ROYAL_ONLY_OPENING_HANDS):
    state = GoitaState({seat: list(hand) for seat, hand in hands.items()}, dealer="C")
    assert Counter(piece for hand in state.hands.values() for piece in hand) == Counter(PIECE_TOTALS)
    agent = RuleBasedAgent()
    agent.bind_player("C")
    agent.TIME_SEARCH_ENABLED = agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent._relative_hand_rank_table = {}
    agent._ensure_trackers(state)
    return state, agent


def test_opening_blocks_spare_big_piece_to_keep_all_receivers():
    state, agent = royal_only_opening()
    chosen = agent.select_action(state, "C", state.legal_actions("C"))
    assert chosen == ("attack_after_block", "7", "6")
    evidence = agent.last_attack_candidate_snapshot["opening_block_receive_preference"]
    assert evidence["royal_only_attacks"] == 3
    assert evidence["previous_receive_types"] == list("34567")
    assert evidence["receive_types"] == list("134567")
    assert [attack for _, attack in evidence["steps"][:3]] == list("667")
    assert agent.last_score_fallback_detail == "attack_opening_block_receive_preference"
    assert agent.last_rule_search_authority == "strong"

    for seat, action in [
        ("C", chosen), ("D", PASS), ("A", PASS), ("B", ("receive", "9", None)),
        ("B", ("attack", None, "1")),
    ]:
        play(state, agent, seat, action)
    assert ("receive", "1", None) in state.legal_actions("C")


def test_opening_does_not_trade_away_a_royal_only_attack_for_a_receiver():
    hands = dict(ROYAL_ONLY_OPENING_HANDS, B="11234579", C="13456678")
    state, agent = royal_only_opening(hands)
    chosen = ("attack_after_block", "1", "6")
    other = ("attack_after_block", "6", "6")
    baseline = AttackPlanningMixin._eight_card_shallow_plan_action(
        agent, state, "C", [chosen], has_non_king_attack_option=True,
    )
    assert any(attack == "6" for _, attack in baseline[1]["steps"][1:-1])
    assert agent._opening_block_receive_preference(
        state, "C", [chosen, other], baseline, has_non_king_attack_option=True,
    ) is None


@pytest.mark.parametrize("replacement_score", [None, 30, 40])
def test_opening_checks_guaranteed_score_before_receive_width(monkeypatch, replacement_score):
    state, agent = royal_only_opening()
    baseline = ("attack_after_block", "1", "6")
    replacement = ("attack_after_block", "7", "6")

    def proof(_state, _player, action):
        if action == baseline:
            return agent._forced_win_proven(40)
        if action == replacement and replacement_score is not None:
            return agent._forced_win_proven(replacement_score)
        return agent._forced_win_counterexample()

    monkeypatch.setattr(agent, "_forced_win_result_after_attack_action", proof)
    chosen, plan = agent._opening_continuation_plan(
        state, "C", [baseline, replacement], has_non_king_attack_option=True,
    )
    assert chosen == (replacement if replacement_score == 40 else baseline)
    assert plan["opening_continuation_proof"]["minimum_score"] == 40


def test_opening_keeps_risk_thinking_separate():
    state, agent = royal_only_opening()
    agent.final_shi_risk = True
    assert agent.select_action(state, "C", state.legal_actions("C")) == ("attack_after_block", "1", "6")
    assert "opening_block_receive_preference" not in agent.last_attack_candidate_snapshot
