"""Keep receiving options after the first attack without spending the next threat."""

from collections import Counter

import pytest

from goita_ai2.constants import PIECE_TOTALS
from goita_ai2.decision_check import apply_action, replay
from goita_ai2.experimental_ai2 import RuleBasedAgent


PASS = ("pass", None, None)
SHI_ANGLE = ("attack_after_block", "1", "6")
ROOK_ANGLE = ("attack_after_block", "7", "6")
ANGLE_ROOK = ("attack_after_block", "6", "7")
SHI_ROOK = ("attack_after_block", "1", "7")


def lap(player, block, attack):
    next_seats = "ABCD"["ABCD".index(player) + 1:] + "ABCD"[:"ABCD".index(player)]
    return [(player, ("attack_after_block", block, attack)), *((seat, PASS) for seat in next_seats)]


def position(
    hand="11356677", history=None, dealer="A", other_cards=("", "", ""),
    *, search=False, risk=False,
):
    hands = dict(A=list(hand), **{seat: list(cards) for seat, cards in zip("BCD", other_cards)})
    pool = Counter(PIECE_TOTALS)
    pool.subtract(card for cards in hands.values() for card in cards)
    assert min(pool.values()) >= 0
    seats = []
    # Round-robin the unspecified cards without altering the public position.
    for row in range(8):
        seats.extend(seat for seat in "BCD" if len(hands[seat]) <= row)
    for seat, piece in zip(seats, sorted(pool.elements())):
        hands[seat].append(piece)
    history = lap("A", "1", "5") if history is None else history
    agent = RuleBasedAgent()
    agent.TIME_SEARCH_ENABLED = search
    agent.TIME_SEARCH_MAX_SECONDS = 1
    agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent.final_shi_risk = risk
    agent._relative_hand_rank_table = {}
    state = replay({
        "initial_hands": hands, "dealer": dealer, "player": "A",
        "history": [{"player": seat, "action": action} for seat, action in history],
    }, agent)
    return state, agent


@pytest.mark.parametrize("search", [False, True])
def test_second_attack_keeps_a_strong_third_attack_and_more_receivers(search):
    state, agent = position(search=search)
    chosen = agent.select_action(state, "A", state.legal_actions("A"))
    assert chosen in (ROOK_ANGLE, ANGLE_ROOK)
    assert agent.last_score_fallback_detail == "attack_later_block_receive_preference"
    review = agent.last_attack_candidate_snapshot["later_block_receive_preference"]
    assert review["attack_number"] == 2 and review["required_future_attacks"] == 1
    assert review["previous_receive_width"] == 3 and review["receive_width"] == 4
    assert review["strong_followups"] == ["6", "7"]
    assert review["previous_action"][2] == chosen[2]
    assert agent._track[id(state)]["my_attack_count"] == 2
    apply_action(state, "A", chosen, agent)
    assert Counter(state.hands["A"]) == Counter("1367")


def test_third_attack_can_keep_shi_without_losing_the_current_attack(monkeypatch):
    state, agent = position(history=[*lap("A", "1", "5"), *lap("A", "3", "7")])
    score = agent._score_attack_phase

    def prefer_shi_fold(state, player, kind, block, attack, **kwargs):
        return score(state, player, kind, block, attack, **kwargs) + (
            5000 if (kind, block, attack) == SHI_ROOK else 0
        )

    monkeypatch.setattr(agent, "_score_attack_phase", prefer_shi_fold)
    chosen = agent.select_action(state, "A", state.legal_actions("A"))
    assert chosen == ANGLE_ROOK
    review = agent.last_attack_candidate_snapshot["later_block_receive_preference"]
    assert review["attack_number"] == 3 and review["required_future_attacks"] == 0
    assert review["previous_action"] == SHI_ROOK
    assert review["previous_receive_width"] == 1 and review["receive_width"] == 2


def test_keeps_the_larger_guaranteed_finish_after_both_royals_are_shown():
    history = [
        ("B", ("attack_after_block", "1", "4")),
        ("C", ("receive", "9", None)), ("C", ("attack", None, "5")), ("D", PASS),
        ("A", ("receive", "8", None)), ("A", ("attack", None, "5")),
        ("B", PASS), ("C", PASS), ("D", PASS),
    ]
    state, agent = position("13566778", history, dealer="B", other_cards=("14", "59", ""))
    chosen = agent.select_action(state, "A", state.legal_actions("A"))
    assert chosen[1] not in ("6", "7")
    assert agent.last_decision_reason == "tsume"
    assert agent._track[id(state)]["last_forced_win_score_plan"]["minimum_score"] == 80


@pytest.mark.parametrize("replacement_score", [30, 40])
def test_exact_tie_can_keep_shi_but_a_lower_proven_score_cannot(monkeypatch, replacement_score):
    state, agent = position()

    def prove(_, _player, action):
        if action == SHI_ANGLE:
            return agent._forced_win_proven(40)
        if action == ROOK_ANGLE:
            return agent._forced_win_proven(replacement_score)
        return agent._forced_win_counterexample()

    def score(_state, _player, kind, block, attack, **_kwargs):
        return 500 if (kind, block, attack) == SHI_ANGLE else 0

    monkeypatch.setattr(agent, "_forced_win_result_after_attack_action", prove)
    monkeypatch.setattr(agent, "_score_attack_phase", score)
    chosen = agent.select_action(state, "A", state.legal_actions("A"))
    assert chosen == (ROOK_ANGLE if replacement_score == 40 else SHI_ANGLE)
    assert agent.last_decision_reason == "tsume"
    assert agent._track[id(state)]["active_forced_win_plan"]["minimum_score"] == 40


def test_does_not_lose_the_only_strong_setup_attack():
    state, agent = position("11345667", [*lap("A", "1", "5")])
    tracker = agent._track[id(state)]
    # Spending both angles would keep shi but lose the only second
    # publicly exhausted attack. The remaining rook is a singleton.
    assert agent._later_block_receive_preference(
        state, "A", SHI_ANGLE, [("attack_after_block", "6", "6")], tracker,
    ) is None


def test_risk_profile_does_not_apply_the_safe_receiving_preference():
    state, agent = position(risk=True)
    agent.select_action(state, "A", state.legal_actions("A"))
    assert "later_block_receive_preference" not in agent.last_attack_candidate_snapshot


def second_rook_position(*, search=False, risk=False):
    agent = RuleBasedAgent()
    agent.TIME_SEARCH_ENABLED = search
    agent.TIME_SEARCH_MAX_SECONDS = 1
    agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent.final_shi_risk = risk
    state = replay({
        "initial_hands": {
            seat: list(hand) for seat, hand in {
                "A": "11114568", "B": "12334556", "C": "11122357", "D": "29713414",
            }.items()
        },
        "dealer": "D", "player": "D",
        "history": [{"player": seat, "action": action} for seat, action in lap("D", "1", "4")],
    }, agent)
    return state, agent


@pytest.mark.parametrize("search", [False, True])
def test_horse_block_keeps_both_shi_and_lance_for_the_rook_plan(search):
    state, agent = second_rook_position(search=search)
    chosen = agent.select_action(state, "D", state.legal_actions("D"))
    assert chosen == ("attack_after_block", "3", "7")
    assert agent.last_score_fallback_detail == "attack_same_order_keep_last_receiver"
    review = agent.last_attack_candidate_snapshot["later_block_receive_preference"]
    assert review["planned_followup"] == "4"
    assert review["preserved_receiver"] in ("1", "2")
    assert (review["previous_receive_width"], review["receive_width"]) == (8, 9)
    assert agent._track[id(state)]["my_attack_count"] == 2

    # Replay the recorded responses with only the second block changed.
    for seat, action in [
        ("D", chosen), ("A", PASS), ("B", PASS),
        ("C", ("receive", "7", None)), ("C", ("attack", None, "2")),
        ("D", ("receive", "2", None)), ("D", ("attack", None, "4")),
        ("A", ("receive", "4", None)), ("A", ("attack", None, "1")),
        ("B", PASS), ("C", PASS),
        ("D", ("receive", "1", None)), ("D", ("attack", None, "9")),
    ]:
        apply_action(state, seat, action, agent)
    assert state.finished and state.team_score["BD"] == 50


@pytest.mark.parametrize("receiver", ["1", "2"])
def test_last_receiver_review_does_not_spend_the_planned_silver(receiver):
    state, agent = second_rook_position()
    tracker = agent._track[id(state)]
    review = agent._same_order_last_receiver_preference(
        state, "D", ("attack_after_block", receiver, "7"), state.legal_actions("D"), tracker, None,
    )
    assert review["selected_action"] == ("attack_after_block", "3", "7")


def test_last_receiver_review_preserves_the_finish_ceiling():
    state, agent = position("11445779", lap("A", "1", "4"))
    tracker = agent._track[id(state)]
    tracker["special_attack_plan"] = {"sequence": ["4", "5", "4"]}
    original = ("attack_after_block", "1", "5")
    rook_block = ("attack_after_block", "7", "5")
    assert rook_block in state.legal_actions("A")
    assert agent._same_order_last_receiver_preference(
        state, "A", original, [rook_block], tracker, "4",
    ) is None  # Giving up the rook would cap the full-lap finish at 50 instead of 80.


def test_last_receiver_can_be_kept_without_a_royal_when_a_copy_is_spare():
    state, agent = position("11334574", lap("A", "1", "4"))
    tracker = agent._track[id(state)]
    tracker["special_attack_plan"] = {"sequence": ["4", "5", "4"]}
    original = ("attack_after_block", "1", "5")
    review = agent._same_order_last_receiver_preference(
        state, "A", original, state.legal_actions("A"), tracker, "4",
    )
    assert review["selected_action"] == ("attack_after_block", "3", "5")
    assert review["planned_followup"] == "4"


def test_risk_style_keeps_its_own_block_choice_with_a_royal():
    state, agent = second_rook_position(risk=True)
    agent.select_action(state, "D", state.legal_actions("D"))
    assert "later_block_receive_preference" not in agent.last_attack_candidate_snapshot
