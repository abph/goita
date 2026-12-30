"""A royal should not interrupt an ally who has a stronger way to go out."""
import copy
import json
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from goita_ai2 import decision_check as dc
from goita_ai2.experimental_ai2 import RuleBasedAgent


PASS = ("pass", None, None)
RECEIVE = ("receive", "8", None)
HISTORY = [
    ("C", ("attack_after_block", "1", "3")), ("D", PASS), ("A", PASS),
    ("B", ("receive", "3", None)), ("B", ("attack", None, "6")),
    ("C", PASS), ("D", PASS), ("A", PASS), ("B", ("attack_after_block", "1", "5")),
    ("C", ("receive", "5", None)), ("C", ("attack", None, "7")), ("D", PASS), ("A", PASS),
    ("B", ("receive", "9", None)), ("B", ("attack", None, "2")), ("C", PASS),
    ("D", ("receive", "2", None)), ("D", ("attack", None, "6")),
    ("A", PASS), ("B", PASS), ("C", PASS), ("D", ("attack_after_block", "1", "4")),
    ("A", ("receive", "4", None)), ("A", ("attack", None, "5")), ("B", PASS),
]


def position():
    hands = {"A": "15542172", "B": "21543169", "C": "81541733", "D": "11324161"}
    return {
        "initial_hands": {seat: list(hand) for seat, hand in hands.items()},
        "dealer": "C", "player": "C", "initial_score": {"AC": 100, "BD": 30},
        "history": [{"player": seat, "action": action} for seat, action in HISTORY],
    }


def guaranteed_cycle_position():
    hands = {"A": "11224557", "B": "11234569", "C": "11334578", "D": "11112346"}
    history = HISTORY[:16] + [
        ("D", PASS), ("A", ("receive", "2", None)), ("A", ("attack", None, "7")), ("B", PASS),
    ]
    return {
        "initial_hands": {seat: list(hand) for seat, hand in hands.items()},
        "dealer": "C", "player": "C",
        "history": [{"player": seat, "action": action} for seat, action in history],
    }


@pytest.mark.parametrize("own_finish", [False, True])
def test_safe_guaranteed_cycle_returns_the_turn_unless_receiving_proves_a_finish(own_finish):
    position = guaranteed_cycle_position()
    if own_finish:
        # The last external horse is now in our hand. The public horse count
        # proves that receiving with the gyoku and attacking a horse wins.
        position["initial_hands"]["C"].remove("4")
        position["initial_hands"]["C"].append("3")
        position["initial_hands"]["D"].remove("3")
        position["initial_hands"]["D"].append("4")
    case = {"id": "guaranteed-ally-cycle", "position": position, "capture_settings": {}}
    options = dict(style="safe", seed=1222, rank_table="production", seconds=None, no_search=False)
    result = dc.evaluate(case, options)
    step = result["steps"][0]
    if own_finish:
        assert result["route"] == [list(RECEIVE), ["attack", None, "3"]]
        assert step["detail"] == "receive_tsume_after"
        assert "ally_guaranteed_cycle" not in step["candidates"]
    else:
        assert result["route"] == [list(PASS)]
        assert step["detail"] == "pass_ally_guaranteed_cycle"
        assert step["neural"]["safety_locked"]
        assert step["candidates"]["ally_guaranteed_cycle"] == {
            "source": "public_counts_and_own_hand", "ally": "A", "attack": "7",
            "remaining_responder": "D", "proven_cycle": True,
        }


def test_cycle_guard_requires_proof_and_is_only_used_by_safe_style():
    position = guaranteed_cycle_position()
    agent = RuleBasedAgent()
    state = dc.replay(position, agent)
    agent.final_shi_risk = True
    assert agent._ally_guaranteed_cycle_review(
        state, "C", state.legal_actions("C"), agent._track[id(state)],
    ) is None

    # C attacked with silver earlier, so the second hisha is unaccounted for.
    position["initial_hands"]["C"].remove("7")
    position["initial_hands"]["C"].append("4")
    position["initial_hands"]["D"].remove("4")
    position["initial_hands"]["D"].append("7")
    position["history"][10]["action"] = ("attack", None, "4")
    agent.final_shi_risk = False
    state = dc.replay(position, agent)
    assert agent._ally_guaranteed_cycle_review(
        state, "C", state.legal_actions("C"), agent._track[id(state)],
    ) is None


def test_review_20261210_passes_and_records_why_after_search_prefers_gyoku():
    case = {"id": "D-77b3502f1db193ff", "position": position(), "capture_settings": {}}
    options = dict(style="safe", seed=1222, rank_table="production", seconds=3, no_search=False)
    original_deal = dc.evaluate(case, options)

    swapped = copy.deepcopy(case)
    swapped["position"]["initial_hands"]["A"].remove("7")
    swapped["position"]["initial_hands"]["A"].append("1")
    swapped["position"]["initial_hands"]["D"].remove("1")
    swapped["position"]["initial_hands"]["D"].append("7")
    other_deal = dc.evaluate(swapped, options)

    for result in (original_deal, other_deal):
        assert result["route"] == [list(PASS)]
        step = result["steps"][0]
        assert step["detail"] == "pass_ally_royal_keep_attack"
        assert step["search"]["action"] == list(RECEIVE)
        assert step["search"]["final_response_action"] == list(PASS)
        assert step["search"]["override_accepted"] is False
        assert step["neural"]["selected_action"] == list(PASS)
        review = step["candidates"]["ally_royal_continuation"]
        assert review["applied"] and not review["proven"]
        assert review["ally_attack_sequences"][0]["attacks"][0] == "5"
    assert original_deal["steps"][0]["candidates"]["ally_royal_continuation"] == (
        other_deal["steps"][0]["candidates"]["ally_royal_continuation"]
    )


@pytest.mark.parametrize("intercept", [False, True])
def test_comparison_keeps_receive_available_if_own_finish_is_clear_or_ally_can_be_cut(monkeypatch, intercept):
    agent = RuleBasedAgent()
    state = dc.replay(position(), agent)
    hypothetical = copy.deepcopy(state)
    if intercept:
        hypothetical.hands["A"].remove("5")
        hypothetical.hands["D"].remove("1")
        hypothetical.hands["A"].append("1")
        hypothetical.hands["D"].append("5")
    else:
        hypothetical.hands["A"].remove("2")
        hypothetical.hands["B"].remove("4")
        hypothetical.hands["A"].append("4")
        hypothetical.hands["B"].append("2")
    monkeypatch.setattr(agent, "ALLY_ROYAL_CONTINUATION_MIN_EFFECTIVE_SAMPLES", 1)
    monkeypatch.setattr(agent, "_timed_search_generate_sample_states", lambda *args: ())
    world = SimpleNamespace(state=hypothetical, probability=1.0)
    monkeypatch.setattr(agent, "_information_set_search_worlds", lambda *args: (None, (world,)))

    review = agent._ally_royal_continuation_review(state, "C", state.legal_actions("C"), RECEIVE)
    assert not review["applied"]
    assert review["own_finish_route_mass"] == float(not intercept)
    assert review["pass_interruption_mass"] == float(intercept)
    assert review["ally_finish_route_mass"] == float(not intercept)


def test_risk_style_does_not_enter_the_safety_comparison(monkeypatch):
    agent = RuleBasedAgent()
    state = dc.replay(position(), agent)
    agent.final_shi_risk = True
    monkeypatch.setattr(agent, "_timed_search_generate_sample_states",
                        lambda *args: pytest.fail("risk style sampled safety routes"))
    assert agent._ally_royal_continuation_review(state, "C", state.legal_actions("C"), RECEIVE) is None


def test_pass_comparison_is_exported_in_the_game_log():
    from backend.app import _format_ai_attack_candidates

    snapshot = {"ally_royal_continuation": {"applied": True, "ally_finish_route_mass": 0.87}}
    suffix = _format_ai_attack_candidates(SimpleNamespace(last_attack_candidate_snapshot=snapshot))
    assert suffix.startswith(" [AI-CANDIDATES:")
    assert json.loads(unquote(suffix[len(" [AI-CANDIDATES:"):-1])) == snapshot
