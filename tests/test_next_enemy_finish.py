from copy import deepcopy

from goita_ai2 import decision_check as dc
from goita_ai2.current_ai.agent import RuleBasedAgent as CurrentAgent
from goita_ai2.experimental_ai2 import RuleBasedAgent


POSITION = {
    "initial_hands": {seat: list(hand) for seat, hand in {
        "A": "11114568", "B": "12334556", "C": "11122357", "D": "43712149",
    }.items()},
    "dealer": "D",
    "player": "C",
    "history": [{"player": seat, "action": action} for seat, action in [
        ("D", ("attack_after_block", "1", "4")),
        ("A", ("pass", None, None)),
        ("B", ("pass", None, None)),
        ("C", ("pass", None, None)),
        ("D", ("attack_after_block", "1", "7")),
        ("A", ("pass", None, None)),
        ("B", ("pass", None, None)),
        ("C", ("receive", "7", None)),
        ("C", ("attack", None, "2")),
        ("D", ("receive", "2", None)),
        ("D", ("attack", None, "4")),
        ("A", ("receive", "4", None)),
        ("A", ("attack", None, "1")),
        ("B", ("pass", None, None)),
        ("C", ("pass", None, None)),
        ("D", ("pass", None, None)),
        ("A", ("attack_after_block", "5", "1")),
        ("B", ("receive", "1", None)),
        ("B", ("attack", None, "5")),
    ]],
}


def position():
    agent = RuleBasedAgent()
    agent.TIME_SEARCH_ENABLED = False
    agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent._relative_hand_rank_table = {}
    return dc.replay(POSITION, agent), agent


def test_review_receives_gold_and_attacks_shi():
    state, agent = position()
    assert len(state.hands["B"]) == 6 and len(state.hands["D"]) == 2
    receive = agent.select_action(state, "C", state.legal_actions("C"))
    assert receive == ("receive", "5", None)
    assert agent.last_score_fallback_detail == "receive_to_stop_next_enemy_finish"
    review = agent.last_attack_candidate_snapshot["enemy_reach_counterattack"]
    assert review["enemy"] == "D" and review["declined_pieces"] == ("1",)
    pass_row, *attacks = review["routes"]
    assert {row["actions"][1][2] for row in attacks} == {"1", "2", "3"}
    assert pass_row["immediate_loss_mass"] > attacks[0]["immediate_loss_mass"]
    assert attacks[0]["ally_same_piece_mass"] > attacks[1]["ally_same_piece_mass"]
    dc.apply_action(state, "C", receive, agent)
    assert agent.select_action(state, "C", state.legal_actions("C")) == ("attack", None, "1")
    assert agent.last_score_fallback_detail == "attack_after_next_enemy_finish_comparison"


def test_next_enemy_finish_comparison_uses_public_information():
    state, agent = position()
    tracker = agent._track[id(state)]
    legal = state.legal_actions("C")
    actual = agent._compare_next_enemy_finish_routes(state, "C", legal, tracker)
    variant = deepcopy(state)
    variant.hands["A"].remove("1")
    variant.hands["D"].remove("9")
    variant.hands["A"].append("9")
    variant.hands["D"].append("1")
    variant.had_both_kings["A"] = True
    assert ("receive", "9", None) in state.legal_actions("D")
    assert ("receive", "9", None) not in variant.legal_actions("D")
    assert actual == agent._compare_next_enemy_finish_routes(variant, "C", legal, tracker)
    agent.final_shi_risk = True
    assert not agent._next_enemy_finish_position(state, "C", legal)


def test_proven_finish_can_replace_the_planned_followup(monkeypatch):
    state, agent = position()
    receive = agent.select_action(state, "C", state.legal_actions("C"))
    dc.apply_action(state, "C", receive, agent)

    def proven_finish(self, state, player, actions):
        self._set_decision_reason("tsume")
        self._set_score_fallback_detail("high_score_20")
        self.last_rule_search_authority = "proven"
        return ("attack", None, "2")

    monkeypatch.setattr(CurrentAgent, "_select_action_with_measurement", proven_finish)
    assert agent.select_action(state, "C", state.legal_actions("C")) == ("attack", None, "2")
    assert agent.last_score_fallback_detail == "high_score_20"
    assert "enemy_reach_counterattack" not in agent.last_attack_candidate_snapshot


def ally_shi_position():
    state, agent = position()
    for seat, action in [
        ("C", ("receive", "5", None)),
        ("C", ("attack", None, "1")),
        ("D", ("pass", None, None)),
        ("A", ("receive", "1", None)),
        ("A", ("attack", None, "1")),
        ("B", ("pass", None, None)),
    ]:
        dc.apply_action(state, seat, action, agent)
    return state, agent


def test_review_passes_ally_shi_to_keep_the_higher_finish():
    state, agent = ally_shi_position()
    chosen = agent.select_action(state, "C", state.legal_actions("C"))
    assert chosen == ("pass", None, None)
    assert agent.last_score_fallback_detail == "pass_ally_shi_compare_finish_score"
    review = agent.last_attack_candidate_snapshot["ally_shi_finish_comparison"]
    assert review["ally"] == "A" and review["intervening_enemy"] == "D"
    assert review["applied"] and review["declined_pieces"] == ("1",)
    assert review["ally_sample_min_score"] == review["own_ceiling_after_shi_return"] == 20
    assert review["ally_expected_score_on_return"] > 20
    assert not agent._track[id(state)].get("my_shi_approval_pending")

    dc.apply_action(state, "C", chosen, agent)
    assert state.legal_actions("D") == [("pass", None, None)]
    dc.apply_action(state, "D", ("pass", None, None), agent)
    dc.apply_action(state, "A", ("attack_after_block", "6", "8"), agent)
    assert state.finished and state.team_score["AC"] == 50


def test_ally_shi_handoff_requires_a_likely_return_and_an_adequate_score(monkeypatch):
    state, agent = ally_shi_position()
    tracker = agent._track[id(state)]
    interrupted = deepcopy(state)
    interrupted.hands["D"] = ["1", "9"]
    monkeypatch.setattr(agent, "_weighted_hands_after_ready_passes",
                        lambda *args: ([(state, 1.0), (interrupted, 1.0)] * 12, ()))
    unsafe = agent._compare_ally_shi_finish(state, "C", tracker)
    assert not unsafe["applied"] and unsafe["return_mass"] == 0.5

    stronger = deepcopy(state)
    stronger.hands["C"] = list("1169")
    weaker_ally = deepcopy(stronger)
    weaker_ally.hands["A"] = list("23")
    monkeypatch.setattr(agent, "_weighted_hands_after_ready_passes",
                        lambda *args: ([(weaker_ally, 1.0)] * 16, ()))
    comparison = agent._compare_ally_shi_finish(stronger, "C", tracker)
    assert not comparison["applied"]
    assert comparison["ally_sample_min_score"] == 20 and comparison["own_ceiling_after_shi_return"] == 50
