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
