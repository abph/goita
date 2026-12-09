"""AI2 compares late receipts and complete continuations without a fixed pass tax."""
import copy
from collections import Counter
from types import SimpleNamespace

import pytest

from goita_ai2.decision_check import apply_action, replay
from goita_ai2.experimental_ai2 import RuleBasedAgent
from goita_ai2.current_ai.agent import RuleBasedAgent as CurrentAgent
from goita_ai2.current_ai.endgame import ForcedWinStatus
from goita_ai2.current_ai import generic_response_store as stores
from goita_ai2.current_ai.information_set_search import (
    InformationSetSearchCancelled, InformationSetSearchDeadline, InformationSetSearchOutcome,
)
from goita_ai2.state import GoitaState


@pytest.fixture(autouse=True)
def independent_store(monkeypatch):
    monkeypatch.setattr(stores, "_GENERIC_RESPONSE_PATTERN_STORE", stores.GenericResponsePatternStore())


def position(*, rotate=0, swap_royals=False, agent_class=RuleBasedAgent):
    seats = {seat: "ABCD"[(index + rotate) % 4] for index, seat in enumerate("ABCD")}
    piece = lambda p: {"8": "9", "9": "8"}.get(p, p) if swap_royals else p
    hands = {"A": "31827714", "B": "31443231", "C": "25161115", "D": "46259151"}
    state = GoitaState({seats[s]: [piece(p) for p in h] for s, h in hands.items()}, dealer=seats["A"])
    agent = agent_class()
    agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent._relative_hand_rank_table = {}
    agent.bind_player(seats["A"])
    agent._ensure_trackers(state)
    history = [
        ("A", ("attack_after_block", "1", "7")),
        ("B", ("pass", None, None)), ("C", ("pass", None, None)), ("D", ("pass", None, None)),
        ("A", ("attack_after_block", "3", "7")),
        ("B", ("pass", None, None)), ("C", ("pass", None, None)),
        ("D", ("receive", "9", None)), ("D", ("attack", None, "5")),
        ("A", ("pass", None, None)), ("B", ("pass", None, None)),
        ("C", ("receive", "5", None)), ("C", ("attack", None, "6")),
        ("D", ("receive", "6", None)), ("D", ("attack", None, "5")),
    ]
    for seat, action in history:
        actor = seats[seat]
        kind, block, attack = (action[0], piece(action[1]), piece(action[2]))
        if kind == "pass": state.apply_pass(actor)
        elif kind == "receive": state.apply_receive(actor, block)
        elif kind == "attack": state.apply_attack(actor, attack)
        else: state.apply_attack_after_block(actor, block, attack)
        agent.on_public_action(state, actor, (kind, block, attack))
    return state, agent, seats["A"]


def test_only_ai2_removes_late_non_shi_offsets_and_preserves_other_terms():
    state, agent, seat = position()
    for action, offset in [(("pass", None, None), -10000), (("receive", "8", None), 1000)]:
        raw = CurrentAgent._score_receive_phase(agent, state, seat, action[0], action[1])
        assert agent._score_receive_phase(state, seat, action[0], action[1]) == raw - offset
    tracker = agent._track[id(state)]
    for attack, count in [("5", 1), ("1", 2)]:
        state.current_attack = attack
        tracker["enemy_attack_counts"][state.attacker] = count
        for kind, block in [("pass", None), ("receive", "8")]:
            assert agent._score_receive_phase(state, seat, kind, block) == CurrentAgent._score_receive_phase(
                agent, state, seat, kind, block)


def test_proven_receive_is_not_reweighted(monkeypatch):
    state, agent, seat = position()
    monkeypatch.setattr(agent, "_forced_win_result_after_receive_action", lambda *args:
                        SimpleNamespace(status=ForcedWinStatus.PROVEN, minimum_score=30))
    assert agent._score_receive_phase(state, seat, "receive", "8") == 1e8 + 30


def test_same_piece_receive_also_loses_the_fixed_ten_thousand_bonus(monkeypatch):
    state, agent, seat = position()
    state.current_attack = "4"
    monkeypatch.setattr(agent, "_forced_win_result_after_receive_action", lambda *args:
                        SimpleNamespace(status=ForcedWinStatus.COUNTEREXAMPLE, minimum_score=None))
    original = CurrentAgent._score_receive_phase(agent, state, seat, "receive", "4")
    assert agent._score_receive_phase(state, seat, "receive", "4") == original - 10000


def late_gold_position():
    initial_hands = {"A": "11233557", "B": "11123578", "C": "12234459", "D": "11411646"}
    history = [
        ("B", ("attack_after_block", "1", "7")),
        ("C", ("pass", None, None)), ("D", ("pass", None, None)),
        ("A", ("receive", "7", None)), ("A", ("attack", None, "3")),
        ("B", ("pass", None, None)), ("C", ("pass", None, None)), ("D", ("pass", None, None)),
        ("A", ("attack_after_block", "1", "5")),
    ]
    agent = RuleBasedAgent()
    agent.TIME_SEARCH_ENABLED = False
    agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent._relative_hand_rank_table = {}
    state = replay({"initial_hands": {seat: list(hand) for seat, hand in initial_hands.items()},
                    "dealer": "B", "player": "B",
                    "history": [{"player": seat, "action": action} for seat, action in history]}, agent)
    return state, agent


def test_report_keeps_gyoku_when_the_ordinary_score_slightly_prefers_it(monkeypatch):
    state, agent = late_gold_position()
    monkeypatch.setattr(agent, "_strategy_rank_from_axes", lambda axes: "D")
    legal = state.legal_actions("B")
    with monkeypatch.context() as old:
        old.setattr(type(agent), "LATE_RECEIVE_ROYAL_RESERVE_PENALTY", 0.0)
        assert agent.select_action(state, "B", legal) == ("receive", "8", None)

    state, agent = late_gold_position()
    monkeypatch.setattr(agent, "_strategy_rank_from_axes", lambda axes: "D")
    assert agent.select_action(state, "B", state.legal_actions("B")) == ("receive", "5", None)
    assert agent.last_score_fallback_detail == "receive_late_same_piece_preserve_royal"
    scores = {tuple(row["action"]): row["score"] for row in agent.last_attack_candidate_scores}
    assert scores[("receive", "5", None)] - scores[("receive", "8", None)] == pytest.approx(10.0)


@pytest.mark.parametrize("same_score,royal_score,attack_count,risk,adjusted", [
    (None, 10.0, 2, False, False),  # the royal is the only receive
    (-1.0, 10.0, 2, False, False),  # pruning the royal could make pass win
    (10.0, 1e8 + 40, 2, False, False),  # retain the proved royal continuation
    (10.0, 20.0, 1, False, False),
    (10.0, 20.0, 2, True, False),
    (10.0, 40.0, 3, False, True),  # a sufficiently better royal still wins
])
def test_late_royal_reserve_is_only_a_safe_preference(same_score, royal_score, attack_count, risk, adjusted):
    state, agent = late_gold_position()
    agent.final_shi_risk = risk
    agent._track[id(state)]["enemy_attack_counts"]["A"] = attack_count
    rows = [{"action": ("pass", None, None), "score": 0.0},
            {"action": ("receive", "8", None), "score": royal_score}]
    if same_score is not None:
        rows.append({"action": ("receive", "5", None), "score": same_score})
    assert agent._adjust_same_piece_receive_scores(state, "B", rows) is adjusted
    assert rows[0]["score"] == 0.0
    assert rows[1]["score"] == royal_score - (16.0 if adjusted else 0.0)
    if same_score is not None:
        assert rows[2]["score"] == same_score


@pytest.mark.parametrize("rotate,swap_royals", [(0, False), (1, False), (0, True)])
def test_report_passes_in_rotated_and_other_royal_positions(rotate, swap_royals):
    state, agent, seat = position(rotate=rotate, swap_royals=swap_royals)
    hands_before = copy.deepcopy(state.hands)
    assert agent.select_action(state, seat, state.legal_actions(seat)) == ("pass", None, None)
    result = agent._track[id(state)]["last_late_receive_comparison"]
    assert result["applied"] and result["proven"] is False
    assert (result["pass_value"] > result["receive_value"]
            or result["selection_basis"] == "royal_reserve_within_sample_dispersion")
    if result["selection_basis"] == "royal_reserve_within_sample_dispersion":
        assert abs(result["pass_value"] - result["receive_value"]) <= result["dispersion_band"] + 0.01
    assert result["public_bridge_hits"] > 0
    assert result["public_bridge_scores"] == [20, 30]
    assert all(len(plan["remaining"]) == 2
               for hand in result["attacker_hypotheses"] for plan in hand["plans"])
    assert 0 <= result["forced_round_return_mass"] <= 1
    assert "_pass" in agent.last_score_fallback_detail
    assert agent.last_rule_search_authority == "strong"
    assert agent.last_attack_candidate_snapshot["late_receive_comparison"]["chosen"] == (("pass", None, None),)
    assert state.hands == hands_before


def test_bridge_uses_public_royal_counts_and_requires_a_natural_receive(monkeypatch):
    state, agent, seat = position()
    tracker = agent._track[id(state)]
    for attack, score in [("1", 30), ("2", 30), ("4", 20)]:
        state.current_attack = attack
        assert agent._late_public_royal_bridge_score(state, seat, tracker) == score
    state.current_attack = "5"
    assert agent._late_public_royal_bridge_score(state, seat, tracker) is None
    state.current_attack = "1"
    monkeypatch.setattr(agent, "_public_unknown_piece_pool", lambda *args: Counter({"9": 1}))
    assert agent._late_public_royal_bridge_score(state, seat, tracker) is None


def test_actual_enemy_cards_do_not_change_comparison():
    results = []
    for swap in (False, True):
        state, agent, seat = position()
        if swap:
            state.hands["B"].remove("3"); state.hands["C"].remove("1")
            state.hands["B"].append("1"); state.hands["C"].append("3")
        result = agent._compare_late_receive_routes(state, seat, state.legal_actions(seat))
        assert result is not None
        result.pop("elapsed_ms")
        results.append(result)
    assert results[0] == results[1]


def enemy_reach_counterattack_position(*, search=False, swap_unseen=False, swap_lance_horse=False):
    hands = {"A": "11511442", "B": "53518324", "C": "23175136", "D": "17249611"}
    history = [
        ("A", ("attack_after_block", "1", "1")), ("B", ("pass", None, None)),
        ("C", ("receive", "1", None)), ("C", ("attack", None, "3")),
        ("D", ("pass", None, None)), ("A", ("pass", None, None)),
        ("B", ("receive", "3", None)), ("B", ("attack", None, "5")),
        ("C", ("pass", None, None)), ("D", ("pass", None, None)),
        ("A", ("receive", "5", None)), ("A", ("attack", None, "4")),
        ("B", ("receive", "4", None)), ("B", ("attack", None, "5")),
        ("C", ("receive", "5", None)), ("C", ("attack", None, "7")),
        ("D", ("receive", "7", None)), ("D", ("attack", None, "1")),
        ("A", ("receive", "1", None)), ("A", ("attack", None, "2")),
    ]
    agent = RuleBasedAgent()
    agent.TIME_SEARCH_ENABLED = search
    agent.TIME_SEARCH_BACKGROUND_ENABLED = False
    agent._relative_hand_rank_table = {}
    if swap_lance_horse:
        swap = str.maketrans("23", "32")
        hands = {seat: hand.translate(swap) for seat, hand in hands.items()}
        history = [(seat, (kind, block.translate(swap) if block else None, attack.translate(swap) if attack else None))
                   for seat, (kind, block, attack) in history]
    state = replay({"initial_hands": {seat: list(hand) for seat, hand in hands.items()},
                    "dealer": "A", "player": "B", "initial_score": {"AC": 50, "BD": 0},
                    "history": [{"player": seat, "action": action} for seat, action in history]}, agent)
    if swap_unseen:
        state.hands["C"].remove("3")
        state.hands["D"].remove("1")
        state.hands["C"].append("1")
        state.hands["D"].append("3")
    return state, agent


@pytest.mark.parametrize("search", [False, True])
def test_first_lance_at_enemy_reach_takes_own_royal_finish_route(search):
    state, agent = enemy_reach_counterattack_position(search=search)
    receive = agent.select_action(state, "B", state.legal_actions("B"))
    assert receive == ("receive", "2", None)
    assert agent.last_score_fallback_detail == "receive_stop_enemy_reach_keep_own_finish"
    assert agent.last_rule_search_authority == "strong"
    plan = agent.last_attack_candidate_snapshot["enemy_reach_counterattack"]
    assert plan["remaining_pair"] == ("1", "8")
    assert plan["proven"] is False
    assert not agent.last_neural_shadow["applied"]
    if not search:
        assert plan["previous_response"] == ("pass", None, None)

    apply_action(state, "B", receive, agent)
    attack = agent.select_action(state, "B", state.legal_actions("B"))
    assert attack == ("attack", None, "3")
    assert agent.last_score_fallback_detail == "attack_after_stopping_enemy_reach"
    assert agent.last_attack_candidate_snapshot["enemy_reach_counterattack"] == plan
    assert "pending_late_receive_route" not in agent._track[id(state)]
    apply_action(state, "B", attack)
    for seat in "CDA":
        apply_action(state, seat, ("pass", None, None))
    apply_action(state, "B", ("attack_after_block", "1", "8"))
    assert state.winner == "B" and state.team_score["BD"] == 50


def test_enemy_reach_counterattack_neither_reads_actual_hands_nor_applies_to_risk_mode():
    state, agent = enemy_reach_counterattack_position()
    alternate, alternate_agent = enemy_reach_counterattack_position(swap_unseen=True)
    review = agent._enemy_reach_counterattack(state, "B", state.legal_actions("B"))
    assert review is not None
    assert review == alternate_agent._enemy_reach_counterattack(alternate, "B", alternate.legal_actions("B"))
    agent.final_shi_risk = True
    assert agent._enemy_reach_counterattack(state, "B", state.legal_actions("B")) is None


def test_enemy_reach_counterattack_also_stops_a_horse_attack():
    state, agent = enemy_reach_counterattack_position(swap_lance_horse=True)
    receive = agent.select_action(state, "B", state.legal_actions("B"))
    assert receive == ("receive", "3", None)
    assert agent.last_score_fallback_detail == "receive_stop_enemy_reach_keep_own_finish"
    apply_action(state, "B", receive, agent)
    assert agent.select_action(state, "B", state.legal_actions("B")) == ("attack", None, "2")


def test_incomplete_comparison_and_immediate_threat_do_not_install_a_route():
    state, agent, seat = position()
    agent.LATE_RECEIVE_ROUTE_SECONDS = 0
    before = copy.deepcopy(state.hands)
    assert agent._compare_late_receive_routes(state, seat, state.legal_actions(seat)) is None
    assert getattr(agent, "_late_receive_route_context", None) is None
    assert "pending_late_receive_route" not in agent._track[id(state)]
    assert state.hands == before
    state.hands["D"] = state.hands["D"][:2]
    assert agent._compare_late_receive_routes(state, seat, state.legal_actions(seat)) is None


def test_receiving_can_win_the_comparison_and_its_followup_is_kept(monkeypatch):
    state, agent, seat = position()
    receive, attack = ("receive", "8", None), ("attack", None, "4")
    comparison = {"chosen": (receive, attack), "margin": 1000, "depth": 8, "samples": 16,
                  "proven": False, "reliable": True, "routes": [{"actions": [("pass", None, None)], "value": 0},
                                              {"actions": [receive, attack], "value": 1000}]}
    monkeypatch.setattr(agent, "_compare_late_receive_routes", lambda *args: copy.deepcopy(comparison))
    assert agent.select_action(state, seat, state.legal_actions(seat)) == receive
    before = agent._track[id(state)]["my_attack_count"]
    state.apply_receive(seat, "8")
    agent.on_public_action(state, seat, receive)
    assert agent.select_action(state, seat, state.legal_actions(seat)) == attack
    assert agent.last_score_fallback_detail == "late_receive_followup_4"
    assert agent._track[id(state)]["my_attack_count"] == before + 1


def test_unchanged_current_profile_still_has_the_original_offsets():
    state, agent, seat = position(agent_class=CurrentAgent)
    assert agent._score_receive_phase(state, seat, "pass", None) < -10000
    assert agent._score_receive_phase(state, seat, "receive", "8") > 1000


def test_reserve_preference_requires_full_receive_cover_and_no_repeat_attack():
    state, agent, seat = position()
    tracker = agent._track[id(state)]
    assert agent._late_royal_reserve_wait_available(state, seat, tracker, state.legal_actions(seat))
    state.hands[seat].remove("4"); state.hands[seat].append("2")
    assert not agent._late_royal_reserve_wait_available(state, seat, tracker, state.legal_actions(seat))
    state.hands[seat].remove("2"); state.hands[seat].remove("1"); state.hands[seat].extend(["4", "3"])
    assert not agent._late_royal_reserve_wait_available(state, seat, tracker, state.legal_actions(seat))


def test_other_players_plan_from_their_own_hand_not_our_missing_piece():
    state, agent, seat = position()
    # A physically consistent worst-case alternative: D has the fourth gold.
    state.hands["D"].remove("4"); state.hands["D"].append("5")
    state.hands["C"].remove("5"); state.hands["C"].append("4")
    for actor in "ABC":
        state.apply_pass(actor)
    tracker = agent._track[id(state)]
    actions = state.legal_actions("D")
    before = [agent._late_other_action_value(state, "D", action, tracker) for action in actions]
    state.hands["A"].remove("4"); state.hands["A"].append("3")
    after = [agent._late_other_action_value(state, "D", action, tracker) for action in actions]
    assert before == after
    assert actions[max(range(len(actions)), key=lambda index: before[index])][2] == "5"


def test_receiving_and_finishing_are_detected_even_at_a_search_leaf():
    state = GoitaState({"A": ["1", "2"], "B": ["3", "5"],
                        "C": ["5", "6"], "D": ["4", "1"]}, dealer="A")
    state.turn, state.phase, state.attacker, state.current_attack = "D", "receive", "C", "4"
    agent = RuleBasedAgent()
    final = agent._late_immediate_finish(state)
    assert final is not None and final.finished and final.winner == "D"
    assert not state.finished and state.hands["D"] == ["4", "1"]


def test_receive_comparison_is_exported_even_without_an_attack_candidate():
    import json
    from urllib.parse import unquote
    from backend.app import _format_ai_attack_candidates
    snapshot = {"late_receive_comparison": {"chosen": [("pass", None, None)], "proven": False}}
    suffix = _format_ai_attack_candidates(SimpleNamespace(last_attack_candidate_snapshot=snapshot))
    assert suffix.startswith(" [AI-CANDIDATES:")
    assert json.loads(unquote(suffix.split(":", 1)[1][:-1]))["late_receive_comparison"]["proven"] is False


def test_low_confidence_comparison_does_not_override_the_baseline(monkeypatch):
    state, agent, seat = position()
    comparison = {"chosen": (("pass", None, None),), "margin": 10000, "depth": 10,
                  "samples": 48, "proven": False, "reliable": False,
                  "selection_basis": "paired_route_value"}
    monkeypatch.setattr(agent, "_compare_late_receive_routes", lambda *args: copy.deepcopy(comparison))
    assert agent.select_action(state, seat, state.legal_actions(seat)) == ("receive", "8", None)
    assert agent._track[id(state)]["last_late_receive_comparison"]["applied"] is False
    assert not agent.last_score_fallback_detail.startswith("late_receive_")


def test_generic_dictionary_records_only_the_final_adopted_response(monkeypatch):
    recorded = []
    def record(self, state, player, actions, baseline, selected, **evidence):
        recorded.append(selected)
        return False
    monkeypatch.setattr(CurrentAgent, "_record_generic_response_evidence", record)
    state, agent, seat = position()
    chosen = agent.select_action(state, seat, state.legal_actions(seat))
    assert chosen == ("pass", None, None)
    assert all(action == chosen for action in recorded)
    assert agent._late_receive_deferred_records is None


def test_extra_route_comparison_does_not_run_in_background(monkeypatch):
    import threading
    state, agent, seat = position()
    agent._time_search_cancel_event = threading.Event()
    monkeypatch.setattr(agent, "_timed_search_sample_states", lambda *args: pytest.fail("extra background search"))
    assert agent._compare_late_receive_routes(state, seat, state.legal_actions(seat)) is None


@pytest.mark.parametrize("limit", ["time_limit", "node_limit"])
def test_deeper_partial_results_never_replace_the_completed_paired_comparison(monkeypatch, limit):
    state, agent, seat = position()
    # Establish the fully compared shallow values on the same weighted worlds.
    agent.LATE_RECEIVE_ROUTE_DEPTH = 6
    complete = agent._compare_late_receive_routes(state, seat, state.legal_actions(seat))
    agent.LATE_RECEIVE_ROUTE_DEPTH = 10
    search = agent._information_set_search_bundle

    def limited_search(*args, **kwargs):
        depth, history = args[5], args[10]
        if len(history) == 1 and depth == 9:
            # A completed pass-only score from the deeper iteration must not leak.
            return InformationSetSearchOutcome(1e9, tuple((w.index, 1e9) for w in args[1]), 0)
        if len(history) == 2 and depth == 8 and history[0][1] == "receive":
            raise InformationSetSearchDeadline(limit)
        return search(*args, **kwargs)

    monkeypatch.setattr(agent, "_information_set_search_bundle", limited_search)
    result = agent._compare_late_receive_routes(state, seat, state.legal_actions(seat))
    assert result["status"] == "budget_limited" and result["stop_reason"] == limit
    assert result["depth"] == 6 and result["completed_depths"] == [6]
    assert result["target_depth"] == 10
    assert result["routes"] == complete["routes"]
    assert result["chosen"] == complete["chosen"] == (("pass", None, None),)
    assert result["pass_value"] == complete["pass_value"]
    assert result["receive_value"] == complete["receive_value"]
    assert agent._late_receive_route_context is None


def test_server_timeout_keeps_completed_pass_and_logs_the_actual_depth(monkeypatch):
    state, agent, seat = position()
    search = agent._information_set_search_bundle

    def limited_search(*args, **kwargs):
        if len(args[10]) == 1 and args[5] == 9:
            raise InformationSetSearchDeadline("time_limit")
        return search(*args, **kwargs)

    monkeypatch.setattr(agent, "_information_set_search_bundle", limited_search)
    assert agent.select_action(state, seat, state.legal_actions(seat)) == ("pass", None, None)
    assert agent.last_score_fallback_detail == "late_receive_routes_depth_6_samples_48_pass_budget_limited"
    review = agent.last_attack_candidate_snapshot["late_receive_comparison"]
    assert review["applied"] and review["status"] == "budget_limited"
    assert review["completed_depths"] == [6]
    assert agent.last_rule_search_authority == "strong"


def test_no_completed_comparison_keeps_baseline_but_exports_timeout(monkeypatch):
    state, agent, seat = position()
    agent.LATE_RECEIVE_ROUTE_SECONDS = 0
    assert agent.select_action(state, seat, state.legal_actions(seat)) == ("receive", "8", None)
    review = agent.last_attack_candidate_snapshot["late_receive_comparison"]
    assert review["status"] == "incomplete" and not review["applied"]
    assert review["stop_reason"] == "time_limit" and review["completed_depths"] == []
    assert "pass_value" not in review and "receive_value" not in review
    # A later unrelated decision must not inherit the old timeout explanation.
    state.apply_receive(seat, "8")
    agent.on_public_action(state, seat, ("receive", "8", None))
    agent.select_action(state, seat, state.legal_actions(seat))
    assert "late_receive_comparison" not in agent.last_attack_candidate_snapshot


def test_public_state_cancellation_discards_even_completed_old_iterations(monkeypatch):
    state, agent, seat = position()
    search = agent._information_set_search_bundle

    def cancelled_search(*args, **kwargs):
        if len(args[10]) == 1 and args[5] == 9:
            raise InformationSetSearchCancelled()
        return search(*args, **kwargs)

    monkeypatch.setattr(agent, "_information_set_search_bundle", cancelled_search)
    assert agent._compare_late_receive_routes(state, seat, state.legal_actions(seat)) is None
    assert agent._late_receive_comparison_attempt["stop_reason"] == "cancelled"
    assert agent._late_receive_comparison_attempt["completed_depths"] == [6]
    assert agent._late_receive_route_context is None
