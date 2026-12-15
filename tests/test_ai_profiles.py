from __future__ import annotations

from pathlib import Path

import pytest

import backend.app as app_module
from goita_ai2.rule_based import RuleBasedAgent as CurrentRuleBasedAgent
from goita_ai2.rule_based_beginner_upper import RuleBasedAgent as BeginnerUpperRuleBasedAgent
from goita_ai2.rule_based_intermediate_lower import RuleBasedAgent as IntermediateLowerRuleBasedAgent
from goita_ai2.rule_based_intermediate_middle import RuleBasedAgent as IntermediateMiddleRuleBasedAgent
from goita_ai2.rule_based_intermediate_middle2 import RuleBasedAgent as IntermediateMiddle2RuleBasedAgent
from goita_ai2.rule_based_intermediate_middle3 import RuleBasedAgent as IntermediateMiddle3RuleBasedAgent
from goita_ai2.experimental_ai2 import RuleBasedAgent as ExperimentalAI2RuleBasedAgent
from goita_ai2.neural_agent import NeuralAgent


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def manual_opening_report_game(monkeypatch):
    hands = {seat: list(hand) for seat, hand in {
        "A": "11233557", "B": "11123578", "C": "12234459", "D": "14461161",
    }.items()}
    monkeypatch.setattr(app_module, "create_hands_for_deal_mode", lambda *args, **kwargs: hands)
    monkeypatch.setattr(app_module, "_schedule_ai_background_search", lambda *args: None)
    game = app_module._create_game_obj(dealer="B", ai_profile="experimental_ai2")
    for agent in game["agents"].values():
        agent.TIME_SEARCH_ENABLED = False
        agent._relative_hand_rank_table = {}
    return game


def test_ai2_records_the_dealt_hand_after_a_manual_dealer_opening(manual_opening_report_game):
    game = manual_opening_report_game
    state = game["state"]
    app_module._vrc_solo_apply_action(game, "B", ("attack_after_block", "1", "7"))

    assert state.hands["B"].count("1") == 2
    for seat, agent in game["agents"].items():
        assert agent._get_my_initial_hand(state) == game["init_hands"][seat]
        assert agent._get_my_initial_hand(state) is not game["init_hands"][seat]
    assert game["agents"]["B"]._track[id(state)]["my_init_count"]["1"] == 3


@pytest.mark.parametrize("risk,attack,detail", [
    (False, "1", "attack_second_shi_show_remaining_reserve"),
    (True, "2", "attack_avoid_enemy_piece_count"),
])
def test_ai2_second_attack_prefers_a_real_shi_reserve_in_safe_mode(manual_opening_report_game, risk, attack, detail):
    game = manual_opening_report_game
    game["debug_final_shi_risk"] = risk
    history = (
        ("B", ("attack_after_block", "1", "7")),
        ("C", ("pass", None, None)), ("D", ("pass", None, None)),
        ("A", ("receive", "7", None)), ("A", ("attack", None, "3")),
        ("B", ("pass", None, None)), ("C", ("pass", None, None)), ("D", ("pass", None, None)),
        ("A", ("attack_after_block", "1", "5")),
    )
    for seat, action in history:
        app_module._vrc_solo_apply_action(game, seat, action)
    app_module._apply_agent_turn(game, "B")
    assert game["log"][-1].startswith("B: receive 5 ")
    receive_detail = "enemy_later_receive" if risk else "receive_late_same_piece_preserve_royal"
    assert f"[AI:score_fallback/{receive_detail}]" in game["log"][-1]
    app_module._apply_agent_turn(game, "B")
    assert game["log"][-1].startswith(f"B: attack {attack} ")
    assert f"[AI:score_fallback/{detail}]" in game["log"][-1]
    assert game["state"].hands["B"].count("1") == (2 if risk else 1)


@pytest.mark.parametrize("lance_score,planned_lance,shi_block,expected_shi_score", [
    (100.0, False, "3", 150.0),
    (100.0, False, "1", 90.0),  # no shi left after both actions
    (100.0, True, "3", 90.0),
    (1e8 + 40, False, "3", 90.0),
])
def test_ai2_second_attack_signal_keeps_concrete_lance_routes(
    manual_opening_report_game, lance_score, planned_lance, shi_block, expected_shi_score,
):
    game = manual_opening_report_game
    state = game["state"]
    app_module._vrc_solo_apply_action(game, "B", ("attack_after_block", "1", "7"))
    for seat in ("C", "D", "A"):
        app_module._vrc_solo_apply_action(game, seat, ("pass", None, None))
    agent = game["agents"]["B"]
    if planned_lance:
        agent._track[id(state)]["planned_attack_intent"] = {
            "attack_piece": "2", "success_condition": {"partner_receives": True},
        }
    rows = [{"action": ("attack_after_block", "3", "2"), "score": lance_score},
            {"action": ("attack_after_block", shi_block, "1"), "score": 90.0}]
    agent._adjust_second_attack_signal_scores(state, "B", rows)
    assert rows[0]["score"] == lance_score
    assert rows[1]["score"] == expected_shi_score


def test_public_eight_card_receive_proof_is_exported_without_attack_alternatives():
    import json
    import urllib.parse
    from types import SimpleNamespace

    snapshot = {"public_receive_proof": {
        "source": "public_information", "proven": True, "receive": "3",
        "hand_size_before": 8, "minimum_score": 40,
    }}
    raw = app_module._format_ai_attack_candidates(SimpleNamespace(last_attack_candidate_snapshot=snapshot))
    assert raw.startswith(" [AI-CANDIDATES:")
    payload = raw.split("[AI-CANDIDATES:", 1)[1][:-1]
    assert json.loads(urllib.parse.unquote(payload)) == snapshot


def test_ai_profiles_are_available() -> None:
    assert app_module.DEFAULT_AI_PROFILE == "intermediate_middle3"
    assert set(app_module.AI_PROFILES) == {
        "current",
        "experimental_ai2",
        "neural",
        "intermediate_middle3",
        "intermediate_middle2",
        "intermediate_middle",
        "intermediate_lower",
        "beginner_upper",
    }
    assert app_module.AI_PROFILES["current"]["class"] is CurrentRuleBasedAgent
    assert app_module.AI_PROFILES["experimental_ai2"]["class"] is ExperimentalAI2RuleBasedAgent
    assert app_module.AI_PROFILES["neural"]["class"] is NeuralAgent
    assert app_module.AI_PROFILES["intermediate_middle3"]["class"] is IntermediateMiddle3RuleBasedAgent
    assert app_module.AI_PROFILES["intermediate_middle2"]["class"] is IntermediateMiddle2RuleBasedAgent
    assert app_module.AI_PROFILES["intermediate_middle"]["class"] is IntermediateMiddleRuleBasedAgent
    assert app_module.AI_PROFILES["intermediate_lower"]["class"] is IntermediateLowerRuleBasedAgent
    assert app_module.AI_PROFILES["beginner_upper"]["class"] is BeginnerUpperRuleBasedAgent


def test_profile_defaults_use_middle3_and_keep_development_surfaces_on_ai2() -> None:
    assert app_module._normalize_ai_profile(None) == "intermediate_middle3"
    assert app_module._normalize_ai_profile("unknown-profile") == "intermediate_middle3"
    assert app_module._create_game_obj(dealer="A")["ai_profile"] == "intermediate_middle3"

    backend = (ROOT / "backend" / "app.py").read_text(encoding="utf-8")
    assert '_create_game_obj(dealer="A", ai_profile="experimental_ai2")' in backend
    assert 'else "experimental_ai2"' in backend
    assert '"intermediate_middle3" if is_score_room(game_id)' in backend
    assert 'ai_profile="intermediate_middle2"' in backend


def test_intermediate_lower_profile_creates_frozen_agents() -> None:
    agents = app_module._create_agents("intermediate_lower")
    assert set(agents) == {"A", "B", "C", "D"}
    assert all(isinstance(agent, IntermediateLowerRuleBasedAgent) for agent in agents.values())
    assert all(agent.me == seat for seat, agent in agents.items())


def test_intermediate_middle_profile_is_isolated_from_current_ai() -> None:
    agents = app_module._create_agents("intermediate_middle")
    assert set(agents) == {"A", "B", "C", "D"}
    assert all(isinstance(agent, IntermediateMiddleRuleBasedAgent) for agent in agents.values())
    assert all(not isinstance(agent, CurrentRuleBasedAgent) for agent in agents.values())
    assert all(agent.__class__.__module__ == "goita_ai2.intermediate_middle.agent" for agent in agents.values())
    package_files = (ROOT / "goita_ai2" / "intermediate_middle").glob("*.py")
    assert all("goita_ai2.current_ai" not in path.read_text(encoding="utf-8") for path in package_files)


def test_intermediate_middle2_profile_is_a_frozen_current_ai_snapshot() -> None:
    agents = app_module._create_agents("intermediate_middle2")
    assert set(agents) == {"A", "B", "C", "D"}
    assert all(not isinstance(agent, CurrentRuleBasedAgent) for agent in agents.values())
    assert all(agent.__class__.__module__ == "goita_ai2.intermediate_middle2.agent" for agent in agents.values())
    package_files = (ROOT / "goita_ai2" / "intermediate_middle2").glob("*.py")
    assert all("goita_ai2.current_ai" not in path.read_text(encoding="utf-8") for path in package_files)


def test_intermediate_middle3_is_a_fully_isolated_ai2_snapshot() -> None:
    agents = app_module._create_agents("intermediate_middle3")
    assert set(agents) == {"A", "B", "C", "D"}
    assert all(isinstance(agent, IntermediateMiddle3RuleBasedAgent) for agent in agents.values())
    assert all(not isinstance(agent, CurrentRuleBasedAgent) for agent in agents.values())
    assert all(not isinstance(agent, ExperimentalAI2RuleBasedAgent) for agent in agents.values())
    assert all(agent.__class__.__module__ == "goita_ai2.intermediate_middle3.agent" for agent in agents.values())
    package = ROOT / "goita_ai2" / "intermediate_middle3"
    package_files = package.glob("*.py")
    for path in package_files:
        source = path.read_text(encoding="utf-8")
        assert "goita_ai2.current_ai" not in source
        assert "goita_ai2.experimental_ai2" not in source
    assert (package / "data" / "neural_policy.json").is_file()
    assert (package / "data" / "human-response-patterns.json").is_file()
    model = agents["A"]._neural_model()
    assert model is not None
    assert model.__class__.__module__ == "goita_ai2.intermediate_middle3.neural_policy"
    persistence = (package / "persistence.py").read_text(encoding="utf-8")
    assert "background_search_value_intermediate_middle3.json" in persistence
    assert "GOITA_AI_INTERMEDIATE_MIDDLE3_ADAPTIVE_VALUE_PATH" in persistence
    response_store = (package / "generic_response_store.py").read_text(
        encoding="utf-8"
    )
    assert "generic-response-patterns-intermediate-middle3.json" in response_store
    assert (
        "GOITA_AI_INTERMEDIATE_MIDDLE3_GENERIC_RESPONSE_PATTERN_PATH"
        in response_store
    )


def test_settings_fallback_contains_all_profiles() -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    zh = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    en = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")
    assert '<option value="current">強化中AI</option>' in html
    assert '<option value="experimental_ai2">強化中AI2</option>' in html
    assert '<option value="neural">ニューラル</option>' in html
    assert '<option value="intermediate_middle3" selected>中級者（中3）</option>' in html
    assert '<option value="intermediate_middle2">中級者（中2）</option>' in html
    assert '<option value="intermediate_middle">中級者（中）</option>' in html
    assert '<option value="intermediate_lower">中級者（下）</option>' in html
    assert '<option value="beginner_upper">初級者（上）</option>' in html
    assert "opt.textContent = uiText(label)" in html
    assert '"中級者（中）": "中级（中阶）"' in zh
    assert '"中級者（中2）": "中级（中阶2）"' in zh
    assert '"中級者（中3）": "中级（中阶3）"' in zh
    assert '"強化中AI2": "强化中AI2"' in zh
    assert '"ニューラル": "神经网络"' in zh
    assert '"中級者（中）": "Intermediate (Middle)"' in en
    assert '"中級者（中2）": "Intermediate (Middle 2)"' in en
    assert '"中級者（中3）": "Intermediate (Middle 3)"' in en
    assert '"強化中AI2": "AI in Development 2"' in en
    assert '"ニューラル": "Neural"' in en


def test_private_room_management_includes_middle3_choice() -> None:
    app_module.setup_supporter_rooms()
    payload = app_module._room_management_payload(app_module.PRIVATE_A_GID)

    assert payload["ai_profiles"]["intermediate_middle3"] == "中級者（中3）"
    assert payload["ai_profile"] in payload["ai_profiles"]


def test_neural_primary_log_distinguishes_selected_and_rule_actions() -> None:
    class Agent:
        last_neural_shadow = {
            "available": True,
            "mode": "primary",
            "recommended_action": ["pass", None, None],
            "selected_action": ["pass", None, None],
            "rule_action": ["receive", "1", None],
            "match": False,
            "applied": True,
            "safety_locked": False,
            "margin": 5.523,
            "elapsed_ms": 3.6,
        }

    log = app_module._format_neural_shadow(Agent())

    assert "NEURAL-PRIMARY" in log
    assert "採用=パス" in log
    assert "ニューラル候補=パス" in log
    assert "現AI=しで受ける" in log
    assert "ニューラル候補を採用" in log


def test_neural_primary_log_explains_low_confidence_strong_rule_fallback() -> None:
    class Agent:
        last_neural_shadow = {
            "available": True,
            "mode": "primary",
            "recommended_action": ["attack", None, "3"],
            "selected_action": ["attack", None, "1"],
            "rule_action": ["attack", None, "1"],
            "match": False,
            "applied": False,
            "safety_locked": False,
            "confidence_deferred": True,
            "margin": 1.282,
            "elapsed_ms": 3.0,
        }

    log = app_module._format_neural_shadow(Agent())

    assert "強い戦術を覆す確信が不足したため現AIを採用" in log


def test_neural_primary_log_marks_hidden_block_only_disagreement() -> None:
    class Agent:
        last_neural_shadow = {
            "available": True,
            "mode": "primary",
            "recommended_action": ["attack_after_block", "2", "2"],
            "selected_action": ["attack_after_block", "1", "2"],
            "rule_action": ["attack_after_block", "1", "2"],
            "match": False,
            "applied": False,
            "safety_locked": False,
            "confidence_deferred": True,
            "block_only_disagreement": True,
            "protect_attack_reserve": True,
            "margin": 0.160,
            "elapsed_ms": 3.0,
        }

    log = app_module._format_neural_shadow(Agent())

    assert "伏せ駒のみ不一致" in log
    assert "連続攻めの駒を残すため現AIを採用" in log
    assert "香を伏せて" not in log


def test_neural_primary_log_explains_unstoppable_finish_preservation() -> None:
    class Agent:
        last_neural_shadow = {
            "available": True,
            "mode": "primary",
            "recommended_action": ["receive", "2", None],
            "selected_action": ["pass", None, None],
            "rule_action": ["pass", None, None],
            "match": False,
            "applied": False,
            "safety_locked": False,
            "confidence_deferred": True,
            "protect_unstoppable_finish": True,
            "margin": 5.018,
            "elapsed_ms": 3.0,
        }

    log = app_module._format_neural_shadow(Agent())

    assert "一巡確定の攻め駒を残すため現AIを採用" in log


def test_neural_tiebreak_log_explains_current_ai_close_choice() -> None:
    class Agent:
        last_neural_shadow = {
            "available": True,
            "mode": "tiebreak",
            "recommended_action": ["attack", None, "3"],
            "selected_action": ["attack", None, "3"],
            "rule_action": ["attack", None, "1"],
            "match": False,
            "applied": True,
            "safety_locked": False,
            "current_choice_status": "close",
            "current_score_gap": 2.0,
            "margin": 1.25,
            "elapsed_ms": 3.0,
        }

    log = app_module._format_neural_shadow(Agent())

    assert "NEURAL-TIEBREAK" in log
    assert "現AIの僅差候補からニューラル候補を採用" in log
    assert "現AI差=2.000" in log


def test_neural_tiebreak_log_explains_clear_current_ai_choice() -> None:
    class Agent:
        last_neural_shadow = {
            "available": True,
            "mode": "tiebreak",
            "recommended_action": ["pass", None, None],
            "selected_action": ["receive", "9", None],
            "rule_action": ["receive", "9", None],
            "match": False,
            "applied": False,
            "safety_locked": False,
            "current_choice_status": "clear",
            "margin": 2.139,
            "elapsed_ms": 5.0,
        }

    log = app_module._format_neural_shadow(Agent())

    assert "現AIの候補差が明確なため現AIを採用" in log


def test_neural_tiebreak_log_distinguishes_global_first_choice() -> None:
    class Agent:
        last_neural_shadow = {
            "available": True,
            "mode": "tiebreak",
            "recommended_action": ["attack", None, "7"],
            "global_recommended_action": ["attack", None, "2"],
            "selected_action": ["attack", None, "7"],
            "rule_action": ["attack", None, "6"],
            "match": False,
            "applied": True,
            "safety_locked": False,
            "current_choice_status": "close",
            "current_score_gap": 0.0,
            "margin": 0.709,
            "elapsed_ms": 5.0,
        }

    log = app_module._format_neural_shadow(Agent())

    assert "ニューラル候補=飛で攻める" in log
    assert "全体第1候補=香で攻める" in log


if __name__ == "__main__":
    test_ai_profiles_are_available()
    test_profile_defaults_use_middle3_and_keep_development_surfaces_on_ai2()
    test_intermediate_lower_profile_creates_frozen_agents()
    test_intermediate_middle_profile_is_isolated_from_current_ai()
    test_intermediate_middle2_profile_is_a_frozen_current_ai_snapshot()
    test_intermediate_middle3_is_a_fully_isolated_ai2_snapshot()
    test_settings_fallback_contains_all_profiles()
    test_private_room_management_includes_middle3_choice()
    print("AI_PROFILES_TEST_OK")
