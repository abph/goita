from __future__ import annotations

import backend.app as app_module
from goita_ai2 import neural_agent
from goita_ai2.neural_policy import NeuralPolicyModel


HANDS = {seat: list(hand) for seat, hand in {
    "A": "11233557", "B": "11123578", "C": "12234459", "D": "14461161",
}.items()}


def test_neural_room_uses_model_with_all_legal_moves_and_public_history(monkeypatch):
    monkeypatch.setattr(app_module, "create_hands_for_deal_mode", lambda *args, **kwargs: HANDS)
    monkeypatch.setattr(app_module, "_schedule_ai_background_search", lambda *args: None)
    game = app_module._create_game_obj(dealer="B", ai_profile="neural")
    state = game["state"]
    app_module._vrc_solo_apply_action(game, "B", ("attack_after_block", "1", "7"))
    actions = state.legal_actions("C")
    assert len(actions) > 1
    preferred = actions[-1]

    class Policy:
        def rank_actions(self, payload, legal_actions):
            assert legal_actions == actions
            assert payload["own_initial_hand"]["2"] == 2
            assert payload["history"][0]["block"] is None
            assert payload["history"][0]["attack"] == "7"
            return [(preferred, 1.0)]

    monkeypatch.setattr(neural_agent, "_load_policy", Policy)
    assert app_module._apply_agent_turn(game, "C")["status"] == "ok"
    assert game["log"][-1].startswith(app_module._format_action("C", preferred))
    assert "[AI:neural_only]" in game["log"][-1]


def test_exported_neural_profile_plays_a_full_round(monkeypatch):
    monkeypatch.setattr(app_module, "create_hands_for_deal_mode", lambda *args, **kwargs: HANDS)
    game = app_module._create_game_obj(dealer="B", ai_profile="neural")
    state = game["state"]
    model = NeuralPolicyModel.load(neural_agent.MODEL_PATH)
    assert model.payload["training"]["correction_records"] > 0
    for _ in range(64):
        player = state.turn
        assert app_module._apply_agent_turn(game, player)["status"] == "ok"
        if state.finished:
            break
    assert state.finished
    assert all("[AI:neural_only]" in line for line in game["log"] if line[:2] in ("A:", "B:", "C:", "D:"))
