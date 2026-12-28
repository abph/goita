import asyncio
from collections import Counter

import pytest

from backend import app as game_app
from goita_ai2.state import GoitaState


@pytest.mark.parametrize("attack", game_app.PIECE_TOTALS)
def test_public_exhaustion_for_each_piece(attack):
    board = game_app._new_board_snapshot()
    required = {attack}
    if attack not in ("1", "2"):
        required.update(("8", "9"))
    pieces = [piece for piece in sorted(required) for _ in range(game_app.PIECE_TOTALS[piece])]
    pieces.remove(attack)
    board["A"]["attack"][0] = attack
    for index, piece in enumerate(pieces):
        board["ABCD"[index // 4]]["receive"][index % 4] = piece
    assert game_app._public_one_lap_attacks(board, "A", placed_attack=attack) == [attack]
    board["A"]["attack"][0] = None
    assert attack in game_app._public_one_lap_attacks(board, "A")

    # A matching physical piece face down tells the table nothing about its face.
    board["A"]["receive_hidden"][0] = True
    assert (attack in game_app._public_one_lap_attacks(board, "A")) == (attack in ("8", "9"))
    board["A"]["attack"][0] = attack
    assert bool(game_app._public_one_lap_attacks(board, "A", placed_attack=attack)) == (attack in ("8", "9"))


@pytest.mark.parametrize("path", ["human", "ai", "bridge"])
def test_forced_passes_return_the_turn_and_remain_in_kifu(monkeypatch, path):
    own = list("11775689")
    remainder = list((Counter(game_app.PIECE_TOTALS) - Counter(own)).elements())
    hands = {"A": own, **{seat: remainder[index::3] for index, seat in enumerate("BCD")}}
    game = game_app._create_game_obj(dealer="A")
    state = GoitaState(hands, dealer="A")
    game.update(state=state, init_hands=hands, is_started=True, human_seats={"A": "owner"}, ai_seats=[])
    game_id = "public-one-lap-test"
    monkeypatch.setitem(game_app.GAMES, game_id, game)
    monkeypatch.setattr(game_app, "_schedule_ai_background_search", lambda *_: None)
    monkeypatch.setattr(game_app.manager, "broadcast_update", lambda *_: asyncio.sleep(0))

    pass_rows = [[str(index), "パス", ""] for index in range(1, 4)]
    game.update(trace_mode=path != "bridge", trace_move_index=0,
                trace_moves=[["0", "玉", "王"], *pass_rows])
    opening = ("attack_after_block", "8", "9")
    assert "9" in game_app.get_state(game_id, "A", "owner")["forced_cycle_attacks"]
    assert game_app.get_state(game_id, "W")["forced_cycle_attacks"] == []
    if path == "human":
        request = game_app.StepRequest(
            player="A", client_id="owner",
            action=game_app.ActionModel(action_type=opening[0], block=opening[1], attack=opening[2]),
        )
        result = asyncio.run(game_app._step_unlocked(game_id, request))
        assert result["state"]["turn"] == "A"
    elif path == "ai":
        assert game_app._apply_agent_turn(game, "A", forced_action=opening)["status"] == "ok"
    else:
        game_app._vrc_solo_apply_action(game, "A", opening)
    assert (state.turn, state.phase) == ("A", "attack")
    if path != "bridge":
        assert game["trace_move_index"] == 4
        assert not game.get("trace_diverged")
    assert game["kifu_moves"][-3:] == pass_rows
    assert len(game["kifu_move_times"]) == len(game["kifu_moves"])
    assert "[EFFECT:forced_cycle]" in game["log"][-4]
    assert game["log"][-3:] == [f"{seat}: pass [AUTO-CYCLE]" for seat in "BCD"]

    # The first rook is still receivable. The second will cycle even though
    # the other royal remains face down rather than publicly exposed.
    game["trace_mode"] = False
    assert "7" not in game_app.get_state(game_id, "A", "owner")["forced_cycle_attacks"]
    game_app._vrc_solo_apply_action(game, "A", ("attack_after_block", "5", "7"))
    assert state.turn == "B"
    for seat in "BCD":
        game_app._vrc_solo_apply_action(game, seat, ("pass", None, None))
    assert "7" in game_app.get_state(game_id, "A", "owner")["forced_cycle_attacks"]
    game_app._vrc_solo_apply_action(game, "A", ("attack_after_block", "6", "7"))
    assert (state.turn, state.phase) == ("A", "attack")
    assert game["kifu_moves"][-3:] == pass_rows
    assert game_app.get_state(game_id, "A", "owner")["forced_cycle_attacks"] == []
    game_app._vrc_solo_apply_action(game, "A", ("attack_after_block", "1", "1"))
    assert state.finished
    text = game_app.get_kifu_yaml(game_id)
    exported = game_app._parse_research_kifu_text(text)
    assert exported["moves"] == game["kifu_moves"]
