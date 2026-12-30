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
    assert game.get("public_lap_finish_at") is None


def game_before_third_attack(monkeypatch, final_pair):
    own = list(final_pair + "775689")
    remainder = list((Counter(game_app.PIECE_TOTALS) - Counter(own)).elements())
    hands = {"A": own, **{seat: remainder[index::3] for index, seat in enumerate("BCD")}}
    game = game_app._create_game_obj(dealer="A")
    state = GoitaState(hands, dealer="A")
    game.update(state=state, init_hands=hands, is_started=True, human_seats={"A": "owner"}, ai_seats=[])
    game_id = "public-lap-finish-test"
    monkeypatch.setitem(game_app.GAMES, game_id, game)
    monkeypatch.setattr(game_app, "_schedule_ai_background_search", lambda *_: None)
    monkeypatch.setattr(game_app, "PUBLIC_LAP_FINISH_DELAY_SECONDS", 0.03)
    game_app._vrc_solo_apply_action(game, "A", ("attack_after_block", "8", "9"))
    game_app._vrc_solo_apply_action(game, "A", ("attack_after_block", "5", "7"))
    assert state.turn == "B"
    for seat in "BCD":
        game_app._vrc_solo_apply_action(game, seat, ("pass", None, None))
    return game_id, game, state


@pytest.mark.parametrize(("path", "final_pair", "finish_row", "points"), [
    ("human", "34", ["0", "馬", "銀"], 30),
    ("ai", "11", ["0", "し", "し"], 20),
    ("bridge", "33", ["0", "馬", "馬"], 40),
])
def test_third_unanswerable_attack_waits_then_scores_the_best_finish(monkeypatch, path, final_pair, finish_row, points):
    game_id, game, state = game_before_third_attack(monkeypatch, final_pair)
    third = ("attack_after_block", "6", "7")
    pass_rows = [[str(index), "パス", ""] for index in range(1, 4)]
    events = []

    async def broadcast(_game_id):
        events.append((state.finished, len(game["kifu_moves"])))

    monkeypatch.setattr(game_app.manager, "broadcast_update", broadcast)

    async def play():
        if path == "human":
            game.update(trace_mode=True, trace_move_index=0, trace_moves=[
                ["0", "角", "飛"], *pass_rows, finish_row,
            ])
            request = game_app.StepRequest(
                player="A", client_id="owner",
                action=game_app.ActionModel(action_type=third[0], block=third[1], attack=third[2]),
            )
            response = await game_app.step(game_id, request)
            assert response["state"]["auto_finish_pending"] is True
            assert game_app.get_legal_actions(game_id, "A", "owner") == []
            with pytest.raises(game_app.HTTPException) as error:
                await game_app.step(game_id, request)
            assert error.value.status_code == 409
        elif path == "ai":
            game.update(human_seats={}, ai_seats=["A"])
            monkeypatch.setattr(game["agents"]["A"], "select_action", lambda *_: third)
            assert (await game_app.cpu_step(game_id))["status"] == "ok"
            assert (await game_app.cpu_step(game_id))["status"] == "ignored"
        else:
            game_app._vrc_solo_apply_action(game, "A", third)
        assert not state.finished
        assert (state.turn, state.phase) == ("A", "attack")
        assert game["kifu_moves"][-3:] == pass_rows
        assert game_app.get_state(game_id, "A", "owner")["auto_finish_pending"] is True
        assert game_app.get_state(game_id, "A", "owner")["forced_cycle_attacks"] == []
        if path == "bridge":
            await game_app._vrc_solo_run_ai(game)
        else:
            await asyncio.wait_for(game_app.TURN_TIMEOUT_TASKS[game_id], 2)

    asyncio.run(play())
    if path != "bridge":
        assert events == [(False, len(game["kifu_moves"]) - 1), (True, len(game["kifu_moves"]))]
    if path == "human":
        assert game["trace_move_index"] == 5
        assert not game.get("trace_diverged")
    assert state.finished and state.winner == "A"
    assert state.team_score["AC"] == game["total_team_score"]["AC"] == points
    assert game["kifu_moves"][-4:] == [*pass_rows, finish_row]
    assert len(game["kifu_move_times"]) == len(game["kifu_moves"])
    assert game["log"][-2].endswith("[AUTO-FINISH]")
    assert game_app.get_state(game_id, "A", "owner")["auto_finish_pending"] is False
    exported = game_app._parse_research_kifu_text(game_app.get_kifu_yaml(game_id))
    assert exported["moves"] == game["kifu_moves"]


def test_third_attack_without_public_proof_still_waits_for_a_response(monkeypatch):
    game_id, game, state = game_before_third_attack(monkeypatch, "34")
    game_app._vrc_solo_apply_action(game, "A", ("attack_after_block", "7", "6"))
    assert (state.turn, state.phase) == ("B", "receive")
    assert not game_app.get_state(game_id, "A", "owner")["auto_finish_pending"]
    assert game["kifu_moves"][-1] == ["0", "飛", "角"]


def test_scheduled_finish_does_not_apply_to_a_replaced_round(monkeypatch):
    game_id, game, state = game_before_third_attack(monkeypatch, "34")

    async def replace_round():
        game_app._vrc_solo_apply_action(game, "A", ("attack_after_block", "6", "7"))
        game_app._arm_turn_timeout(game_id)
        new_game = game_app._create_game_obj(dealer="B")
        monkeypatch.setitem(game_app.GAMES, game_id, new_game)
        await asyncio.wait_for(game_app.TURN_TIMEOUT_TASKS[game_id], 2)
        assert not state.finished
        assert not new_game["state"].finished
        assert new_game["kifu_moves"] == []

    asyncio.run(replace_round())
