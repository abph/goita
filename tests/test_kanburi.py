import asyncio
from collections import Counter

import pytest
from fastapi import HTTPException

from backend import app as room
from goita_ai2.state import GoitaState


@pytest.fixture
def table(monkeypatch):
    game = room._create_game_obj(dealer="A")
    game.update(human_seats={"A": "host", "B": "guest"}, ai_seats=["D"])
    monkeypatch.setitem(room.GAMES, room.MAIN_GID, game)
    monkeypatch.setattr(room.manager, "broadcast_update", lambda *_: asyncio.sleep(0))
    return game


def invite(seat="C", gid=room.MAIN_GID):
    return asyncio.run(room.set_ai_seat(gid, seat, client_id="host", kanburi=True))


def test_invite_on_empty_or_ai_seat_and_replace(table):
    profile = table["ai_profile"]
    assert invite()["ai_seats"] == ["C", "D"]
    assert table["ai_profile"] == profile
    for viewer in ("A", "W"):
        view = room.get_state(room.MAIN_GID, viewer, "host" if viewer == "A" else "")
        assert view["kanburi_seat"] == "C"
        assert view["player_names"]["C"] == "寒ブリくん"
        assert view["kanburi_reaction"]["cue"] == "hello"
        assert 0 < view["kanburi_reaction"]["remaining_ms"] <= 3000
    assert not table["chat_messages"] and not table["kifu_moves"]
    assert not table["player_names"]["C"]
    with pytest.raises(HTTPException) as exc:
        invite("D")
    assert exc.value.status_code == 409
    asyncio.run(room.set_ai_seat(room.MAIN_GID, "C", enabled=True))
    assert "kanburi_seat" not in table and "C" in table["ai_seats"]
    invite("D")
    asyncio.run(room.claim_seat(room.MAIN_GID, "D", "new-player"))
    assert "kanburi_seat" not in table and "kanburi_reaction" not in table
    assert "D" not in table["ai_seats"]


def test_human_seats_and_special_rooms_are_protected(table, monkeypatch):
    for seat in ("A", "B"):
        with pytest.raises(HTTPException):
            invite(seat)
    monkeypatch.setitem(room.GAMES, room.DEBUG_GID, table)
    with pytest.raises(HTTPException):
        invite("D", room.DEBUG_GID)
    assert table["human_seats"] == {"A": "host", "B": "guest"}
    monkeypatch.setitem(room.GAMES, room.PRIVATE_A_GID, table)
    invite("D", room.PRIVATE_A_GID)
    asyncio.run(room.set_ai_seat(room.PRIVATE_A_GID, "D", enabled=False))
    assert "kanburi_seat" not in table and not table["ai_seats"]


def test_follows_shuffle_and_new_round_but_not_greeting(table):
    invite()
    room._shuffle_waiting_room_seats(table)
    seat = table["kanburi_seat"]
    assert seat in ("B", "D") and seat in table["ai_seats"]
    asyncio.run(room.reset_game(room.MAIN_GID, requester="A", client_id="host", keep_score=True))
    fresh = room.GAMES[room.MAIN_GID]
    assert fresh["kanburi_seat"] == seat
    assert "kanburi_reaction" not in fresh


@pytest.mark.parametrize("hidden", ["9", "2"])
def test_reactions_ignore_hidden_piece_and_pass_and_expire(table, hidden):
    invite()
    own = list("11234579")
    rest = list((Counter(room.PIECE_TOTALS) - Counter(own)).elements())
    hands = {"A": own, **{s: rest[i::3] for i, s in enumerate("BCD")}}
    table.update(state=GoitaState(hands, dealer="A"), init_hands=hands, is_started=True)
    table.pop("kanburi_reaction")
    room._apply_recorded_room_action(table, "A", ("attack_after_block", hidden, "1"))
    event = table["kanburi_reaction"]
    assert event[0] == "pawn"
    room._apply_recorded_room_action(table, "B", ("pass", None, None))
    assert table["kanburi_reaction"] == event
    table["kanburi_reaction"] = ("pawn", 0)
    assert "kanburi_reaction" not in room.get_state(room.MAIN_GID, "W")
    assert len(table["kifu_moves"]) == 2 and not table["chat_messages"]


@pytest.mark.parametrize("actor,reach,win", [
    ("C", "reach", "win"), ("A", "partner_reach", "partner_win"), ("D", "danger", "loss"),
])
def test_reach_and_finish_override_active_speech(table, actor, reach, win):
    invite()
    table["board"][actor]["attack"] = ["3", "4", "5", None]
    room._kanburi_react(table, actor, "attack", "5")
    assert table["kanburi_reaction"][0] == reach
    table["state"].finished = True
    room._kanburi_react(table, actor, "attack", "2")
    assert table["kanburi_reaction"][0] == win
