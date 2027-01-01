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


def test_partner_echo_overrides_receive(table):
    invite()
    table["board"]["C"]["attack"][0] = "4"
    table["state"].hands["A"] = list("11233445")
    effects = room._apply_recorded_room_action(table, "A", ("attack_after_block", "1", "4"))
    assert "kakarigotae" in effects
    assert table["kanburi_reaction"][0] == "echo"


@pytest.mark.parametrize("actor,attacks,expected", [
    ("B", "222", "three_lances"), ("D", "322", "danger"),
    ("C", "222", "reach"), ("A", "222", "partner_reach"),
])
def test_three_enemy_lance_attacks(table, actor, attacks, expected):
    invite()
    table["board"][actor]["attack"] = [*attacks, None]
    room._kanburi_react(table, actor, "attack", attacks[-1])
    assert table["kanburi_reaction"][0] == expected


@pytest.mark.parametrize("first,second", [("8", "9"), ("9", "8")])
@pytest.mark.parametrize("hidden", [True, False])
def test_both_royals_must_be_public(table, first, second, hidden):
    invite()
    table.pop("kanburi_reaction")
    table["board"]["B"]["receive"][0] = first
    table["board"]["B"]["receive_hidden"][0] = hidden
    table["board"]["D"]["receive"][0] = second
    room._kanburi_react(table, "D", "receive", None)
    assert (table["kanburi_reaction"][0] == "both_royals") is not hidden
    table["kanburi_reaction"] = ("expired", 0)
    table["board"]["D"]["attack"][0] = "3"
    room._kanburi_react(table, "D", "attack", "3")
    assert table["kanburi_reaction"][0] != "both_royals"


@pytest.mark.parametrize("automatic", [True, False])
def test_partner_lap_after_last_pass_only(table, automatic):
    invite()
    own = list("11234589")
    rest = list((Counter(room.PIECE_TOTALS) - Counter(own)).elements())
    hands = {"A": own, **{s: rest[i::3] for i, s in enumerate("BCD")}}
    table.update(state=GoitaState(hands, dealer="A"), init_hands=hands, is_started=True)
    opening = ("attack_after_block", "1", "9" if automatic else "3")
    room._apply_recorded_room_action(table, "A", opening)
    if automatic:
        room._advance_public_one_lap(table, table["state"], "A", opening)
    else:
        for actor in "BCD":
            assert table["kanburi_reaction"][0] != "partner_lap"
            room._apply_recorded_room_action(table, actor, ("pass", None, None))
    assert table["kanburi_reaction"][0] == "partner_lap"
    assert len(table["kifu_moves"]) == 4


@pytest.mark.parametrize("pair,expected", [("55", "double_loss"), ("89", "royal_pair"), ("15", "loss")])
def test_enemy_double_finish(table, pair, expected):
    invite()
    table["state"].turn = "B"
    table["state"].hands["B"] = list(pair)
    table["board"]["B"]["attack"] = ["1", "3", "4", None]
    room._apply_recorded_room_action(table, "B", ("attack_after_block", *pair))
    assert table["kanburi_reaction"][0] == expected


@pytest.mark.parametrize("auto_start", [True, False])
@pytest.mark.parametrize("seat,ac,bd,expected", [
    ("C", 20, 120, True), ("D", 20, 120, False),
    ("D", 140, 20, True), ("C", 20, 110, False),
])
def test_comeback_at_round_start(table, seat, ac, bd, expected, auto_start):
    invite(seat)
    table.update(total_team_score={"AC": ac, "BD": bd}, is_started=True)
    asyncio.run(room.reset_game(room.MAIN_GID, requester="A", client_id="host",
                                keep_score=True, auto_start=auto_start))
    fresh = room.GAMES[room.MAIN_GID]
    if not auto_start:
        assert "kanburi_reaction" not in fresh
        asyncio.run(room.start_game(room.MAIN_GID, "A", "host"))
    assert (fresh.get("kanburi_reaction", ("",))[0] == "comeback") is expected


def test_every_pool_has_multiple_lines_and_correct_odds(monkeypatch):
    for cue, (face, lines) in room.kanburi.LINES.items():
        assert face in {"nice", "smile", "thinking", "sorry", "happy", "surprised"}
        assert len({text for _, text in lines}) == len(lines) >= 2
        rolls = iter(range(100))
        monkeypatch.setattr(room.kanburi.secrets, "randbelow", lambda limit: next(rolls))
        actual = Counter(room.kanburi.choose(cue) for _ in range(100))
        assert actual == {text: weight for weight, text in lines}
        if cue == "partner_win":
            assert list(actual.values()) == [30, 25, 20, 15, 7, 3]


def test_draw_once_per_utterance_for_every_viewer(table, monkeypatch):
    invite()
    rolls = iter([0, 99])
    monkeypatch.setattr(room.kanburi.secrets, "randbelow", lambda limit: next(rolls))
    for expected in ("さすが相方！", "一生ついていきます！"):
        room._kanburi_say(table, "partner_win")
        for seat, client in (("A", "host"), ("W", ""), ("B", "guest"), ("W", "")):
            event = room.get_state(room.MAIN_GID, seat, client)["kanburi_reaction"]
            assert (event["cue"], event["face"], event["text"]) == ("partner_win", "happy", expected)
    assert not table["chat_messages"] and not table["kifu_moves"]


def test_same_voice_line_gets_a_new_id_only_when_spoken_again():
    event = ("hello", 123.75, "寒ブリ、参上！")
    first = room.kanburi.public_reaction(event, 3000)
    refresh = room.kanburi.public_reaction(event, 1800)
    later = room.kanburi.public_reaction(("hello", 140.5, event[2]), 3000)
    assert first["id"] == refresh["id"] != later["id"]


def test_kanburi_voice_files_match_existing_lines():
    import re
    from pathlib import Path

    frontend = Path(__file__).resolve().parents[1] / "frontend"
    script = (frontend / "kanburiVoice.js").read_text(encoding="utf-8")
    entries = re.findall(r'\["([^"]+)", "([a-z-]+)"\]', script)
    lines = {line for _, pool in room.kanburi.LINES.values() for _, line in pool}
    audio = frontend / "sounds" / "kanburi"
    assert len(entries) == len(dict(entries)) >= 19
    assert {line for line, _ in entries} <= lines
    assert {name for _, name in entries} == {file.stem for file in audio.glob("*.mp3")}


def test_only_tenth_exposed_pawn_gets_sold_out_reaction(table):
    invite()
    for seat in "ABCD":
        table["board"][seat]["attack"][:2] = ["1", "1"]
    table["board"]["B"]["receive"][:2] = ["1", "1"]
    table["board"]["B"]["receive_hidden"][0] = True
    room._kanburi_react(table, "A", "attack", "1")
    assert table["kanburi_reaction"][0] == "partner_pawn_two"
    table["board"]["B"]["receive_hidden"][0] = False
    room._kanburi_react(table, "A", "attack", "1")
    assert table["kanburi_reaction"][0] == "last_pawn"


def test_receive_from_enemy_in_reach_then_return_a_pawn(table):
    invite()
    table["board"]["B"]["attack"] = ["4", "3", "1", None]
    table["kifu_moves"] = [["1", "", "し"]]
    table["board"]["C"]["receive"][0] = "1"
    room._record_public_action(table, "C", ("receive", "1", None))
    assert table["kanburi_reaction"][0] == "own_save"
    table["board"]["C"]["attack"][0] = "1"
    room._record_public_action(table, "C", ("attack", None, "1"))
    assert table["kanburi_reaction"][0] == "pawn_return"


@pytest.mark.parametrize("other,actor,cue", [
    ("B", "D", "enemy_pair_reach"), ("C", "A", "team_reach"), ("BCD", "A", "all_reach"),
])
def test_simultaneous_reaches(table, other, actor, cue):
    invite()
    for seat in other + actor:
        table["board"][seat]["attack"][:3] = ["1", "3", "4"]
    room._kanburi_react(table, actor, "attack", "4")
    assert table["kanburi_reaction"][0] == cue


@pytest.mark.parametrize("scores,actor,cue", [
    ((90, 100), "A", "lead"), ((100, 90), "B", "lost_lead"),
    ((120, 110), "C", "one_more"), ((120, 140), "A", "decider"),
    ((0, 130), "B", "shutout"), ((130, 100), "C", "match_win"),
    ((110, 130), "D", "match_loss"),
])
def test_score_reactions_use_current_move_once(table, scores, actor, cue):
    invite()
    table["total_team_score"] = dict(zip(("AC", "BD"), scores))
    table["state"].finished = True
    room._kanburi_react(table, actor, "attack", "3")
    assert table["kanburi_reaction"][0] == cue
    assert tuple(table["total_team_score"].values()) == scores
    table["practice_replay_active"] = True
    room._kanburi_react(table, actor, "attack", "3")
    assert table["kanburi_reaction"][0] in ("win", "partner_win", "loss")


def test_big_comeback_survives_round_reset(table):
    invite()
    table["total_team_score"] = {"AC": 0, "BD": 100}
    room._kanburi_round_start(table)
    table["total_team_score"]["AC"] = 130
    asyncio.run(room.reset_game(room.MAIN_GID, requester="A", client_id="host", keep_score=True))
    fresh = room.GAMES[room.MAIN_GID]
    fresh["state"].finished = True
    room._kanburi_react(fresh, "A", "attack", "3")
    assert fresh["kanburi_reaction"][0] == "big_win"


def test_thinking_line_stays_fixed_through_timer_reset(table):
    invite()
    table.update(is_started=True)
    table["state"].turn = "C"
    room._arm_turn_timeout(room.MAIN_GID)
    line = room.get_state(room.MAIN_GID, "W")["kanburi_thinking"]
    room._arm_turn_timeout(room.MAIN_GID)
    assert line == room.get_state(room.MAIN_GID, "A", "host")["kanburi_thinking"]
    assert line in {text for _, text in room.kanburi.LINES["thinking"][1]}
