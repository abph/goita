import asyncio

import pytest
from fastapi import HTTPException

from backend import app as rooms


class Socket:
    def __init__(self):
        self.received = []

    async def send_json(self, payload):
        self.received.append(payload)


@pytest.fixture
def room(monkeypatch):
    game_id = rooms.PRIVATE_A_GID
    game = rooms._create_game_obj(dealer="A")
    game.update(admin_password="stream-test", human_seats={"A": "host"}, is_started=True)
    monkeypatch.setitem(rooms.GAMES, game_id, game)
    monkeypatch.setattr(rooms, "manager", rooms.ConnectionManager())
    return game_id, game


def connect(room_id, client):
    socket = Socket()
    rooms.manager.active_connections.setdefault(room_id, []).append(socket)
    rooms.manager.client_connections.setdefault((room_id, client), set()).add(socket)
    return socket


def test_only_authenticated_tab_gets_private_hands_and_board(room):
    game_id, game = room
    manager = rooms.manager
    viewer = connect(game_id, "viewer")
    same_browser = connect(game_id, "viewer")
    other = connect(game_id, "other")
    game["is_started"] = False
    initial = asyncio.run(manager.start_broadcast(viewer, game_id, "viewer", "stream-test"))
    assert initial["type"] == "broadcast_frame"
    assert all(hand == [] for hand in initial["state"]["hands"].values())
    game["is_started"] = True
    block, attack = game["state"].hands["A"][:2]
    move = ("attack_after_block", block, attack)
    rooms._apply_action(game["state"], "A", move)
    rooms._update_board_snapshot(game["board"], "A", move, hidden_receive=True)
    game["kifu_moves"].append(rooms._action_to_kifu_row("A", move))
    asyncio.run(manager.broadcast_update(game_id))
    private = viewer.received[-1]["state"]
    assert private["board_public"]["A"]["receive"][0] == block
    assert private["board_attack_numbers"]["A"][0] == 1
    assert private["hands"] == game["state"].hands
    assert len(private["hands"]["A"]) == 6
    assert "chat_messages" not in private and "admin_password" not in private
    for socket in (same_browser, other):
        assert socket.received[-1]["type"] == "update"
        assert "state" not in socket.received[-1]
    for client in ("viewer", "other"):
        normal = rooms.get_state(game_id, client_id=client, reveal_hands=1)
        assert normal["revealed_hand_seats"] == []
        assert normal["hands"]["A"] == {"count": 6}
    assert not game["revealed_hand_seats"]
    with pytest.raises(HTTPException) as exc:
        asyncio.run(rooms.claim_seat(game_id, "B", "viewer"))
    assert exc.value.status_code == 409
    manager.disconnect(viewer, game_id, "viewer")
    assert not manager.is_broadcasting(game_id, "viewer")
    assert manager.has_client_connection(game_id, "viewer")


def test_reject_non_private_wrong_credentials_and_seated_clients(room, monkeypatch):
    game_id, game = room
    manager = rooms.manager
    monkeypatch.setitem(rooms.GAMES, rooms.MAIN_GID, game)
    for target, client, password in (
        (rooms.MAIN_GID, "visitor", "stream-test"),
        (game_id, "visitor", "wrong"),
        (game_id, "host", "stream-test"),
        (game_id, "", "stream-test"),
    ):
        viewer = connect(target, client)
        assert asyncio.run(manager.start_broadcast(viewer, target, client, password)) == {"type": "broadcast_end"}
        assert viewer not in manager.broadcast_viewers


@pytest.mark.parametrize("reason", ["password", "seat"])
def test_revocation_before_sending_a_new_frame(room, reason):
    game_id, game = room
    manager = rooms.manager
    viewer = connect(game_id, "viewer")
    game["admin_password_hash"] = rooms.hash_admin_password("new-password")
    assert asyncio.run(manager.start_broadcast(viewer, game_id, "viewer", "new-password"))["type"] == "broadcast_frame"
    if reason == "password":
        game["admin_password_hash"] = ""
    else:
        game["human_seats"]["B"] = "viewer"
    asyncio.run(manager.broadcast_update(game_id))
    assert viewer.received == [{"type": "broadcast_end"}]
    assert not manager.is_broadcasting(game_id, "viewer")
