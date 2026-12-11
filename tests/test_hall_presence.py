import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import backend.app as app
from backend.hall_presence import HallPresence


class Socket:
    def __init__(self):
        self.messages = asyncio.Queue()
        self.cookies = {}
        self.url = SimpleNamespace(scheme="wss", netloc="example.org")
        self.headers = {"origin": "https://example.org"}

    async def send_json(self, payload):
        self.messages.put_nowait(payload)

    async def receive(self):
        return await asyncio.wait_for(self.messages.get(), 2)


def test_walkers_coalesce_updates_and_leave_when_seated_or_disconnected():
    async def exercise():
        hall = HallPresence()
        clients = [Socket() for _ in range(16)]
        for i, sock in enumerate(clients):
            hall.watch(sock, f"private-{i}", "同じ名前", can_walk=True)
            hall.move(sock, f"[0,{i / 2},1]")
        for sock in clients:
            view = await sock.receive()
            assert len(view["walkers"]) == len({row[0] for row in view["walkers"]}) == 15
            assert "private-" not in json.dumps(view)
        for n in range(50):
            hall.move(clients[0], f"[0,0,{n / 100}]")
        for invalid in ("[true,0,0]", "[0,NaN,0]", "[1,2]", "[100,0,0]", "x" * 100):
            hall.move(clients[0], invalid)
        assert (await clients[1].receive())["walkers"][0][2:] == [0, 0, 0.49]
        assert clients[0].messages.empty()
        seated = Socket()
        hall.watch(seated, "private-0", "同じ名前", can_walk=False)
        hall.leave(clients[0])
        hall.move(seated, "[0,1,2]")
        assert len((await seated.receive())["walkers"]) == 15
        assert len((await clients[1].receive())["walkers"]) == 14
        for sock in clients:
            hall.leave(sock)
        assert (await seated.receive())["walkers"] == []
        hall.leave(seated)
        assert not hall.visitors

    asyncio.run(exercise())


def test_hall_count_and_transient_walking_chat(monkeypatch):
    manager = app.ConnectionManager()
    monkeypatch.setattr(app, "manager", manager)
    monkeypatch.setattr(app, "GAMES", {})
    app.setup_main_rooms()

    async def exercise():
        hall = manager.hall
        walker, other, seated, outside, hidden = [Socket() for _ in range(5)]
        manager.active_connections["lobby"] = [walker, other, outside, hidden]
        monkeypatch.setattr(manager, "hidden_client_ids", lambda: {"hidden"})
        assert app.list_rooms()["hall_count"] == 0
        app._watch_hall(walker, "lobby", "private-first", "same")
        app._watch_hall(other, "lobby", "private-second", "same")
        app._watch_hall(seated, "main", "private-seated", "same")
        hall.watch(hidden, "hidden", "operator", can_walk=False)
        assert app.list_rooms()["hall_count"] == 3
        await manager.broadcast_hall_count()
        for client in manager.active_connections["lobby"]:
            assert client.messages.get_nowait() == {"type": "hall_count", "count": 3}
        assert seated.messages.empty()
        assert not hall.chat(outside, "outside")
        assert not hall.chat(seated, "seated")
        assert not hall.chat(walker, "no position")
        hall.move(walker, "[0,0,0]")
        assert hall.chat(walker, "こんにちは" * 20)
        assert not hall.chat(walker, "too soon")
        own = await walker.receive()
        assert own["bubbles"] == [[None, "こんにちは" * 16]]
        for listener in (other, seated, hidden):
            frame = await listener.receive()
            assert frame["bubbles"] == [[frame["walkers"][0][0], "こんにちは" * 16]]
            assert "private-" not in json.dumps(frame)
        assert outside.messages.empty()
        hall.move(walker, "[1,0,0]")
        assert "bubbles" not in await other.receive()
        replacement = Socket()
        hall.watch(replacement, "private-first", "same", can_walk=False)
        assert app.list_rooms()["hall_count"] == 3
        assert not hall.chat(walker, "disconnected")
        for sock in list(hall.visitors):
            hall.leave(sock)
        assert app.list_rooms()["hall_count"] == 0

    asyncio.run(exercise())


def test_hall_scope_and_stamps(monkeypatch):
    manager = app.ConnectionManager()
    monkeypatch.setattr(app, "manager", manager)
    monkeypatch.setattr(app, "GAMES", {})
    monkeypatch.setattr(app, "GATHERING_TABLE_META", {})
    monkeypatch.setitem(app.GATHERING_EVENT_SETTINGS, "enabled", True)
    app.setup_main_rooms()
    app.setup_manual_gathering_rooms()
    monkeypatch.setattr(app, "LAST_CHAT_TIMESTAMP", 0)
    request = SimpleNamespace(headers={"X-Goita-Member": "1"}, cookies={})

    async def exercise():
        outside = Socket()
        app._watch_hall(outside, "private", "client", "Name")
        outside.headers["origin"] = "https://elsewhere.example"
        app._watch_hall(outside, "lobby", "client", "Name")
        assert not manager.hall.visitors
        for room in ("main", app.GATHERING_TABLE_IDS[0]):
            game = app.GAMES[room]
            game["human_seats"] = {"B": "client"}
            player, viewer = Socket(), Socket()
            manager.client_connections[(room, "client")] = {player}
            manager.active_connections["lobby"] = [viewer]
            app._watch_hall(player, room, "client", "Name")
            assert not manager.hall.visitors[player].can_walk
            req = app.HallChatRequest(seat="B", client_id="client", stamp_id="nice")
            await app.post_hall_chat(room, req, request)
            assert game["chat_messages"][-1]["stamp_id"] == "nice"
            received = []
            while not viewer.messages.empty():
                event = await viewer.receive()
                if event["type"] == "hall_chat":
                    received.append(event)
            assert received == [{"type": "hall_chat", "room_id": room, "seat": "B", "message": "ナイス！"}]
            game["hall_chat_last_sent"].clear()
            req.stamp_id = "happy"
            with pytest.raises(HTTPException) as denied:
                await app.post_hall_chat(room, req, request)
            assert denied.value.status_code == 401  # guest has no member session
            assert game["chat_messages"][-1]["stamp_id"] == "nice"
            manager.disconnect(player, room, "client")
            assert not manager.hall.visitors

    asyncio.run(exercise())
