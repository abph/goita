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
