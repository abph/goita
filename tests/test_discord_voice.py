import asyncio
import json

import httpx
import pytest

from backend import app as app_module
from backend.discord_voice import INTENTS, DiscordVoicePresence
from backend.room_settings_persistence import load_room_settings


GUILD = "100000000000000001"
OTHER_GUILD = "100000000000000002"
FIRST = "100000000000000003"
SECOND = "100000000000000004"
PRIVATE = "100000000000000005"


def test_gateway_counts_only_selected_channels_without_double_counting():
    presence = DiscordVoicePresence("test-token", GUILD)

    def voice(user, channel, guild=GUILD, **fields):
        return {"user_id": user, "guild_id": guild, "channel_id": channel, **fields}

    def event(name, data):
        return {"op": 0, "t": name, "d": data}

    bot = {"user": {"id": "bot", "bot": True}}
    packets = [
        ({"op": 10, "d": {"heartbeat_interval": 45000}}, None),
        (event("VOICE_STATE_UPDATE", voice("early", FIRST)), None),
        (event("GUILD_CREATE", {"id": GUILD, "members": [bot], "voice_states": [
            voice("a", FIRST), voice("b", SECOND), voice("c", PRIVATE), voice("bot", FIRST),
        ]}), None),
        (event("VOICE_STATE_UPDATE", voice("a", SECOND)), 2),
        (event("VOICE_STATE_UPDATE", voice("outsider", FIRST, OTHER_GUILD)), 2),
        (event("VOICE_STATE_UPDATE", voice("new-bot", SECOND, member={"user": {"bot": True}})), 2),
        (event("VOICE_STATE_UPDATE", voice("new-bot", FIRST)), 2),
        (event("VOICE_STATE_UPDATE", voice("b", PRIVATE)), 2),
        (event("VOICE_STATE_UPDATE", voice("a", None)), 1),
        (event("GUILD_DELETE", {"id": GUILD, "unavailable": True}), 0),
        ({"op": 7}, None),
    ]

    class Socket:
        async def recv(self):
            message, expected = packets.pop(0)
            assert presence.count == expected
            return json.dumps(message)

        async def send(self, packet):
            message = json.loads(packet)
            if message["op"] == 2:
                assert message["d"]["intents"] == INTENTS

    asyncio.run(presence._listen(Socket(), frozenset({FIRST, SECOND})))
    assert not packets


def test_admin_switch_persists_and_public_api_returns_only_count(monkeypatch, tmp_path):
    class Presence:
        configured = True
        count = None

        async def set_channels(self, channels):
            self.channels = channels
            self.count = 3 if channels else None

    presence = Presence()
    normal = {"mode": "normal", "channel_ids": []}
    path = tmp_path / "room-settings.json"
    monkeypatch.setattr(app_module, "DISCORD_VOICE", presence)
    monkeypatch.setattr(app_module, "ROOM_SETTINGS_PATH", path)
    monkeypatch.setitem(app_module.LOBBY_ROOM_SETTINGS, "discord_voice", normal)
    payload = {"main_room_count": 4, "private_room_count": 4, "discord_voice": {
        "mode": "count", "channel_ids": [FIRST, SECOND, FIRST],
    }}

    async def run():
        transport = httpx.ASGITransport(app=app_module.app)
        async with app_module.app.router.lifespan_context(app_module.app), httpx.AsyncClient(
            transport=transport, base_url="http://test",
        ) as client:
            assert (await client.get("/api/discord-voice")).json() == {"count": None}
            assert (await client.put("/admin/api/settings", json=payload)).status_code == 401
            (await client.post("/admin/api/login", json={"password": app_module.LOBBY_ADMIN_PASSWORD})).raise_for_status()
            response = (await client.put("/admin/api/settings", json=payload)).raise_for_status()
            expected = {"mode": "count", "channel_ids": [FIRST, SECOND]}
            assert response.json()["discord_voice"] == {**expected, "bot_configured": True}
            assert load_room_settings(path)["__lobby__"]["discord_voice"] == expected
            assert presence.channels == [FIRST, SECOND]
            current = await client.get("/api/discord-voice")
            assert current.json() == {"count": 3}
            assert current.headers["cache-control"] == "no-store"
            assert (await client.get("/games/list")).json()["discord_voice_enabled"] is True

            invalid = {**payload, "discord_voice": {"mode": "count", "channel_ids": ["bad-id"]}}
            assert (await client.put("/admin/api/settings", json=invalid)).status_code == 400
            assert (await client.get("/api/discord-voice")).json() == {"count": 3}

            payload["discord_voice"] = {**expected, "mode": "normal"}
            assert (await client.put("/admin/api/settings", json=payload)).status_code == 200
            assert (await client.get("/api/discord-voice")).json() == {"count": None}
            assert (await client.get("/games/list")).json()["discord_voice_enabled"] is False
            assert load_room_settings(path)["__lobby__"]["discord_voice"] == payload["discord_voice"]

    asyncio.run(run())


@pytest.mark.parametrize("channels", [[], ["not-a-channel"]])
def test_count_mode_requires_valid_channel_ids(channels):
    with pytest.raises(ValueError):
        app_module._normalized_discord_voice_settings(
            app_module.DiscordVoiceSettings(mode="count", channel_ids=channels),
        )
