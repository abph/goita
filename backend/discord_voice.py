"""Track the total occupancy of the explicitly published Discord voice channels."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

GATEWAY = "wss://gateway.discord.gg/?v=10&encoding=json"
INTENTS = (1 << 0) | (1 << 7)  # Guilds and voice states
LOGGER = logging.getLogger(__name__)
TRANSPORT_LOGGER = logging.getLogger(f"{__name__}.transport")
TRANSPORT_LOGGER.setLevel(logging.WARNING)  # Debug frame logs include the identify token.


def is_discord_id(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{16,19}", value) is not None


class DiscordVoicePresence:
    def __init__(self, token: str, guild_id: str):
        self._token = token.strip()
        self._guild_id = guild_id.strip()
        self._channels: frozenset[str] = frozenset()
        self._task: asyncio.Task | None = None
        self.count: int | None = None

    @property
    def configured(self) -> bool:
        return bool(self._token and is_discord_id(self._guild_id))

    async def set_channels(self, channels: list[str]) -> None:
        selected = frozenset(channels) if self.configured else frozenset()
        if selected == self._channels:
            return
        previous = self._task
        self._channels = selected
        self.count = None
        if previous is not None:
            previous.cancel()
        self._task = asyncio.create_task(self._run(selected)) if selected else None
        if previous is not None:
            await asyncio.gather(previous, return_exceptions=True)

    async def _run(self, channels: frozenset[str]) -> None:
        delay = 5
        while True:
            synchronized = False
            try:
                async with connect(GATEWAY, open_timeout=10, close_timeout=2,
                                   max_size=8 * 1024 * 1024, max_queue=4, logger=TRANSPORT_LOGGER) as socket:
                    await self._listen(socket, channels)
            except (OSError, asyncio.TimeoutError, WebSocketException, ValueError, TypeError, KeyError) as error:
                LOGGER.info("Discord voice gateway disconnected (%s)", type(error).__name__)
            finally:
                if asyncio.current_task() is self._task:
                    synchronized = self.count is not None
                    self.count = None
            delay = 5 if synchronized else min(delay * 2, 300)
            await asyncio.sleep(delay)

    async def _listen(self, socket, channels: frozenset[str]) -> None:
        hello = json.loads(await asyncio.wait_for(socket.recv(), timeout=10))
        if hello.get("op") != 10:
            return
        interval = float(hello["d"]["heartbeat_interval"]) / 1000
        if not 0 < interval < 300:
            return
        await socket.send(json.dumps({"op": 2, "d": {
            "token": self._token, "intents": INTENTS,
            "properties": {"os": "render", "browser": "sorou-goita", "device": "sorou-goita"},
            "large_threshold": 50,
        }}))
        loop = asyncio.get_running_loop()
        heartbeat_at = loop.time() + interval * random.random()
        pending_ack = False
        sequence = None
        occupants: set[str] = set()
        bots: set[str] = set()
        synchronized = False
        while True:
            try:
                timeout = max(0.0, heartbeat_at - loop.time())
                if not timeout:
                    raise TimeoutError
                message = json.loads(await asyncio.wait_for(socket.recv(), timeout=timeout))
            except (asyncio.TimeoutError, TimeoutError):
                if pending_ack:
                    return
                await socket.send(json.dumps({"op": 1, "d": sequence}))
                pending_ack = True
                heartbeat_at = loop.time() + interval
                continue

            opcode = message.get("op")
            if opcode == 1:
                await socket.send(json.dumps({"op": 1, "d": sequence}))
                pending_ack = True
            elif opcode == 11:
                pending_ack = False
            elif opcode in (7, 9):
                return
            elif opcode == 0:
                sequence = message.get("s", sequence)
                event = message.get("t")
                data = message.get("d") or {}
                if event == "GUILD_CREATE" and data.get("id") == self._guild_id:
                    bots = {user["id"] for member in data.get("members", ())
                            if (user := member.get("user") or {}).get("bot") and user.get("id")}
                    occupants = {
                        state["user_id"] for state in data.get("voice_states", ())
                        if state.get("channel_id") in channels and state.get("user_id")
                        and state["user_id"] not in bots and not self._is_bot(state)
                    }
                    synchronized = True
                    self.count = len(occupants)
                elif event == "GUILD_DELETE" and data.get("id") == self._guild_id:
                    synchronized = False
                    occupants.clear()
                    bots.clear()
                    self.count = None
                elif (event == "VOICE_STATE_UPDATE" and synchronized
                      and data.get("guild_id") == self._guild_id and (user := data.get("user_id"))):
                    if self._is_bot(data):
                        bots.add(user)
                    if data.get("channel_id") in channels and user not in bots:
                        occupants.add(user)
                    else:
                        occupants.discard(user)
                    self.count = len(occupants)

    @staticmethod
    def _is_bot(state: dict) -> bool:
        return bool(((state.get("member") or {}).get("user") or {}).get("bot"))
