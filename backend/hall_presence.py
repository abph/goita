"""Transient walking avatars on the lobby and public table sockets."""
from __future__ import annotations

import asyncio
import json
import math
import secrets
from dataclasses import dataclass

from fastapi import WebSocketDisconnect


@dataclass
class Visitor:
    client: str
    name: str
    can_walk: bool
    avatar: str
    changed: asyncio.Event
    pose: tuple | None = None
    sender: asyncio.Task | None = None


class HallPresence:
    def __init__(self):
        self.visitors = {}

    def watch(self, socket, client, name, *, can_walk):
        if socket in self.visitors:
            return
        # A reconnect can arrive before the old socket's disconnect.
        for old, visitor in list(self.visitors.items()):
            if visitor.client == client:
                self.leave(old)
        visitor = Visitor(client, name, can_walk, secrets.token_hex(6), asyncio.Event())
        self.visitors[socket] = visitor
        visitor.changed.set()
        visitor.sender = asyncio.create_task(self._send(socket, visitor))

    def move(self, socket, raw):
        visitor = self.visitors.get(socket)
        if not visitor or not visitor.can_walk or len(raw) > 96:
            return
        try:
            values = json.loads(raw)
        except ValueError:
            return
        if not isinstance(values, list) or len(values) != 3:
            return
        if not all(type(v) in (int, float) and -16 <= v <= 16 for v in values):
            return
        x, z, yaw = values
        # The regular hall can have a third row of tables.
        if abs(x) > 5.83 or abs(z) > 11.86 or abs(yaw) > math.tau + 0.001:
            return
        pose = (round(x, 2), round(z, 2), round(yaw, 3))
        if visitor.pose != pose:
            visitor.pose = pose
            self._notify_others(socket)

    def leave(self, socket):
        visitor = self.visitors.pop(socket, None)
        if visitor:
            if visitor.sender is not asyncio.current_task():
                visitor.sender.cancel()
            if visitor.pose:
                self._notify_others(socket)

    def _notify_others(self, socket):
        for other, visitor in self.visitors.items():
            if other is not socket:
                visitor.changed.set()

    async def _send(self, socket, visitor):
        # Each viewer has one dirty bit, never a queue of old positions.
        try:
            while True:
                await visitor.changed.wait()
                visitor.changed.clear()
                walkers = [[v.avatar, v.name, *v.pose] for v in self.visitors.values()
                           if v is not visitor and v.pose]
                await socket.send_json({"type": "hall_walkers", "walkers": walkers})
                await asyncio.sleep(0.2)
        except (OSError, RuntimeError, WebSocketDisconnect):
            pass
        finally:
            if self.visitors.get(socket) is visitor:
                self.leave(socket)
