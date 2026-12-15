"""Experimental room profile that ranks legal actions using only the neural policy."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

from goita_ai2.neural_policy import Action, NeuralPolicyModel, live_state_payload
from goita_ai2.state import GoitaState


MODEL_PATH = Path(__file__).resolve().parent / "experimental_ai2" / "data" / "neural_only_policy.json"


@lru_cache(maxsize=1)
def _load_policy() -> NeuralPolicyModel:
    return NeuralPolicyModel.load(MODEL_PATH)


class NeuralAgent:
    def __init__(self, name: str = "ニューラル"):
        self.name = name
        self.me = "A"
        self.last_decision_reason = ""
        self._state: GoitaState | None = None
        self._initial_hand: tuple[str, ...] = ()
        self._history: list[dict] = []

    def bind_player(self, player: str) -> None:
        self.me = player

    def remember_dealt_hand(self, state: GoitaState, hand: Sequence[str]) -> None:
        if state is not self._state:
            self._state = state
            self._initial_hand = tuple(hand)
            self._history.clear()

    def on_public_action(self, state: GoitaState, player: str, action: Action) -> None:
        action_type, block, attack = action
        if state is not self._state:
            hand = list(state.hands[self.me])
            if player == self.me:
                # Simulation can notify after applying the first move without seeding the deal.
                hand.extend(piece for piece in (block, attack) if piece is not None)
            self.remember_dealt_hand(state, hand)

        if action_type == "attack_after_block" and player != self.me:
            block = None
        self._history.append({"player": player, "action": (action_type, block, attack)})

    def select_action(self, state: GoitaState, player: str, actions: Sequence[Action]) -> Action:
        if not actions:
            raise ValueError("neural policy requires at least one legal action")
        self.remember_dealt_hand(state, state.hands[player])
        payload = live_state_payload(
            state, player, initial_hand=self._initial_hand, history=self._history,
        )
        chosen, _ = _load_policy().rank_actions(payload, actions)[0]
        self.last_decision_reason = "neural_only"
        return chosen
