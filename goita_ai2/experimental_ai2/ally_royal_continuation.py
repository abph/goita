"""Review a speculative royal receive against the ally's continuing attack."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from goita_ai2.constants import POINTS
from goita_ai2.current_ai.endgame import ForcedWinStatus


class AllyRoyalContinuationMixin:
    ALLY_ROYAL_CONTINUATION_SAMPLES = 80
    ALLY_ROYAL_CONTINUATION_MIN_EFFECTIVE_SAMPLES = 12
    ALLY_ROYAL_CONTINUATION_MIN_SUPPORT = 0.75
    ALLY_ROYAL_CONTINUATION_MIN_ADVANTAGE = 0.10

    def _ally_guaranteed_cycle_review(self, state, player, actions, tracker):
        """Keep an ally's turn when the remaining opponent cannot receive."""
        if (self.final_shi_risk or state.phase != "receive"
                or state.attacker != self._ally_of(player)
                or state.current_attack is None or ("pass", None, None) not in actions):
            return None
        receives = [action for action in actions if action[0] == "receive"]
        if not receives:
            return None

        # Our ally attacked two seats before us. The first opponent has
        # already passed, and the next opponent is the only responder left.
        pool = self._public_unknown_piece_pool(state, player, tracker)
        if pool is None or self._forced_win_external_receivers(pool, state.current_attack):
            return None
        if any(self._forced_win_result_after_receive_action(state, player, action).status
               == ForcedWinStatus.PROVEN for action in receives):
            return None
        return {
            "source": "public_counts_and_own_hand",
            "ally": state.attacker,
            "attack": state.current_attack,
            "remaining_responder": state.next_player(player),
            "proven_cycle": True,
        }

    def _unanswered_attack_sequences(self, hand, king_used, had_both_kings):
        """Enumerate attack orders, including different legal choices of hidden blocks."""
        if len(hand) == 2:
            # The last attack can always go out once the earlier attacks have gone around.
            return {()}
        sequences = set()
        for attack in set(hand):
            for block in set(hand):
                if not self._forced_win_attack_is_legal(
                    hand, attack, block=block, king_used=king_used, had_both_kings=had_both_kings,
                ):
                    continue
                remaining = list(hand)
                remaining.remove(block)
                remaining.remove(attack)
                sequences.update(
                    (attack, *tail) for tail in self._unanswered_attack_sequences(
                        tuple(remaining), king_used, had_both_kings,
                    )
                )
        return sequences

    def _ally_royal_continuation_review(self, state, player, actions, selected):
        ally = self._ally_of(player)
        pass_action = ("pass", None, None)
        receives = [action for action in actions if action[0] == "receive"]
        if (self.final_shi_risk or state.phase != "receive" or state.attacker != ally
                or state.current_attack in (None, "1", "2", "8", "9")
                or len(state.hands[player]) != 4 or len(state.hands[ally]) not in (4, 6)
                or selected not in receives or selected[1] not in ("8", "9")
                or pass_action not in actions or any(action[1] not in ("8", "9") for action in receives)):
            return None
        tracker = self._track.get(id(state))
        if tracker is None:
            return None
        if getattr(self, "_time_search_cancel_event", None) and self._time_search_cancel_event.is_set():
            return None
        samples = self._timed_search_generate_sample_states(
            state, player, tracker, self.ALLY_ROYAL_CONTINUATION_SAMPLES,
        )
        try:
            _, worlds = self._information_set_search_worlds(state, player, tracker, samples)
        except (TypeError, ValueError):
            return None
        squared_mass = math.fsum(world.probability ** 2 for world in worlds)
        if not 0 < squared_mass <= 1 / self.ALLY_ROYAL_CONTINUATION_MIN_EFFECTIVE_SAMPLES:
            return None

        next_enemy = state.next_player(player)
        enemies = (next_enemy, self._ally_of(next_enemy))
        ready = {enemy for enemy in enemies if len(state.hands[enemy]) == 2}
        own_routes = []
        for receive in receives:
            after = self._timed_search_apply(state, player, receive)
            for attack in after.legal_actions(player):
                pair = self._remaining_hand_after_attack_action(after, player, attack[1], attack[2])
                own_routes.append((receive, attack, pair))

        sequences_by_hand = {}
        support_by_hand = defaultdict(Counter)
        own_clear = Counter()
        own_covered = Counter()
        own_direct_loss = Counter()
        interrupted = 0.0
        for world in worlds:
            sampled, weight = world.state, world.probability
            enemy_hands = {enemy: sampled.hands[enemy] for enemy in enemies}
            if self._forced_win_receive_options(enemy_hands[next_enemy], state.current_attack):
                interrupted += weight
            else:
                hand = tuple(sorted(sampled.hands[ally]))
                had_both = sampled.had_both_kings.get(ally, False)
                key = (hand, had_both)
                if key not in sequences_by_hand:
                    sequences_by_hand[key] = self._unanswered_attack_sequences(
                        hand, bool(state.king_block_used), had_both,
                    )
                safe_pieces = {piece for piece in hand if not any(
                    self._forced_win_receive_options(enemy_hand, piece)
                    for enemy_hand in enemy_hands.values()
                )}
                for sequence in sequences_by_hand[key]:
                    if safe_pieces.issuperset(sequence):
                        support_by_hand[key][sequence] += weight

            # Spending a royal can allow a subsequent royal attack. Use the
            # post-receive flag when checking which replies we can cover.
            after_royal = sampled
            for receive, attack, pair in own_routes:
                route = (receive, attack)
                receivers = {enemy: blocks for enemy, hand in enemy_hands.items()
                             if (blocks := self._forced_win_receive_options(hand, attack[2]))}
                if not receivers:
                    own_clear[route] += weight
                elif ready.intersection(receivers):
                    own_direct_loss[route] += weight
                else:
                    if not after_royal.king_block_used:
                        after_royal = self._timed_search_apply(sampled, player, receive)
                    if all(self._enemy_reach_counter_is_covered(
                        after_royal, player, enemy, blocks, pair, ready,
                    ) for enemy, blocks in receivers.items()):
                        own_covered[route] += weight

        # The ally can choose using their own hand, so use one plan per possible
        # ally hand. Do not let their plan vary with unseen opponent hands.
        ally_sequences = Counter()
        for supported in support_by_hand.values():
            sequence = max(supported, key=lambda route: (
                supported[route], route[0] == state.current_attack,
                sum(POINTS[piece] for piece in route), route,
            ))
            ally_sequences[sequence] += supported[sequence]
        pass_support = math.fsum(ally_sequences.values())
        own_support = max((own_clear[receive, attack] + own_covered[receive, attack]
                           for receive, attack, _pair in own_routes), default=0.0)
        return {
            "applied": pass_support >= self.ALLY_ROYAL_CONTINUATION_MIN_SUPPORT
            and pass_support - own_support >= self.ALLY_ROYAL_CONTINUATION_MIN_ADVANTAGE,
            "source": "weighted_public_attack_sequences", "proven": False,
            "ally": ally, "previous_receive": selected[1], "samples": len(worlds),
            "effective_samples": round(1 / squared_mass, 2),
            "pass_interruption_mass": round(interrupted, 6),
            "ally_finish_route_mass": round(pass_support, 6),
            "own_finish_route_mass": round(own_support, 6),
            "ally_attack_sequences": [
                {"attacks": route, "support": round(mass, 6)}
                for route, mass in ally_sequences.most_common(4)
            ],
            "receive_routes": [
                {"receive": receive[1], "attack": attack[2],
                 "unanswered_mass": round(own_clear[receive, attack], 6),
                 "covered_mass": round(own_covered[receive, attack], 6),
                 "direct_loss_mass": round(own_direct_loss[receive, attack], 6)}
                for receive, attack, _pair in own_routes
            ],
        }
