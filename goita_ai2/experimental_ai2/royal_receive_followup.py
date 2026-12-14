"""Compare spending the last royal with defensible hand-offs after a royal receive."""

from __future__ import annotations

import copy
import math
from collections import Counter

from goita_ai2.current_ai.endgame import ForcedWinStatus


class RoyalReceiveFollowupMixin:
    ROYAL_FOLLOWUP_SAMPLES = 80
    ROYAL_FOLLOWUP_MIN_EFFECTIVE_SAMPLES = 12
    ROYAL_FOLLOWUP_STRONG_FINISH_MASS = 0.50
    ROYAL_FOLLOWUP_MIN_PURPOSE_MASS = 0.45

    def _royal_receive_followup_context(self, state, player, actions, tracker):
        if (self.final_shi_risk or state.phase != "attack" or state.current_attack is not None
                or tracker.get("my_last_receive_piece") not in ("8", "9")):
            return None
        hand = state.hands[player]
        royals = [piece for piece in hand if piece in ("8", "9")]
        if len(hand) < 5 or len(royals) != 1:
            return None
        royal_action = ("attack", None, royals[0])
        if royal_action not in actions or len(actions) < 2:
            return None

        next_enemy = state.next_player(player)
        other_enemy = self._ally_of(next_enemy)
        # This review addresses the enemy's approach to reach. Existing rules
        # handle an enemy who can already go out by receiving.
        if len(state.hands[next_enemy]) != 4 or len(state.hands[other_enemy]) <= 2:
            return None
        history = self._neural_public_history_by_state_id.get(id(state), ())
        source = next(
            (move["player"] for move in reversed(history)
             if move["action"][0] in ("attack", "attack_after_block")),
            None,
        )
        if source is None or self._same_team(player, source):
            return None
        return royal_action, next_enemy, self._ally_of(player), other_enemy

    def _royal_followup_route_support(self, hand, worlds, enemies):
        # A continuation must work with one fixed set of attacks. Choosing a
        # different order based on each unseen hand would overstate the support.
        sequences = self._unanswered_attack_sequences(hand, True, False)
        routes = {frozenset(sequence) for sequence in sequences}
        supported = dict.fromkeys(routes, 0.0)
        pieces = set(hand)
        for world in worlds:
            clear = {piece for piece in pieces if not any(
                self._forced_win_receive_options(world.state.hands[enemy], piece)
                for enemy in enemies
            )}
            for route in routes:
                if route.issubset(clear):
                    supported[route] += world.probability
        return max(supported.values(), default=0.0)

    def _compare_royal_receive_followups(self, state, player, actions, tracker, context):
        royal, enemy, ally, other_enemy = context
        samples = self._timed_search_generate_sample_states(
            state, player, tracker, self.ROYAL_FOLLOWUP_SAMPLES,
        )
        try:
            _, worlds = self._information_set_search_worlds(state, player, tracker, samples)
        except (TypeError, ValueError):
            return None
        squared_mass = math.fsum(world.probability ** 2 for world in worlds)
        if not 0 < squared_mass <= 1 / self.ROYAL_FOLLOWUP_MIN_EFFECTIVE_SAMPLES:
            return None
        hand = state.hands[player]
        after_royal = self._hand_after_attack_action(hand, royal)
        route_mass = self._royal_followup_route_support(after_royal, worlds, (enemy, other_enemy))
        if route_mass >= self.ROYAL_FOLLOWUP_STRONG_FINISH_MASS:
            return None

        ordinary = {tuple(row["action"]): row["score"] for row in self.last_attack_candidate_scores}
        counts = Counter(hand)
        rows = []
        for action in actions:
            kind, _, piece = action
            if kind != "attack" or piece in ("8", "9"):
                continue
            remaining = self._hand_after_attack_action(hand, action)
            exhaust = handoff = 0.0
            for world in worlds:
                enemy_hand = world.state.hands[enemy]
                if not self._forced_win_receive_options(enemy_hand, piece):
                    if self._forced_win_receive_options(world.state.hands[ally], piece):
                        handoff += world.probability
                elif piece == "1" and enemy_hand.count("1") == 1 and all(
                    self._forced_win_receive_options(remaining, returned)
                    for returned in set(enemy_hand) - {"1"}
                ):
                    exhaust += world.probability
            unsupported_signal = (
                piece in ("2", "3", "4", "5")
                and not tracker.get("my_attack_history") and counts[piece] == 1
                and piece not in tracker.get("ally_past_attacks", ())
                and len(state.hands[ally]) != 2
            )
            rows.append({
                "action": action,
                "enemy_last_shi_cover_mass": round(exhaust, 6),
                "ally_receive_opportunity_mass": round(handoff, 6),
                "unsupported_pair_signal": unsupported_signal,
            })
        eligible = [row for row in rows if not row["unsupported_pair_signal"]
                    and row["enemy_last_shi_cover_mass"] + row["ally_receive_opportunity_mass"]
                    >= self.ROYAL_FOLLOWUP_MIN_PURPOSE_MASS]
        if not eligible:
            return None
        selected = max(eligible, key=lambda row: (
            row["enemy_last_shi_cover_mass"] + row["ally_receive_opportunity_mass"],
            ordinary.get(row["action"], -math.inf),
        ))
        selected_action = selected["action"]
        spend_enemy_shi = selected["enemy_last_shi_cover_mass"] >= selected["ally_receive_opportunity_mass"]
        return selected_action, {
            "previous_action": list(royal),
            "selected_action": list(selected_action),
            "next_enemy": enemy,
            "ally": ally,
            "purpose": "spend_enemy_shi" if spend_enemy_shi else "deliver_to_ally",
            "royal_unanswered_finish_mass": round(route_mass, 6),
            "samples": len(worlds),
            "effective_samples": round(1 / squared_mass, 2),
            "candidates": rows,
        }

    def _select_rule_based_action(self, state, player, actions):
        self.last_royal_receive_followup = None
        tracker = self._track.get(id(state), {})
        context = self._royal_receive_followup_context(state, player, actions, tracker)
        before = copy.deepcopy(tracker) if context is not None else None
        chosen = super()._select_rule_based_action(state, player, actions)
        if (context is None or chosen != context[0] or self.last_decision_reason != "score_fallback"
                or self._rule_search_authority(self.last_decision_reason, self.last_score_fallback_detail)
                != "ordinary"):
            return chosen
        if self._forced_win_result_after_attack_action(state, player, chosen).status == ForcedWinStatus.PROVEN:
            return chosen
        comparison = self._compare_royal_receive_followups(state, player, actions, before, context)
        if comparison is None:
            return chosen

        selected, analysis = comparison
        self._track[id(state)] = before
        self._commit_timed_search_action(state, player, selected)
        self._invalidate_branched_attack_plan(state, "royal_receive_followup")
        purpose = analysis["purpose"]
        self._set_attack_intent_plan(
            state, player, kind=purpose, attack_piece=selected[2], source="royal_receive_followup",
            target_team="enemy" if purpose == "spend_enemy_shi" else "ally",
            success_condition={"receive_piece": [selected[2]]},
        )
        self.last_royal_receive_followup = analysis
        self._set_decision_reason("attack_intent")
        self._set_score_fallback_detail("attack_royal_receive_keep_cover")
        return selected

    def _finalize_attack_candidate_snapshot(self, actions, chosen):
        super()._finalize_attack_candidate_snapshot(actions, chosen)
        analysis = getattr(self, "last_royal_receive_followup", None)
        if (self.last_score_fallback_detail == "attack_royal_receive_keep_cover"
                and analysis is not None and tuple(analysis["selected_action"]) == chosen):
            self.last_attack_candidate_snapshot["royal_receive_followup"] = analysis
