"""Preserve receivers when the remaining attack plan can spare a piece."""
from __future__ import annotations

import copy
from collections import Counter

from goita_ai2.constants import POINTS
from goita_ai2.current_ai.branched_attack_plan import PublicPlanEventKind


class PlannedBlockReserveMixin:
    PLANNED_BLOCK_RESERVE_ENABLED = True
    REACH_BLOCK_MAX_IMMEDIATE_RECEIVE_RISK = 0.20

    def _reach_avoidance_conditional_tsume_action(
        self, state, player, actions, *, has_non_king_attack_option,
    ):
        baseline = super()._reach_avoidance_conditional_tsume_action(
            state, player, actions, has_non_king_attack_option=has_non_king_attack_option,
        )
        if baseline is None:
            return None
        original, receive_risk, risk_gap = baseline
        attack = original[2]
        same_attack = [
            action for action in actions
            if action[0] == "attack_after_block" and action[2] == attack
        ]
        if len(same_attack) < 2:
            return baseline
        tracker = self._track[id(state)]
        pool = self._public_unknown_piece_pool(state, player, tracker)
        if pool is None:
            return baseline

        receivers = self._forced_win_external_receivers(pool, attack)
        possible_replies = [
            piece for piece, count in pool.items()
            if count > 0 and any(piece != receiver or count > 1 for receiver in receivers)
        ]
        candidates = {}
        for action in same_attack:
            remaining = self._remaining_hand_after_attack_action(state, player, action[1], attack)
            if remaining is None or len(remaining) != 2:
                continue
            return_points = {}
            for reply in possible_replies:
                for receive in self._forced_win_receive_options(tuple(remaining), reply):
                    finish = remaining[1] if receive == remaining[0] else remaining[0]
                    return_points[reply] = max(return_points.get(reply, 0), POINTS[finish])
            candidates[action] = {
                "remaining": remaining,
                "lap_points": self._pair_finish_score(remaining),
                "return_points": return_points,
            }

        reference = candidates[original]
        eligible = []
        for action, candidate in candidates.items():
            gain = candidate["lap_points"] - reference["lap_points"]
            loss = max(
                (points - candidate["return_points"].get(reply, 0)
                 for reply, points in reference["return_points"].items()),
                default=0,
            )
            loss = max(0, loss)
            candidate["largest_return_loss"] = loss
            # These are conditional scores, not an expected-score calculation.
            # Risk mode can trade a reply for a comparable lap gain only after
            # the immediate opponent's chance of receiving is already low.
            trade_allowed = (
                self.final_shi_risk
                and receive_risk <= self.REACH_BLOCK_MAX_IMMEDIATE_RECEIVE_RISK
                and gain >= loss
            )
            if gain >= 0 and (loss == 0 or trade_allowed):
                eligible.append(action)

        selected = max(eligible, key=lambda action: (
            candidates[action]["lap_points"],
            -candidates[action]["largest_return_loss"],
            sum(candidates[action]["return_points"].values()),
            action == original,
        ))
        self.last_reach_block_comparison = {
            "style": "risk" if self.final_shi_risk else "safe",
            "immediate_receive_risk": receive_risk,
            "selected_action": selected,
            "candidates": [dict(action=action, **candidate) for action, candidate in candidates.items()],
        }
        return selected, receive_risk, risk_gap

    def _later_block_review_position(self, state, player, tracker):
        return (
            self.PLANNED_BLOCK_RESERVE_ENABLED
            and not self.final_shi_risk
            and state.phase == "attack" and state.turn == player
            and state.attacker == player and state.current_attack is not None
            and len(state.hands[player]) in (4, 6)
            and max(int(tracker.get("my_attack_count", 0)),
                    len(tracker.get("my_attack_history", ()))) >= 1
        )

    @staticmethod
    def _reserved_attack_strength(counts, pool, piece):
        # A publicly exhausted matching piece gives the stronger attack.
        # A repeat with one matching piece outside can still exhaust it.
        if piece not in ("2", "3", "4", "5", "6", "7") or not counts[piece]:
            return 0
        if pool[piece] == 0:
            return 2
        return int(pool[piece] == 1 and counts[piece] >= 2)

    def _later_block_receive_preference(self, state, player, original, actions, tracker):
        kind, original_block, attack = original
        if kind != "attack_after_block":
            return None
        pool = self._public_unknown_piece_pool(state, player, tracker)
        if pool is None:
            return None
        hand = state.hands[player]
        counts = Counter(hand)
        original_remaining = self._branched_remove_action(hand, original)
        original_width = self._branched_receive_width(original_remaining)
        # With six cards we still need one setup attack after this one.
        # With four cards the only following attack is the finish.
        needs_next_attack = len(hand) == 6

        def next_attacks(remaining):
            cards = Counter(remaining)
            return {
                piece: self._reserved_attack_strength(cards, pool, piece)
                for piece in sorted(cards)
            }

        original_strength = max(next_attacks(original_remaining).values(), default=0)
        if needs_next_attack:
            if not original_strength:
                return None
        elif not self._reserved_attack_strength(counts, pool, attack):
            return None

        # Preserve the copy signalled to an ally who has yet to respond.
        unconfirmed = self._unconfirmed_first_attack_piece_for_next_action(state, player)
        scores = {tuple(row["action"]): row["score"] for row in self.last_attack_candidate_scores}
        candidates = []
        for action in actions:
            action_kind, block, same_attack = action
            if (action_kind != kind or same_attack != attack or block == original_block
                    or block == unconfirmed or not self._reserved_attack_strength(counts, pool, block)):
                continue
            remaining = self._branched_remove_action(hand, action)
            width = self._branched_receive_width(remaining)
            if width <= original_width:
                continue
            followups = next_attacks(remaining)
            strength = max(followups.values(), default=0)
            if needs_next_attack and strength < original_strength:
                continue
            candidates.append((
                (width, strength, scores.get(action, 0.0), block),
                action,
                [piece for piece, value in followups.items() if value and value == strength],
            ))
        if not candidates:
            return None
        (width, _, _, _), selected, followups = max(candidates, key=lambda row: row[0])
        return {
            "previous_action": original,
            "selected_action": selected,
            "attack_number": max(int(tracker.get("my_attack_count", 0)),
                                 len(tracker.get("my_attack_history", ()))) + 1,
            "required_future_attacks": int(needs_next_attack),
            "strong_followups": followups if needs_next_attack else [],
            "receive_width": int(width),
            "previous_receive_width": int(original_width),
        }

    def _same_order_last_receiver_preference(self, state, player, original, actions, tracker, unconfirmed):
        kind, last_receiver, attack = original
        if kind != "attack_after_block" or last_receiver not in ("1", "2"):
            return None
        hand = state.hands[player]
        original_remaining = self._branched_remove_action(hand, original)
        if original_remaining is None or last_receiver in original_remaining:
            return None

        attack_number = max(int(tracker.get("my_attack_count", 0)),
                            len(tracker.get("my_attack_history", ()))) + 1
        live_tracker = self._track[id(state)]
        fixed_plan = live_tracker.get("special_attack_plan") or {}
        sequence = tuple(fixed_plan.get("sequence", ()))
        history = tuple(tracker.get("my_attack_history", ()))
        uses_fixed_plan = (not fixed_plan.get("cancelled")
                           and sequence[:attack_number] == (*history, attack))
        blocks = fixed_plan.get("block_sequence") or ()
        if uses_fixed_plan and any(blocks[attack_number - 1:]):
            # An explicit requirement on a remaining block is part of the plan.
            return None

        followup = None
        if len(original_remaining) == 4:
            active = self._active_branched_attack_plan(state)
            if active is not None and active.current_node.action == original:
                lap = next((branch for branch in active.current_node.branches
                            if branch.condition.kind == PublicPlanEventKind.LAP_COMPLETED), None)
                if lap is not None:
                    next_action = active.plan.node(lap.target_node_id).action
                    if next_action is not None:
                        followup = next_action[2]
            if followup is None and uses_fixed_plan and len(sequence) > attack_number:
                followup = sequence[attack_number]
            if followup is None or followup not in original_remaining:
                return None

        original_width = self._branched_receive_width(original_remaining)

        def finish_ceiling(remaining):
            available = list(remaining)
            if followup is not None:
                available.remove(followup)
            return self._best_pair_finish_score_from_hand(available)

        original_ceiling = finish_ceiling(original_remaining)
        scores = {tuple(row["action"]): row["score"] for row in self.last_attack_candidate_scores}
        candidates = []
        for action in actions:
            action_kind, block, same_attack = action
            if (action_kind != kind or same_attack != attack
                    or block not in ("3", "4", "5", "6", "7") or block == unconfirmed):
                continue
            remaining = self._branched_remove_action(hand, action)
            if remaining is None or (followup is not None and followup not in remaining):
                continue
            # Coverage only grows if the folded piece can still be received,
            # either with another copy or with a royal that stays in hand.
            width = self._branched_receive_width(remaining)
            ceiling = finish_ceiling(remaining)
            if width > original_width and ceiling >= original_ceiling:
                candidates.append((width, ceiling, scores.get(action, 0.0), action))
        if not candidates:
            return None
        width, _, _, selected = max(candidates)
        return {
            "previous_action": original,
            "selected_action": selected,
            "attack_number": attack_number,
            "preserved_receiver": last_receiver,
            "planned_followup": followup,
            "receive_width": int(width),
            "previous_receive_width": int(original_width),
        }

    def _exact_forced_win_plans(self, state, player, actions, *, has_non_king_attack_option):
        plans = super()._exact_forced_win_plans(
            state, player, actions, has_non_king_attack_option=has_non_king_attack_option,
        )
        tracker = self._track.get(id(state), {})
        if len(plans) < 2 or not self._later_block_review_position(state, player, tracker):
            return plans
        best, score = max(plans, key=lambda item: self._forced_win_plan_preference_key(*item))
        # Change the block of the best exact line only on an exact tie in
        # the win-score comparison. Keep the proof for the selected line.
        best_key = self._forced_win_plan_preference_key(best, score)[:-1]
        tied = {plan.action: plan for plan, value in plans
                if plan.action[2] == best.action[2]
                and self._forced_win_plan_preference_key(plan, value)[:-1] == best_key}
        review = self._later_block_receive_preference(state, player, best.action, tied, tracker)
        if review is None:
            return plans
        replacement = tied[review["selected_action"]]
        self.last_later_block_receive_preference = dict(review, guaranteed_score=best.minimum_score)
        return [(replacement, score), *(row for row in plans if row[0] != replacement)]

    def _unconfirmed_first_attack_piece_for_next_action(self, state, player=None):
        piece = super()._unconfirmed_first_attack_piece_for_next_action(state, player)
        tracker = self._track.get(id(state), {})
        owner = player or self.me
        if (self.PLANNED_BLOCK_RESERVE_ENABLED and piece in ("2", "3", "4", "5", "6", "7")
                and tracker.get("unknown_piece_pool", {}).get(piece) == 0
                and state.hands.get(owner, ()).count(piece) >= 3):
            # Folding and attacking with one copy each still leaves the third
            # attack available. The single-copy support guard remains intact.
            return None
        return piece

    def _planned_block_dominates(self, state, player, better, original, attack_number):
        kind, block, attack = better.action
        if (not self.PLANNED_BLOCK_RESERVE_ENABLED or kind != "attack_after_block"
                or attack not in ("2", "3", "4", "5", "6", "7") or block != attack
                or original.action[0] != kind or original.action[2] != attack
                or original.action[1] == attack):
            return False
        tracker = self._track.get(id(state), {})
        # Physical public accounting, not an inference maximum: no outside
        # normal copy can be returned for us to receive. Royals can still stop
        # the attack, equally for both candidates.
        if tracker.get("unknown_piece_pool", {}).get(attack) != 0:
            return False
        required_attacks = min(max(0, self.BRANCHED_ATTACK_MAX_ATTACKS - attack_number),
                               (len(better.remaining_hand) + 1) // 2)
        return (better.remaining_hand.count(attack) >= required_attacks
                and better.finish_score >= original.finish_score
                and self._branched_receive_width(better.remaining_hand)
                > self._branched_receive_width(original.remaining_hand))

    def _branched_continuation_candidates(self, state, player, hand, *, previous_attack,
                                         attack_number, requires_block, preferred_attack=None,
                                         future_preferred_attacks=(), permanently_protected_pieces=(),
                                         limit=None):
        tracker = self._track.get(id(state), {})
        has_surplus_candidate = any(
            hand.count(piece) >= 2 and tracker.get("unknown_piece_pool", {}).get(piece) == 0
            for piece in ("2", "3", "4", "5", "6", "7"))
        if not self.PLANNED_BLOCK_RESERVE_ENABLED or not requires_block or not has_surplus_candidate:
            return super()._branched_continuation_candidates(
                state, player, hand, previous_attack=previous_attack, attack_number=attack_number,
                requires_block=requires_block, preferred_attack=preferred_attack,
                future_preferred_attacks=future_preferred_attacks,
                permanently_protected_pieces=permanently_protected_pieces, limit=limit)
        # Review before the beam of one discards a useful block alternative.
        # The parent still enforces legal consumption and reserved future cards.
        candidates = super()._branched_continuation_candidates(
            state, player, hand, previous_attack=previous_attack, attack_number=attack_number,
            requires_block=True, preferred_attack=preferred_attack,
            future_preferred_attacks=future_preferred_attacks,
            permanently_protected_pieces=permanently_protected_pieces,
            limit=max(1, len(set(hand)) ** 2))
        ordered = []
        visited = set()
        by_action = {candidate.action: candidate for candidate in candidates}
        for candidate in candidates:
            # Only the same-attack/same-block alternative can dominate. Index it
            # once instead of comparing every pair of candidates at every node.
            attack = candidate.action[2]
            alternative = by_action.get(("attack_after_block", attack, attack))
            if (alternative is not None and alternative.action not in visited
                    and self._planned_block_dominates(state, player, alternative, candidate, attack_number)):
                ordered.append(alternative)
                visited.add(alternative.action)
            if candidate.action not in visited:
                ordered.append(candidate)
                visited.add(candidate.action)
        beam = self.BRANCHED_ATTACK_CONTINUATION_BEAM if limit is None else limit
        return tuple(ordered[:max(0, int(beam))])

    def _live_planned_block_review(self, state, player, action):
        if (not self.PLANNED_BLOCK_RESERVE_ENABLED or action[0] != "attack_after_block"
                or action[2] not in ("2", "3", "4", "5", "6", "7")):
            return None
        tracker = self._track.get(id(state), {})
        if tracker.get("unknown_piece_pool", {}).get(action[2]) != 0:
            return None
        if self._unconfirmed_first_attack_piece_for_next_action(state, player) == action[2]:
            return None
        attack_number = max(int(tracker.get("my_attack_count", 0)),
                            len(tracker.get("my_attack_history", ()))) + 1
        # The same bounded list is used to create future nodes and to check a
        # live/cached node. No opposing actual hand is consulted.
        candidates = self._branched_continuation_candidates(
            state, player, state.hands[player], previous_attack=tracker.get("my_last_attack"),
            attack_number=attack_number, requires_block=True, preferred_attack=action[2],
            limit=max(1, len(set(state.hands[player])) ** 2))
        chosen = next((item for item in candidates if item.action == action), None)
        if chosen is None:
            return None
        if action[1] == action[2]:
            better = chosen
            originals = [item for item in candidates if self._planned_block_dominates(
                state, player, better, item, attack_number)]
            if not originals:
                return None
            original = max(originals, key=lambda item: item.projected_score)
        else:
            original = chosen
            better = next((item for item in candidates if self._planned_block_dominates(
                state, player, item, original, attack_number)), None)
            if better is None:
                return None
        return {"source": "own_hand_public_pool_and_projected_lap",
                "selected_action": better.action, "previous_action": original.action,
                "attack_number": attack_number,
                "required_future_attacks": min(max(0, self.BRANCHED_ATTACK_MAX_ATTACKS - attack_number),
                                                (len(better.remaining_hand) + 1) // 2),
                "remaining_attack_copies": better.remaining_hand.count(action[2]),
                "remaining_hand": list(better.remaining_hand),
                "receive_width": self._branched_receive_width(better.remaining_hand),
                "previous_receive_width": self._branched_receive_width(original.remaining_hand),
                "projected_finish_score": better.finish_score,
                "previous_projected_finish_score": original.finish_score,
                "continuation_assumption": "attacks_return_after_a_full_lap", "proven": False}

    def _branched_planned_action(self, state, player, actions):
        action = super()._branched_planned_action(state, player, actions)
        active = self._active_branched_attack_plan(state)
        if action is None or (active is not None and active.plan.evaluation.guaranteed_win):
            return action
        review = self._live_planned_block_review(state, player, action)
        if review is not None and tuple(review["selected_action"]) != action:
            # Never execute a different block with an unchanged old plan graph:
            # its following nodes reserve a different set of cards.
            self._invalidate_branched_attack_plan(state, "planned_block_loses_receive_width")
            return None
        return action

    def _production_branched_attack_action(self, state, player, actions):
        choice = super()._production_branched_attack_action(state, player, actions)
        if choice is None or choice.active.plan.evaluation.guaranteed_win:
            return choice
        review = self._live_planned_block_review(state, player, choice.action)
        if review is not None and tuple(review["selected_action"]) != choice.action:
            self._invalidate_branched_attack_plan(state, "planned_root_block_loses_receive_width")
            return None
        return choice

    def _classify_score_fallback(self, state, player, action, *, has_non_king_attack_option):
        detail = super()._classify_score_fallback(
            state, player, action, has_non_king_attack_option=has_non_king_attack_option)
        review = self._live_planned_block_review(state, player, action)
        if review is not None and tuple(review["selected_action"]) == action:
            self.last_planned_block_reserve = review
            return (f"plan_block_surplus_{action[2]}_reserve_{review['remaining_attack_copies']}"
                    f"_needed_{review['required_future_attacks']}_width_{int(review['receive_width'])}")
        return detail

    def _select_rule_based_action(self, state, player, actions):
        self.last_planned_block_reserve = None
        self.last_later_block_receive_preference = None
        self.last_reach_block_comparison = None
        tracker = self._track.get(id(state), {})
        before = copy.deepcopy(tracker) if self._later_block_review_position(state, player, tracker) else None
        unconfirmed = (
            self._unconfirmed_first_attack_piece_for_next_action(state, player)
            if before is not None else None
        )
        chosen = super()._select_rule_based_action(state, player, actions)
        review = self.last_planned_block_reserve
        if (review is not None and tuple(review["selected_action"]) == chosen
                and self.last_decision_reason in ("score_fallback", "branched_plan")):
            self._set_score_fallback_detail(
                f"plan_block_surplus_{chosen[2]}_reserve_{review['remaining_attack_copies']}"
                f"_needed_{review['required_future_attacks']}_width_{int(review['receive_width'])}")
            if not self.final_shi_risk:
                self._set_decision_reason("attack_intent")
        if before is None or self.last_decision_reason not in ("score_fallback", "branched_plan"):
            return chosen
        active = self._active_branched_attack_plan(state)
        if (active is not None and active.plan.evaluation.guaranteed_win
                or self._rule_search_authority(self.last_decision_reason, self.last_score_fallback_detail)
                == "proven"):
            return chosen
        preference = self._same_order_last_receiver_preference(
            state, player, chosen, actions, before, unconfirmed)
        if preference is None:
            preference = self._later_block_receive_preference(state, player, chosen, actions, before)
        if (preference is not None
                and self._guaranteed_finish_score_after_attack_action(state, player, chosen) is None):
            # The old graph reserves the old block and cannot be continued
            # with a different hand. Replan on the next public action.
            self._track[id(state)] = before
            self._invalidate_branched_attack_plan(state, "later_block_receive_preference")
            chosen = preference["selected_action"]
            self._commit_neural_tiebreak_action(state, player, chosen)
            self.last_later_block_receive_preference = preference
            self._set_decision_reason("attack_intent")
            self._set_score_fallback_detail(
                "attack_same_order_keep_last_receiver" if "preserved_receiver" in preference
                else "attack_later_block_receive_preference")
        return chosen

    def _finalize_attack_candidate_snapshot(self, actions, chosen):
        super()._finalize_attack_candidate_snapshot(actions, chosen)
        comparison = getattr(self, "last_reach_block_comparison", None)
        if comparison is not None and comparison["selected_action"] == chosen:
            self.last_attack_candidate_snapshot["reach_block_comparison"] = comparison
        review = getattr(self, "last_planned_block_reserve", None)
        if (self.last_score_fallback_detail.startswith("plan_block_surplus_")
                and review is not None and tuple(review["selected_action"]) == chosen):
            self.last_attack_candidate_snapshot["planned_block_reserve"] = dict(review)
        preference = getattr(self, "last_later_block_receive_preference", None)
        if (preference is not None and preference["selected_action"] == chosen
                and (self.last_score_fallback_detail in ("attack_later_block_receive_preference",
                                                        "attack_same_order_keep_last_receiver")
                     or self.last_decision_reason == "tsume" and "guaranteed_score" in preference)):
            self.last_attack_candidate_snapshot["later_block_receive_preference"] = preference
