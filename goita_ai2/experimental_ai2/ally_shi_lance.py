"""Compare pass and two complete replies to an ally's shi with a three-lance hand."""

from __future__ import annotations

import copy
import math
import time
from collections import Counter

from goita_ai2.constants import PIECE_TOTALS, POINTS


PASS = ("pass", None, None)
RECEIVE_SHI = ("receive", "1", None)
ATTACK_SHI = ("attack", None, "1")
ATTACK_LANCE = ("attack", None, "2")
ROUTES = ((PASS,), (RECEIVE_SHI, ATTACK_SHI), (RECEIVE_SHI, ATTACK_LANCE))
DETAIL = "ally_shi_lance_route"
FINISH_HANDOFF_DETAIL = "pass_ally_shi_compare_finish_score"


class AllyShiLanceMixin:
    ALLY_SHI_LANCE_SAMPLES = 80
    ALLY_SHI_LANCE_MIN_EFFECTIVE_SAMPLES = 12
    ALLY_SHI_LANCE_MAX_SECONDS = 0.75
    ALLY_SHI_LANCE_HORIZON = 26
    ALLY_SHI_FINISH_SAMPLES = 120
    ALLY_SHI_FINISH_MIN_RETURN_MASS = 0.80

    def _is_ally_shi_finish_position(self, state, player, actions, tracker):
        ally = tracker.get("ally")
        return (not self.final_shi_risk
                and state.phase == "receive" and state.current_attack == "1"
                and ally is not None and state.attacker == ally
                and len(state.hands[ally]) == 2 and len(state.hands[player]) >= 4
                and state.hands[player].count("1") >= 2
                and getattr(self, "_time_search_cancel_event", None) is None
                and PASS in actions and RECEIVE_SHI in actions)

    def _compare_ally_shi_finish(self, state, player, tracker):
        ally = tracker["ally"]
        enemy = state.next_player(player)
        after_return = list(state.hands[player])
        after_return.remove("1")
        after_return.remove("1")
        own_ceiling = self._best_pair_finish_score_from_hand(after_return)
        samples, declined_pieces = self._weighted_hands_after_ready_passes(
            state, player, enemy, tracker, self.ALLY_SHI_FINISH_SAMPLES,
        )
        if not samples:
            return None
        total = math.fsum(weight for _, weight in samples)
        effective = total ** 2 / math.fsum(weight ** 2 for _, weight in samples)
        if effective < self.ALLY_SHI_LANCE_MIN_EFFECTIVE_SAMPLES:
            return None
        # Both moves give the next opponent the same chance to take shi.
        # If that seat passes, the original attacker can finish immediately.
        scores = [(weight, self._best_pair_finish_score_from_hand(world.hands[ally]))
                  for world, weight in samples if "1" not in world.hands[enemy]]
        if not scores:
            return None
        return_weight = math.fsum(weight for weight, _ in scores)
        return_mass = return_weight / total
        ally_min = min(score for _, score in scores)
        ally_mean = math.fsum(weight * score for weight, score in scores) / return_weight
        return {
            "ally": ally, "intervening_enemy": enemy, "samples": len(samples),
            "effective_samples": round(effective, 2), "return_mass": round(return_mass, 6),
            "declined_pieces": declined_pieces, "proven": False,
            "ally_sample_min_score": ally_min, "ally_expected_score_on_return": round(ally_mean, 2),
            "own_ceiling_after_shi_return": own_ceiling,
            "applied": return_mass >= self.ALLY_SHI_FINISH_MIN_RETURN_MASS and ally_min >= own_ceiling,
        }

    def _is_ally_shi_lance_position(self, state, player, actions, tracker):
        hand = state.hands[player]
        ally = tracker.get("ally")
        return (
            not self.final_shi_risk
            and state.phase == "receive" and state.attacker is not None
            and state.attacker == ally and state.current_attack == "1"
            and PASS in actions and RECEIVE_SHI in actions
            and hand.count("1") == 3 and hand.count("2") == 3
            and tracker.get("my_init_count", {}).get("1") == 3
            and not tracker.get("my_attack_history")
            and any(len(hand) == 2 for seat, hand in state.hands.items()
                    if seat not in (player, ally))
        )

    def _lance_lap_action(self, state, player, actions, seen):
        hand = state.hands[player]
        # Reserve a lance for each remaining setup attack. A final attack can
        # use any piece. Keep more ways to receive a counter after each lap.
        reserve = max(0, len(hand) // 2 - 2)
        candidates = []
        for action in actions:
            if action[0] != "attack_after_block" or action[2] != "2":
                continue
            remaining = self._hand_after_attack_action(hand, action)
            if remaining.count("2") < reserve:
                continue
            available = set(remaining)
            finish = max(POINTS[piece] for piece in remaining)
            cover = sum(
                max(0, total - seen.get(piece, 0) - hand.count(piece))
                for piece, total in PIECE_TOTALS.items()
                if self._forced_win_receive_options(remaining, piece)
            )
            candidates.append(((len(available), cover, finish, -POINTS[action[1]]), action))
        return max(candidates, default=(None, None))[1]

    def _shi_lance_model_action(self, state, actor, actions, seen, *, patient):
        """Use the actor's hand and public counts in a bounded continuation."""
        hand = state.hands[actor]
        if state.phase == "receive":
            receives = [action for action in actions if action[0] == "receive"]
            if not receives:
                return PASS
            friendly = self._same_team(actor, state.attacker)
            attacker_ready = len(state.hands[state.attacker]) == 2
            next_actor = state.next_player(actor)
            ready_ahead = not self._same_team(actor, next_actor) and len(state.hands[next_actor]) == 2
            if len(hand) != 2 and (friendly or (patient and not (attacker_ready or ready_ahead))):
                return PASS
            return min(receives, key=lambda action: (action[1] in ("8", "9"), POINTS[action[1]]))

        counts = Counter(hand)
        pool = {piece: max(0, total - seen.get(piece, 0) - counts[piece])
                for piece, total in PIECE_TOTALS.items()}

        def priority(action):
            kind, block, attack = action
            if len(hand) == (2 if kind == "attack_after_block" else 1):
                return (1, self._forced_win_finish_score(block or state.last_block, attack))
            outside = self._forced_win_external_receivers(pool, attack)
            remaining = self._hand_after_attack_action(hand, action)
            value = (POINTS[attack] * 0.35 + 24 * remaining.count(attack)
                     + (75 if not outside else 0) + 3 * len(set(remaining)))
            if attack in ("8", "9"):
                value -= 45
            return (0, value)

        return max(actions, key=priority)

    def _shi_lance_rollout(self, root, player, route, public_seen, *, patient):
        state = self._timed_search_clone_state(root)
        seen = Counter(public_seen)
        lance_continuation = route[-1] == ATTACK_LANCE
        intercept_index = None
        counterattack_covered = False
        direct_loss = False
        laps = 0
        for index in range(self.ALLY_SHI_LANCE_HORIZON):
            if state.finished:
                break
            actor = state.turn
            actions = state.legal_actions(actor)
            if index < len(route):
                action = route[index]
            elif (lance_continuation and actor == player and state.phase == "attack"
                    and state.current_attack == "2" and len(state.hands[player]) > 2):
                action = self._lance_lap_action(state, player, actions, seen)
                if action is not None:
                    laps += 1
                else:
                    action = self._shi_lance_model_action(state, actor, actions, seen, patient=patient)
            else:
                action = self._shi_lance_model_action(state, actor, actions, seen, patient=patient)
            kind, block, attack = action
            if kind == "pass":
                state.apply_pass(actor)
            elif kind == "receive":
                if index >= len(route) and lance_continuation:
                    lance_continuation = False
                    if not self._same_team(actor, player):
                        intercept_index = index
                        direct_loss = len(state.hands[actor]) == 2
                state.apply_receive(actor, block)
                seen[block] += 1
            else:
                # When the first enemy to take a lance returns a piece, see
                # which team can receive it first, before a ready enemy wins.
                first_return = intercept_index == index - 1
                if kind == "attack_after_block":
                    state.apply_attack_after_block(actor, block, attack)
                else:
                    state.apply_attack(actor, attack)
                seen[attack] += 1
                if first_return and not state.finished:
                    receiver = state.turn
                    while receiver != actor:
                        if self._forced_win_receive_options(state.hands[receiver], attack):
                            counterattack_covered = self._same_team(receiver, player)
                            break
                        receiver = state.next_player(receiver)
        return state, laps, intercept_index is not None, counterattack_covered, direct_loss

    def _compare_ally_shi_lance_routes(self, state, player, tracker):
        deadline = time.perf_counter() + min(
            self.ALLY_SHI_LANCE_MAX_SECONDS, self.TIME_SEARCH_HARD_MAX_SECONDS,
        )
        cancel = getattr(self, "_time_search_cancel_event", None)
        if cancel is not None and cancel.is_set():
            return None
        samples = self._timed_search_generate_sample_states(
            state, player, tracker, self.ALLY_SHI_LANCE_SAMPLES,
        )
        try:
            _, worlds = self._information_set_search_worlds(state, player, tracker, samples)
        except (TypeError, ValueError):
            return None
        squares = math.fsum(world.probability ** 2 for world in worlds)
        if not 0 < squares <= 1 / self.ALLY_SHI_LANCE_MIN_EFFECTIVE_SAMPLES:
            return None

        summaries = []
        for route in ROUTES:
            policy_values = []
            masses = Counter()
            for patient in (False, True):
                values = {}
                for world in worlds:
                    if time.perf_counter() >= deadline or (cancel is not None and cancel.is_set()):
                        return None
                    end, laps, intercepted, covered, direct_loss = self._shi_lance_rollout(
                        world.state, player, route, tracker["public_seen_counts"], patient=patient,
                    )
                    values[world.index] = self._timed_search_static_value(end, player, state.team_score)
                    mass = world.probability / 2
                    if laps > 0:
                        masses["continued_after_lap"] += mass
                    if intercepted:
                        masses["enemy_interception"] += mass
                    if covered:
                        masses["counterattack_covered"] += mass
                    if direct_loss:
                        masses["direct_loss"] += mass
                policy_values.append(self._information_set_weighted_value(worlds, values))
            # Safety: compare each line in both a prompt and a delayed
            # interception, and retain the less favourable outcome.
            summaries.append({
                "route": route,
                "value": round(min(policy_values), 2),
                **{key: round(masses[key], 6) for key in (
                    "continued_after_lap", "enemy_interception", "counterattack_covered", "direct_loss",
                )},
            })
        selected = max(summaries, key=lambda row: row["value"])
        return {
            "chosen": selected["route"],
            "routes": summaries,
            "samples": len(worlds),
            "effective_samples": round(1 / squares, 2),
        }

    def _select_rule_based_action(self, state, player, actions):
        self.last_ally_shi_lance_choice = None
        self.last_ally_shi_finish_choice = None
        tracker = self._track.get(id(state), {})
        pending = tracker.get("ally_shi_lance_plan")
        compare_finish = self._is_ally_shi_finish_position(state, player, actions, tracker)
        before = copy.deepcopy(tracker) if compare_finish or (pending and state.phase == "attack") else None
        chosen = super()._select_rule_based_action(state, player, actions)
        if (self._rule_search_authority(self.last_decision_reason, self.last_score_fallback_detail) == "proven"
                or self.last_decision_reason in ("tsume", "conditional_tsume", "inferred_endgame", "upside_finish")):
            return chosen

        if compare_finish and chosen == RECEIVE_SHI and self.last_decision_reason == "shi_signal":
            review = self._compare_ally_shi_finish(state, player, before)
            self.last_ally_shi_finish_choice = review
            if review and review["applied"]:
                tracker.clear()
                tracker.update(before)
                self.last_attack_candidate_scores = []
                self._set_decision_reason("attack_intent")
                self._set_score_fallback_detail(FINISH_HANDOFF_DETAIL)
                return PASS

        if pending and state.phase == "attack" and not self.final_shi_risk:
            followup = None
            if pending["stage"] == "first_attack" and pending["attack"] in actions:
                followup = pending["attack"]
            elif (pending["stage"] == "lance_lap" and state.current_attack == "2"
                  and state.attacker == player and len(state.hands[player]) > 2):
                followup = self._lance_lap_action(state, player, actions, tracker["public_seen_counts"])
            if followup is not None:
                if followup != chosen:
                    self._track[id(state)] = before
                    self._commit_neural_tiebreak_action(state, player, followup)
                self._invalidate_branched_attack_plan(state, "ally_shi_lance_plan")
                self.last_attack_candidate_scores = []
                self._set_decision_reason("attack_intent")
                self._set_score_fallback_detail(DETAIL + ("_lap" if pending["stage"] == "lance_lap" else "_first"))
                return followup

        if (chosen != PASS or self.last_decision_reason != "shi_signal"
                or not self._is_ally_shi_lance_position(state, player, actions, tracker)):
            return chosen
        comparison = self._compare_ally_shi_lance_routes(state, player, tracker)
        if comparison is None:
            return chosen
        route = comparison["chosen"]
        if len(route) == 2:
            tracker["ally_shi_lance_plan"] = {"stage": "receive", "attack": route[1]}
        self.last_ally_shi_lance_choice = comparison
        self._set_decision_reason("attack_intent")
        self._set_score_fallback_detail(DETAIL)
        return route[0]

    def _lookup_conditional_response_plan(self, state, player, actions, baseline_action):
        tracker = self._track.get(id(state), {})
        if (self._is_ally_shi_lance_position(state, player, actions, tracker)
                or (baseline_action == PASS and self._is_ally_shi_finish_position(state, player, actions, tracker))):
            return None
        return super()._lookup_conditional_response_plan(state, player, actions, baseline_action)

    def on_public_action(self, state, player, action):
        super().on_public_action(state, player, action)
        tracker = self._track.get(id(state), {})
        plan = tracker.get("ally_shi_lance_plan")
        if not plan:
            return
        if player == self.me and plan["stage"] == "receive" and action == RECEIVE_SHI:
            plan["stage"] = "first_attack"
        elif (player == self.me and not state.finished and action[2] == "2"
              and plan["stage"] in ("first_attack", "lance_lap") and plan["attack"] == ATTACK_LANCE):
            plan["stage"] = "lance_lap"
        elif not (plan["stage"] == "lance_lap" and action == PASS):
            tracker.pop("ally_shi_lance_plan", None)

    def _finalize_attack_candidate_snapshot(self, actions, chosen):
        super()._finalize_attack_candidate_snapshot(actions, chosen)
        finish = getattr(self, "last_ally_shi_finish_choice", None)
        if finish and chosen == PASS and self.last_score_fallback_detail == FINISH_HANDOFF_DETAIL:
            self.last_attack_candidate_snapshot["ally_shi_finish_comparison"] = finish
        comparison = getattr(self, "last_ally_shi_lance_choice", None)
        if (comparison and self.last_score_fallback_detail == DETAIL
                and comparison["chosen"][0] == chosen):
            self.last_attack_candidate_snapshot["ally_shi_lance_routes"] = comparison
