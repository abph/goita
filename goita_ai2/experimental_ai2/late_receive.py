"""Compare late receipts with their continuations, rather than a fixed pass tax.

Only AI2 uses this mixin. Hypothetical deals are weighted public-information
worlds, never the actual opposing hands. A sampled route is not a win proof.
"""
from __future__ import annotations

import copy
import math
import time
from collections import Counter

from goita_ai2.constants import POINTS
from goita_ai2.current_ai.information_set_policy import InformationSetPolicy
from goita_ai2.current_ai.information_set_search import (
    InformationSetSearchCancelled, InformationSetSearchDeadline,
    InformationSetSearchOutcome, InformationSetSearchWorld,
)


class LateReceiveMixin:
    LATE_RECEIVE_ROUTE_SAMPLES = 48
    LATE_RECEIVE_ROUTE_DEPTH = 10
    LATE_RECEIVE_ROUTE_FIRST_DEPTH = 6
    ALLY_RESCUE_FIRST_DEPTH = 8
    LATE_RECEIVE_ROUTE_SECONDS = 2.0
    LATE_RECEIVE_ROUTE_MARGIN = 200.0
    ENEMY_REACH_PASS_RISK_MIN = 0.60
    ENEMY_REACH_COUNTERATTACK_MAX_DIRECT_LOSS_MASS = 0.25
    ENEMY_REACH_COUNTERATTACK_MIN_COVERED_MASS = 0.35
    NEXT_ENEMY_FINISH_SAMPLE_COUNT = 120
    NEXT_ENEMY_FINISH_MIN_RISK_REDUCTION = 0.15
    NEXT_ENEMY_FINISH_CLOSE_RISK = 0.05
    LATE_RECEIVE_ROYAL_RESERVE_PENALTY = 16.0

    def _enemy_reach_pass_risk(self, state, player):
        """Estimate whether the ally can stop the attack if the enemy pair passes it along."""
        tracker = self._track.get(id(state), {})
        attack = state.current_attack
        ally = self._ally_of(player)
        pool = self._public_unknown_piece_pool(state, player, tracker)
        if pool is None:
            return None
        if not self._forced_win_external_receivers(pool, attack):
            return {"source": "public_piece_counts", "attacker": state.attacker,
                    "ally": ally, "no_ally_receive_mass": 1.0, "samples": 0}

        samples = self._timed_search_generate_sample_states(state, player, tracker, 80)
        try:
            _, worlds = self._information_set_search_worlds(state, player, tracker, samples)
        except ValueError:
            return None
        squared_mass = math.fsum(world.probability ** 2 for world in worlds)
        if not 0 < squared_mass <= 1 / 16:
            return None
        # Treat every legal receive by the ally as cover. The other opponent
        # can let their partner finish, so their ability to receive is no cover.
        no_cover = math.fsum(world.probability for world in worlds
                            if not self._forced_win_receive_options(world.state.hands[ally], attack))
        return {"source": "weighted_hypothetical_hands", "attacker": state.attacker,
                "ally": ally, "no_ally_receive_mass": no_cover, "samples": len(worlds)}

    def _enemy_reach_counterattack(self, state, player, actions):
        """Find a matching receive with a viable finish, using public samples only."""
        attacker = state.attacker
        receive = ("receive", state.current_attack, None)
        if (self.final_shi_risk or state.phase != "receive" or attacker is None
                or self._same_team(attacker, player) or len(state.hands[attacker]) != 2
                or state.next_player(player) == attacker or len(state.hands[player]) != 4
                or state.current_attack in ("8", "9") or receive not in actions
                or ("pass", None, None) not in actions):
            return None

        after = self._timed_search_apply(state, player, receive)
        followups = []
        for attack in after.legal_actions(player):
            pair = self._remaining_hand_after_attack_action(after, player, attack[1], attack[2])
            if pair and any(card in ("8", "9") for card in pair):
                followups.append((attack, tuple(pair)))
        if not followups:
            return None

        tracker = self._track[id(state)]
        samples = self._timed_search_generate_sample_states(state, player, tracker, 80)
        try:
            _, worlds = self._information_set_search_worlds(state, player, tracker, samples)
        except (TypeError, ValueError):
            return None
        squared_mass = math.fsum(world.probability ** 2 for world in worlds)
        if not 0 < squared_mass <= 1 / 12:
            return None

        enemies = (attacker, self._ally_of(attacker))
        ready = {enemy for enemy in enemies if len(state.hands[enemy]) == 2}
        candidates = []
        for attack, pair in followups:
            direct_loss = clear = covered = 0.0
            for world in worlds:
                receivers = {
                    enemy: self._forced_win_receive_options(world.state.hands[enemy], attack[2])
                    for enemy in enemies
                }
                receivers = {enemy: blocks for enemy, blocks in receivers.items() if blocks}
                if ready.intersection(receivers):
                    direct_loss += world.probability
                elif not receivers:
                    clear += world.probability
                elif all(self._enemy_reach_counter_is_covered(world.state, player, enemy, blocks, pair, ready)
                         for enemy, blocks in receivers.items()):
                    covered += world.probability
            if (direct_loss <= self.ENEMY_REACH_COUNTERATTACK_MAX_DIRECT_LOSS_MASS
                    and clear + covered >= self.ENEMY_REACH_COUNTERATTACK_MIN_COVERED_MASS):
                candidates.append((clear + covered, -direct_loss, attack, pair, clear, covered))
        if not candidates:
            return None
        _support, neg_risk, attack, pair, clear, covered = max(candidates)
        return {"source": "weighted_public_hands", "proven": False, "attacker": attacker,
                "receive": receive, "attack": attack, "remaining_pair": pair,
                "ready_enemy_receive_mass": round(-neg_risk, 6),
                "enemy_cannot_receive_mass": round(clear, 6),
                "covered_counterattack_mass": round(covered, 6),
                "samples": len(worlds), "effective_samples": round(1 / squared_mass, 2)}

    def _next_enemy_finish_position(self, state, player, actions):
        enemy = state.next_player(player)
        return (
            not self.final_shi_risk
            and state.phase == "receive"
            and state.attacker is not None
            and self._same_team(enemy, state.attacker)
            and enemy != state.attacker
            and len(state.hands[enemy]) == 2
            and len(state.hands[state.attacker]) > 2
            and ("pass", None, None) in actions
            and any(action[0] == "receive" for action in actions)
            and getattr(self, "_time_search_cancel_event", None) is None
        )

    def _weighted_hands_after_ready_passes(self, state, player, enemy, tracker, count):
        # These passes were made with the same two remaining cards. Treat the
        # declined chance to finish as one piece of evidence, including shi.
        declines = tuple(sorted(
            piece for piece, events in tracker.get("piece_pass_evidence", {}).get(enemy, {}).items()
            if any(event["relation"] == "enemy" and event["hand_slots"] == 2 for event in events)
        ))
        # Draw from the public pool before applying the ready player's pass
        # evidence. General hand estimates can favor holding a piece they just declined.
        sampling_tracker = {**tracker, "estimated_current_hands": {}}
        samples = self._timed_search_generate_sample_states(
            state, player, sampling_tracker, count,
        )
        observed_shi = {
            seat: self._observed_piece_count_for_player(tracker, seat, "1")
            for seat in "ABCD" if seat != player
        }
        weighted = []
        for sample in samples:
            if any(sample.hands[seat].count("1") + sample.face_down_hidden[seat].count("1")
                   + used > 4 for seat, used in observed_shi.items()):
                continue
            declined_finish = any(self._forced_win_receive_options(sample.hands[enemy], piece)
                                  for piece in declines)
            weight = self.DECLINE_OWN_FINISH_PRESENT_LIKELIHOOD if declined_finish else 1.0
            weighted.append((sample, weight))
        return weighted, declines

    def _compare_next_enemy_finish_routes(self, state, player, actions, tracker):
        enemy = state.next_player(player)
        ally = self._ally_of(player)
        weighted, declines = self._weighted_hands_after_ready_passes(
            state, player, enemy, tracker, self.NEXT_ENEMY_FINISH_SAMPLE_COUNT,
        )
        if not weighted:
            return None
        total = math.fsum(weight for _, weight in weighted)
        effective = total ** 2 / math.fsum(weight ** 2 for _, weight in weighted)
        if effective < 16:
            return None

        routes = [(("pass", None, None),)]
        for receive in actions:
            if receive[0] == "receive":
                after = self._timed_search_apply(state, player, receive)
                routes.extend((receive, attack) for attack in after.legal_actions(player))
        enemy_team = self._timed_search_team(enemy)
        initial_score = state.team_score[enemy_team]
        rows = []
        for route in routes:
            immediate_loss = expected_points = ally_receive = 0.0
            for sample, weight in weighted:
                child = sample
                for action in route:
                    child = self._timed_search_apply(child, player, action)
                if child.finished:
                    continue  # Proven finishes are handled before this forecast.
                finish = self._late_immediate_finish(child)
                if finish is not None:
                    immediate_loss += weight
                    expected_points += weight * (finish.team_score[enemy_team] - initial_score)
                elif child.current_attack in child.hands[ally]:
                    ally_receive += weight  # Same-piece handoff after the enemy passes.
            rows.append({"actions": route, "immediate_loss_mass": immediate_loss / total,
                         "immediate_loss_points": expected_points / total,
                         "ally_same_piece_mass": ally_receive / total})
        if len(rows) < 2:
            return None
        pass_risk = rows[0]["immediate_loss_mass"]
        minimum = min(row["immediate_loss_mass"] for row in rows[1:])
        contenders = [row for row in rows[1:]
                      if row["immediate_loss_mass"] <= minimum + self.NEXT_ENEMY_FINISH_CLOSE_RISK
                      and pass_risk - row["immediate_loss_mass"] >= self.NEXT_ENEMY_FINISH_MIN_RISK_REDUCTION]
        best = max(contenders, key=lambda row: (row["ally_same_piece_mass"], -row["immediate_loss_points"],
                                                -row["immediate_loss_mass"]), default=None)
        return {"context": "next_enemy_finish", "source": "public_pool_with_ready_pass_evidence",
                "enemy": enemy, "ally": ally, "declined_pieces": declines, "proven": False,
                "samples": len(weighted), "effective_samples": round(effective, 2),
                "applied": best is not None, "routes": rows,
                "receive": best["actions"][0] if best else None,
                "attack": best["actions"][1] if best else None}

    def _enemy_reach_counter_is_covered(self, state, player, enemy, blocks, pair, ready):
        # If they are immediately before us, we have the first shot at their reply.
        ready_before_us = () if state.next_player(enemy) == player else ready - {enemy}
        for block in blocks:
            hand = list(state.hands[enemy])
            hand.remove(block)
            for reply in set(hand):
                if not self._forced_win_attack_is_legal(
                        tuple(hand), reply, block=None, king_used=bool(state.king_block_used or block in ("8", "9")),
                        had_both_kings=bool(state.had_both_kings.get(enemy))):
                    continue
                if (not self._forced_win_receive_options(pair, reply)
                        or any(self._forced_win_receive_options(state.hands[seat], reply)
                               for seat in ready_before_us)):
                    return False
        return True

    def _is_late_enemy_receive(self, state, player, tracker):
        return bool(
            tracker and state.phase == "receive" and state.attacker is not None
            and state.current_attack not in (None, "1")
            and not self._same_team(state.attacker, player)
            and int(tracker.get("enemy_attack_counts", {}).get(state.attacker, 0)) >= 2
        )

    def _is_ally_reach_rescue_position(self, state, player, tracker):
        """A ready ally's attack can be intercepted before it returns to them."""
        return bool(tracker and state.phase == "receive"
                    and state.attacker == self._ally_of(player)
                    and state.current_attack in ("3", "4", "5", "6", "7")
                    and len(state.hands[state.attacker]) == 2
                    and 2 <= len(state.hands[state.next_player(player)]) <= 4
                    and len(state.hands[player]) in (4, 6, 8))

    @staticmethod
    def _rotate_receive_evidence(value, mapping):
        """Rename seats/teams in public evidence without changing any pieces."""
        if isinstance(value, str):
            return mapping.get(value, value)
        if isinstance(value, dict):
            result = {LateReceiveMixin._rotate_receive_evidence(k, mapping):
                      LateReceiveMixin._rotate_receive_evidence(v, mapping) for k, v in value.items()}
            return Counter(result) if isinstance(value, Counter) else result
        if isinstance(value, (tuple, list, set)):
            return type(value)(LateReceiveMixin._rotate_receive_evidence(v, mapping) for v in value)
        return value

    def _compare_rotated_ally_rescue(self, state, player, actions, budget_seconds):
        """Sample in a player-relative frame so seat labels cannot change draws."""
        started = time.perf_counter()
        offset = (3 - "ABCD".index(player)) % 4
        mapping = {s: "ABCD"[(i + offset) % 4] for i, s in enumerate("ABCD")}
        for team in ("AC", "BD"):
            mapping[team] = "".join(sorted(mapping[s] for s in team))
        inverse = {v: k for k, v in mapping.items()}
        rotate = lambda value: self._rotate_receive_evidence(value, mapping)
        canonical = copy.copy(state)
        canonical.__dict__ = rotate(copy.deepcopy(vars(state)))
        for field in ("hands", "face_down_hidden", "had_both_kings"):
            setattr(canonical, field, {s: getattr(canonical, field)[s] for s in "ABCD"})
        predictions = getattr(self, "_prediction_rollforward_states", [])
        worker = copy.deepcopy(self, {id(predictions): []})
        worker.me = "D"
        tracker = rotate(copy.deepcopy(self._track[id(state)]))
        worker._track = {id(canonical): tracker}
        worker._my_initial_hands_by_state_id = {id(canonical): list(self._get_my_initial_hand(state))}
        worker._neural_public_history_by_state_id = {
            id(canonical): rotate(self._neural_public_history_by_state_id.get(id(state), []))}
        worker._refresh_public_piece_inference_impl(canonical, tracker, reason="relative_receive_frame")
        remaining = min(self.LATE_RECEIVE_ROUTE_SECONDS,
                        self.LATE_RECEIVE_ROUTE_SECONDS if budget_seconds is None else budget_seconds)
        remaining = max(0.0, remaining - (time.perf_counter() - started))
        result = worker._compare_late_receive_routes(canonical, "D", actions, remaining)
        self._late_receive_comparison_attempt = self._rotate_receive_evidence(
            worker._late_receive_comparison_attempt, inverse)
        if result is not None:
            result = self._rotate_receive_evidence(result, inverse)
            result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result

    def _score_receive_phase(self, state, player, action_type, block):
        value = super()._score_receive_phase(state, player, action_type, block)
        if (value >= 1e8 or not self._is_late_enemy_receive(
                state, player, self._track.get(id(state)))):
            return value
        # Cancel only the old late-non-shi offsets. Proven finishes, immediate
        # threats, shi tactics, public evidence and the other score terms stay.
        if action_type == "pass":
            return value + 10000.0
        if action_type == "receive" and block is not None:
            return value - (1000.0 if block in ("8", "9") else 10000.0)
        return value

    def _adjust_same_piece_receive_scores(self, state, player, scored_actions) -> bool:
        if (
            self.final_shi_risk
            or state.current_attack not in ("3", "4", "5", "6", "7")
            or not self._is_late_enemy_receive(state, player, self._track.get(id(state)))
        ):
            return False

        by_action = {item["action"]: item for item in scored_actions}
        same_piece = by_action.get(("receive", state.current_attack, None))
        passed = by_action.get(("pass", None, None))
        # Compare how to receive only when the natural receive already beats passing.
        # Leave any proven win to the existing forced-win evaluation.
        if (
            same_piece is None
            or (passed is not None and same_piece["score"] <= passed["score"])
            or any(item["score"] >= 1e8 for item in scored_actions)
        ):
            return False

        adjusted = False
        for royal in ("8", "9"):
            item = by_action.get(("receive", royal, None))
            if item is not None:
                item["score"] -= self.LATE_RECEIVE_ROYAL_RESERVE_PENALTY
                adjusted = True
        return adjusted

    @staticmethod
    def _late_receive_followup_key(state, player):
        return (tuple(sorted(state.hands[player])), state.turn, state.phase,
                state.attacker, state.current_attack, int(state.king_block_used),
                tuple(len(state.hands[seat]) for seat in "ABCD"))

    def _late_public_royal_bridge_score(self, state, player, tracker):
        """Prove a natural receive -> unreceivable royal -> final hidden pair.

        This is a shortcut for a completed continuation, not a bonus for pass.
        Counts are conservative public counts; sampled enemy cards are unused.
        """
        hand = list(state.hands[player])
        royals = [piece for piece in hand if piece in ("8", "9")]
        if (state.finished or state.turn != player or state.phase != "receive"
                or len(hand) != 4 or len(royals) != 1 or not state.king_block_used
                or state.current_attack not in hand or state.current_attack in ("8", "9")):
            return None
        pool = self._public_unknown_piece_pool(state, player, tracker)
        if pool is None or pool.get("8", 0) or pool.get("9", 0):
            return None
        hand.remove(state.current_attack)
        royal = royals[0]
        if not self._forced_win_attack_is_legal(
                tuple(hand), royal, block=None, king_used=True,
                had_both_kings=bool(state.had_both_kings.get(player, False))):
            return None
        hand.remove(royal)
        return float(self._best_pair_finish_score_from_hand(hand))

    def _late_other_action_value(self, state, actor, action, tracker):
        """Forecast a standard player's plan using their own cards and public actions.

        In particular, an opponent must not pick the piece missing from our
        private hand merely because a materialized sample contains that hand.
        """
        kind, block, attack = action
        hand = state.hands[actor]
        if kind == "pass":
            return 25.0 if self._same_team(actor, state.attacker) else 0.0
        if kind == "receive":
            after = self._timed_search_apply(state, actor, action)
            if any(len(after.hands[actor]) == 1 and move[0] == "attack"
                   for move in after.legal_actions(actor)):
                return 10000.0 + max(POINTS.get(move[2], 0) for move in after.legal_actions(actor))
            strength = max(Counter(after.hands[actor]).values(), default=0)
            return (22.0 + max(0, strength - 1) * 8.0
                    - (35.0 if block in ("8", "9") else 0.0)
                    - (35.0 if self._same_team(actor, state.attacker) else 0.0))
        remaining = list(hand)
        if block is not None:
            remaining.remove(block)
        remaining.remove(attack)
        if not remaining:
            return 10000.0 + self._forced_win_finish_score(block, attack)
        counts = Counter(hand)
        public_attacks = (tracker or {}).get("public_hand_models", {}).get(actor, {}).get("attacks", {})
        return (POINTS.get(attack, 0) * 0.25 + max(0, counts[attack] - 1) * 12.0
                + len(set(remaining)) * 3.0
                + (self._best_pair_finish_score_from_hand(remaining) * 0.3 if len(remaining) == 2 else 0.0)
                + (30.0 if public_attacks.get(attack, 0) else 0.0)
                - POINTS.get(block, 0) * 0.15
                - (30.0 if attack in ("8", "9") else 0.0)
                + ((25.0 if counts["1"] >= 3 else -10.0) if attack == "1" else 0.0))

    def _late_immediate_finish(self, state):
        """Resolve an actor's legal one/two-action finish, including at a leaf."""
        if state.finished:
            return state
        actor = state.turn
        if len(state.hands[actor]) > 2:
            return None
        finishes = []
        for action in state.legal_actions(actor):
            if action[0] == "pass":
                continue
            after = self._timed_search_apply(state, actor, action)
            if after.finished:
                finishes.append(after)
            elif action[0] == "receive":
                for attack in after.legal_actions(actor):
                    final = self._timed_search_apply(after, actor, attack)
                    if final.finished:
                        finishes.append(final)
        if not finishes:
            return None
        team = self._timed_search_team(actor)
        return max(finishes, key=lambda final: final.team_score.get(team, 0))

    def _late_other_action_distribution(self, state, actor, tracker):
        actions = state.legal_actions(actor)
        if ((getattr(self, "_late_receive_route_context", None) or {}).get("ally_rescue")
                and state.next_player(actor) == state.attacker
                and not self._same_team(actor, state.attacker)
                and len(state.hands[state.attacker]) == 2
                and any(move[0] == "receive" for move in actions)):
            # This last defender can see that passing lets the enemy finish
            # immediately. Forecast a receive attempt, without a fixed pass tax.
            actions = [move for move in actions if move[0] != "pass"]
        scored = sorted(((self._late_other_action_value(state, actor, action, tracker), action)
                         for action in actions), reverse=True)[:2]
        if not scored:
            return []
        peak = scored[0][0]
        choices = [(action, math.exp(max(-60.0, (score - peak) / 12.0))) for score, action in scored]
        choices = [(action, weight) for action, weight in choices if weight >= 0.01]
        total = sum(weight for _action, weight in choices)
        return [(action, weight / total) for action, weight in choices]

    def _late_predicted_other_bundle(
            self, root_state, worlds, root_player, root_information_set, baseline_scores,
            depth, deadline, stats, policy, tracker, public_history, cancel_event,
            tracker_cache, action_model_cache):
        groups = {}
        for world in worlds:
            key = self._information_set_decision_key(
                world.state, world.state.turn, root_information_set.key, public_history)
            groups.setdefault(key.digest, []).append(world)
        values = {}
        context = self._late_receive_route_context
        for group in groups.values():
            sample = group[0].state
            actor = sample.turn
            projected = self._information_set_project_tracker(tracker, root_player, public_history, sample)
            choices = self._late_other_action_distribution(sample, actor, projected)
            if not choices:
                values.update({world.index: self._timed_search_static_value(
                    world.state, root_player, baseline_scores) for world in group})
                continue
            observations = {}
            for action, weight in choices:
                observed = self._information_set_observed_action(root_player, actor, action)
                observations.setdefault(observed, []).append((action, weight))
            group_values = {world.index: 0.0 for world in group}
            for observed, alternatives in observations.items():
                children, parent_ids = [], {}
                for world in group:
                    for action, weight in alternatives:
                        index = context["next_world_index"]
                        context["next_world_index"] += 1
                        parent_ids[index] = (world.index, weight)
                        child = self._timed_search_apply(world.state, actor, action)
                        children.append(InformationSetSearchWorld(
                            index, child, world.probability * weight, world.confidence))
                outcome = self._information_set_search_bundle(
                    root_state, tuple(children), root_player, root_information_set,
                    baseline_scores, depth - 1, deadline, stats, policy, tracker,
                    tuple(public_history) + (observed,), cancel_event, tracker_cache, action_model_cache)
                for index, value in outcome.world_values:
                    parent, weight = parent_ids[index]
                    group_values[parent] += weight * value
            values.update(group_values)
        return InformationSetSearchOutcome(
            self._information_set_weighted_value(worlds, values), tuple(sorted(values.items())), len(policy))

    def _information_set_search_bundle(
            self, root_state, worlds, root_player, root_information_set,
            baseline_scores, depth, deadline, stats, policy, tracker,
            public_history=(), cancel_event=None, tracker_cache=None,
            action_model_cache=None):
        context = getattr(self, "_late_receive_route_context", None)
        if context is not None and worlds:
            if cancel_event is not None and cancel_event.is_set():
                raise InformationSetSearchCancelled()
            if time.perf_counter() >= deadline:
                raise InformationSetSearchDeadline("time_limit")
            terminal_values, ongoing = {}, []
            for world in worlds:
                final = self._late_immediate_finish(world.state)
                if final is None:
                    ongoing.append(world)
                else:
                    terminal_values[world.index] = self._timed_search_terminal_value(final, root_player, baseline_scores)
            if terminal_values:
                stats["nodes"] += len(terminal_values)
                if stats["nodes"] > stats["max_nodes"]:
                    raise InformationSetSearchDeadline("node_limit")
                if ongoing:
                    rest = self._information_set_search_bundle(
                        root_state, tuple(ongoing), root_player, root_information_set,
                        baseline_scores, depth, deadline, stats, policy, tracker,
                        public_history, cancel_event, tracker_cache, action_model_cache)
                    terminal_values.update(rest.values_dict())
                return InformationSetSearchOutcome(
                    self._information_set_weighted_value(worlds, terminal_values),
                    tuple(sorted(terminal_values.items())), len(policy))
            sample = worlds[0].state
            if (depth > 0 and all(not world.state.finished and world.state.turn != root_player
                                  for world in worlds)):
                cost = max(1, len(worlds))
                if stats["nodes"] + cost > stats["max_nodes"]:
                    raise InformationSetSearchDeadline("node_limit")
                stats["nodes"] += cost
                return self._late_predicted_other_bundle(
                    root_state, worlds, root_player, root_information_set, baseline_scores,
                    depth, deadline, stats, policy, tracker, public_history, cancel_event,
                    tracker_cache, action_model_cache)
            key = self._late_receive_followup_key(sample, root_player)
            if all(not world.state.finished and self._late_receive_followup_key(
                    world.state, root_player) == key for world in worlds):
                projected = self._information_set_project_tracker(
                    tracker, root_player, public_history, sample)
                cache_key = (key, tuple(sorted(projected.get("public_seen_counts", {}).items())))
                cache = context["bridge_cache"]
                if cache_key not in cache:
                    cache[cache_key] = self._late_public_royal_bridge_score(sample, root_player, projected)
                score = cache[cache_key]
                if score is not None:
                    cost = max(1, len(worlds))
                    if stats["nodes"] + cost > stats["max_nodes"]:
                        raise InformationSetSearchDeadline("node_limit")
                    stats["nodes"] += cost
                    context["bridge_hits"] += 1
                    context["bridge_scores"].add(score)
                    # Exactly the same scale as an actual terminal team win.
                    value = 100000.0 + score * 500.0
                    return InformationSetSearchOutcome(
                        value, tuple((world.index, value) for world in worlds), len(policy))
        return super()._information_set_search_bundle(
            root_state, worlds, root_player, root_information_set, baseline_scores,
            depth, deadline, stats, policy, tracker, public_history, cancel_event,
            tracker_cache, action_model_cache)

    def _late_receive_hypotheses(self, state, player, tracker, worlds):
        """Describe a bounded set of alternative attacker hands and hidden pairs."""
        hands = Counter()
        for world in worlds:
            hands[tuple(sorted(world.state.hands[state.attacker]))] += world.probability
        rows = []
        for hand, probability in hands.most_common(6):
            sample = copy.copy(worlds[0].state)
            sample.hands = dict(sample.hands)
            sample.hands[state.attacker] = list(hand)
            sample.turn, sample.phase = state.attacker, "attack"
            plans = []
            for action in sample.legal_actions(state.attacker):
                if action[0] != "attack_after_block":
                    continue
                remaining = list(hand)
                remaining.remove(action[1])
                remaining.remove(action[2])
                plans.append({"block": action[1], "attack": action[2], "remaining": sorted(remaining)})
            rows.append({"hand": list(hand), "probability": round(probability, 6), "plans": plans})
        # A lower bound in the weighted candidate set: in these worlds nobody
        # after our pass can legally receive before the attacker acts again.
        forced_return, estimated_return = 0.0, 0.0
        for world in worlds:
            cursor = self._timed_search_apply(world.state, player, ("pass", None, None))
            probability, forced = 1.0, True
            while cursor.turn != state.attacker:
                actor = cursor.turn
                if any(action[0] == "receive" for action in cursor.legal_actions(actor)):
                    forced = False
                choices = self._late_other_action_distribution(cursor, actor, tracker)
                probability *= sum(weight for action, weight in choices if action[0] == "pass")
                cursor = self._timed_search_apply(cursor, actor, ("pass", None, None))
            if forced:
                forced_return += world.probability
            estimated_return += world.probability * probability
        return rows, round(forced_return, 6), round(estimated_return, 6)

    def _ally_reach_interception_forecast(self, state, player, worlds):
        enemy = state.next_player(player)
        threatens = 0.0
        for world in worlds:
            cursor = self._timed_search_apply(world.state, player, ("pass", None, None))
            for receive in cursor.legal_actions(enemy):
                if receive[0] != "receive":
                    continue
                after = self._timed_search_apply(cursor, enemy, receive)
                for attack in after.legal_actions(enemy):
                    final = self._timed_search_apply(after, enemy, attack)
                    if (final.finished or (len(final.hands[enemy]) == 2
                            and not self._forced_win_receive_options(final.hands[player], attack[2])
                            and not self._forced_win_receive_options(final.hands[state.attacker], attack[2]))):
                        threatens += world.probability
                        break
                else:
                    continue
                break
        return {"enemy": enemy, "unchecked_next_attack_mass": round(threatens, 6),
                "source": "weighted_hypothetical_hands", "proven": False}

    def _late_royal_reserve_wait_available(self, state, player, tracker, actions):
        hand = tuple(state.hands[player])
        royals = [piece for piece in hand if piece in ("8", "9")]
        if len(royals) != 1 or not state.king_block_used:
            return False
        remaining = list(hand)
        remaining.remove(royals[0])
        if len(set(remaining)) != 3:
            return False  # A real repeat attack is evaluated on its own merits.
        if any(action[0] == "receive" and action[1] not in ("8", "9") for action in actions):
            return False
        pool = self._public_unknown_piece_pool(state, player, tracker)
        if pool is None or pool.get("8", 0) or pool.get("9", 0):
            return False
        incoming = [piece for piece, count in pool.items() if count > 0]
        return (all(self._forced_win_receive_options(hand, piece) for piece in incoming)
                and sum(piece in remaining for piece in incoming) >= 2)

    def _compare_late_receive_routes(self, state, player, actions, budget_seconds=None):
        self._late_receive_comparison_attempt = None
        tracker = self._track.get(id(state))
        rescue = self._is_ally_reach_rescue_position(state, player, tracker)
        if (not self.TIME_SEARCH_ENABLED
                or not (rescue or self._is_late_enemy_receive(state, player, tracker))
                or getattr(self, "_time_search_cancel_event", None) is not None
                or (not rescue and (len(state.hands[player]) != 4
                                    or not any(piece in ("8", "9") for piece in state.hands[player])))
                or ("pass", None, None) not in actions
                or not any(action[0] == "receive" for action in actions)
                or (not rescue and any(len(state.hands[seat]) <= 2 for seat in "ABCD"
                                       if not self._same_team(seat, player)))):
            return None
        if rescue and player != "D":
            return self._compare_rotated_ally_rescue(state, player, actions, budget_seconds)
        routes = [(("pass", None, None),)]
        for receive in actions:
            if receive[0] == "receive":
                after = self._timed_search_apply(state, player, receive)
                routes.extend((receive, attack) for attack in after.legal_actions(player))
        if len(routes) < 2:
            return None
        started = time.perf_counter()
        attempt = {"source": "weighted_public_information_routes", "proven": False,
                   "status": "incomplete", "applied": False, "completed_depths": [],
                   "context": "ally_reach_rescue" if rescue else "late_enemy_receive",
                   "target_depth": self.LATE_RECEIVE_ROUTE_DEPTH, "samples": 0}
        self._late_receive_comparison_attempt = attempt
        budget = min(self.LATE_RECEIVE_ROUTE_SECONDS, self.TIME_SEARCH_HARD_MAX_SECONDS,
                     self.TIME_SEARCH_HARD_MAX_SECONDS if budget_seconds is None else max(0.0, budget_seconds))
        if budget <= 0:
            attempt.update(stop_reason="time_limit", elapsed_ms=0)
            return None
        deadline = started + budget
        stats = {"nodes": 0, "max_nodes": min(60000, int(self.TIME_SEARCH_MAX_NODES))}
        context = {"bridge_cache": {}, "bridge_hits": 0, "bridge_scores": set(), "next_world_index": 1000000,
                   "ally_rescue": rescue}
        previous = getattr(self, "_late_receive_route_context", None)
        self._late_receive_route_context = context
        completed = None
        stop_reason = None
        try:
            if rescue:
                # Audit this critical pass/receive choice independently of the
                # speculative pools rolled forward during earlier decisions.
                # All routes still share one posterior-weighted candidate set.
                attempt["sampling_source"] = "fresh_current_public_information"
                attempt["sampling_seed"] = f"{self._timed_search_public_seed(state, player, tracker):016x}"
                samples = self._timed_search_generate_sample_states(
                    state, player, tracker, self.LATE_RECEIVE_ROUTE_SAMPLES)
            else:
                samples = self._timed_search_sample_states(state, player, tracker, self.LATE_RECEIVE_ROUTE_SAMPLES)
            information_set, worlds = self._information_set_search_worlds(state, player, tracker, samples)
            attempt["samples"] = len(worlds)
            if len(worlds) < 8:
                attempt["stop_reason"] = "insufficient_worlds"
                return None
            route_children = {}
            for route in routes:
                children = []
                for world in worlds:
                    child = world.state
                    for action in route:
                        child = self._timed_search_apply(child, player, action)
                    children.append(InformationSetSearchWorld(
                        world.index, child, world.probability, world.confidence))
                route_children[route] = tuple(children)
            # Finish a cheaper, fully paired comparison first. A deeper timeout
            # must not discard it or mix scores from different horizons/routes.
            # A rescue offer can be intercepted and returned before reaching
            # the ready ally. Complete that extra receive/attack cycle before
            # using a shallower result, particularly after spending our royal.
            first_depth = self.ALLY_RESCUE_FIRST_DEPTH if rescue else self.LATE_RECEIVE_ROUTE_FIRST_DEPTH
            depths = sorted({min(first_depth, self.LATE_RECEIVE_ROUTE_DEPTH),
                             self.LATE_RECEIVE_ROUTE_DEPTH})
            for depth in depths:
                values, world_values = {}, {}
                try:
                    for route in routes:
                        history = tuple(self._information_set_observed_action(player, player, action) for action in route)
                        result = self._information_set_search_bundle(
                            state, route_children[route], player, information_set, dict(state.team_score),
                            depth - len(route), deadline, stats,
                            InformationSetPolicy(), tracker, history,
                            getattr(self, "_time_search_cancel_event", None), {}, {})
                        values[route] = result.value
                        world_values[route] = result.values_dict()
                except InformationSetSearchDeadline as error:
                    stop_reason = str(error) or "time_limit"
                    break
                completed = (depth, values, world_values)
                attempt["completed_depths"].append(depth)
            if completed is None:
                attempt["stop_reason"] = stop_reason or "time_limit"
                return None
            depth, values, world_values = completed
            if rescue:
                hypotheses, forced_return, estimated_return = [], None, None
                forecast = self._ally_reach_interception_forecast(state, player, worlds)
            else:
                hypotheses, forced_return, estimated_return = self._late_receive_hypotheses(state, player, tracker, worlds)
                forecast = None
        except InformationSetSearchCancelled:
            attempt["stop_reason"] = "cancelled"
            return None  # Public-state cancellation invalidates every iteration.
        except InformationSetSearchDeadline as error:
            attempt["stop_reason"] = str(error) or "time_limit"
            return None
        except (TypeError, ValueError):
            attempt["stop_reason"] = "evaluation_error"
            return None
        finally:
            self._late_receive_route_context = previous
            attempt["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
            attempt["nodes"] = stats["nodes"]
        best_receive = max(routes[1:], key=lambda route: values[route])
        pass_value = values[routes[0]]
        receive_value = values[best_receive]
        best = routes[0] if pass_value > receive_value else best_receive
        differences = [(world.probability, world_values[routes[0]][world.index]
                        - world_values[best_receive][world.index]) for world in worlds]
        mean_difference = sum(weight * value for weight, value in differences)
        effective_samples = information_set.effective_candidate_count
        variance = sum(weight * (value - mean_difference) ** 2 for weight, value in differences)
        # This is dispersion of the paired hypothetical worlds, not a calibrated
        # confidence interval or a percentage chance of winning a real game.
        dispersion_band = 2.0 * math.sqrt(variance / max(1.0, effective_samples))
        reserve_wait = bool(
            not rescue and information_set.confidence >= 0.5 and effective_samples >= 8
            and abs(pass_value - receive_value) <= dispersion_band
            and self._late_royal_reserve_wait_available(state, player, tracker, actions))
        if reserve_wait:
            best = routes[0]
        summary = (self._middle_signal_summary(tracker)
                   if rescue and hasattr(self, "_middle_signal_summary") else None)
        return {**attempt, "status": "budget_limited" if stop_reason else "completed",
                "stop_reason": stop_reason,
                "attacker": state.attacker,
                "middle_signal_inference": summary,
                "ally_reach_interception": forecast,
                "chosen": best, "margin": abs(pass_value - receive_value),
                "pass_value": round(pass_value, 3), "receive_value": round(receive_value, 3),
                "selection_basis": "royal_reserve_within_sample_dispersion" if reserve_wait else "paired_route_value",
                "dispersion_band": round(dispersion_band, 3),
                "effective_samples": round(effective_samples, 3),
                "routes": [{"actions": list(route), "value": round(values[route], 3)} for route in routes],
                "samples": len(worlds), "depth": depth,
                "confidence": round(information_set.confidence, 6),
                "reliable": information_set.confidence >= 0.5 and effective_samples >= 8,
                "attacker_hypotheses": hypotheses,
                "forced_round_return_mass": forced_return,
                "round_return_estimate": estimated_return,
                "round_return_basis": "uncalibrated_actor_hand_and_public_action_model",
                "public_bridge_hits": context["bridge_hits"],
                "public_bridge_scores": sorted(context["bridge_scores"]),
                "nodes": stats["nodes"], "elapsed_ms": round((time.perf_counter() - started) * 1000, 2)}

    def _record_generic_response_evidence(
            self, state, player, actions, baseline_action, selected_action, **evidence):
        deferred = getattr(self, "_late_receive_deferred_records", None)
        if isinstance(deferred, list):
            deferred.append((state, player, list(actions), baseline_action, selected_action, evidence))
            return False
        return super()._record_generic_response_evidence(
            state, player, actions, baseline_action, selected_action, **evidence)

    def _select_action_with_measurement(self, state, player, actions):
        previous = getattr(self, "_late_receive_deferred_records", None)
        tracker = self._track.get(id(state))
        eligible = (self._is_ally_reach_rescue_position(state, player, tracker)
                    or self._next_enemy_finish_position(state, player, actions)
                    or (hasattr(self, "_last_team_lance_context")
                        and self._last_team_lance_context(state, player, actions) is not None)
                    or (self._is_late_enemy_receive(state, player, tracker)
                        and len(state.hands[player]) == 4
                        and any(piece in ("8", "9") for piece in state.hands[player])))
        self._late_receive_deferred_records = [] if eligible else previous
        try:
            chosen = self._select_late_receive_action(state, player, actions)
            if eligible:
                records = self._late_receive_deferred_records or []
                self._late_receive_deferred_records = previous
                for recorded_state, actor, legal, baseline, proposed, evidence in records:
                    # Covers both newly searched and cached response plans.
                    if proposed == chosen:
                        super()._record_generic_response_evidence(
                            recorded_state, actor, legal, baseline, chosen, **evidence)
            return chosen
        finally:
            self._late_receive_deferred_records = previous

    def _select_late_receive_action(self, state, player, actions):
        started = time.perf_counter()
        self._late_receive_comparison_attempt = None
        tracker = self._track.get(id(state), {})
        pending = tracker.pop("pending_late_receive_route", None)
        if (pending and pending["key"] == self._late_receive_followup_key(state, player)
                and pending["action"] in actions):
            chosen = pending["action"]
            if pending.get("context") == "next_enemy_finish":
                before = copy.deepcopy(tracker)
                baseline = super()._select_action_with_measurement(state, player, actions)
                authority = self._rule_search_authority(self.last_decision_reason, self.last_score_fallback_detail)
                if "proven" in (authority, self.last_rule_search_authority):
                    tracker.pop("last_enemy_reach_counterattack", None)
                    self.last_attack_candidate_snapshot.pop("enemy_reach_counterattack", None)
                    return baseline
                if baseline != chosen:
                    tracker.clear()
                    tracker.update(before)
                    self._commit_timed_search_action(state, player, chosen)
                    self.last_attack_candidate_scores = []
                self._set_decision_reason("score_fallback")
                self._set_score_fallback_detail("attack_after_next_enemy_finish_comparison")
                self.last_rule_search_authority = "strong"
                return chosen
            self._commit_timed_search_action(state, player, chosen)
            if pending.get("context") == "enemy_reach_counterattack":
                self._set_decision_reason("score_fallback")
                self._set_score_fallback_detail("attack_after_stopping_enemy_reach")
                self.last_rule_search_authority = "strong"
                return chosen
            self._set_decision_reason("time_search")
            comparison = tracker.get("last_late_receive_comparison", {})
            prefix = "ally_reach_rescue" if comparison.get("context") == "ally_reach_rescue" else "late_receive"
            self._set_score_fallback_detail(f"{prefix}_followup_{chosen[2]}")
            self.last_rule_search_authority = "strong"
            self.last_attack_candidate_scores = [
                {"action": row["actions"][1], "score": row["value"],
                 "candidate_role": "paired_receive_followup"}
                for row in comparison.get("routes", ())
                if len(row["actions"]) == 2 and row["actions"][0] == comparison["chosen"][0]
            ]
            return chosen
        tracker.pop("last_enemy_reach_counterattack", None)
        before = copy.deepcopy(tracker)
        with self._measure_performance("inference"):
            counterattack = self._enemy_reach_counterattack(state, player, actions)
        chosen = super()._select_action_with_measurement(state, player, actions)
        authority = self._rule_search_authority(self.last_decision_reason, self.last_score_fallback_detail)
        if counterattack and "proven" not in (authority, self.last_rule_search_authority):
            return self._keep_enemy_reach_counterattack(state, player, tracker, before, chosen, counterattack)
        if ("proven" not in (authority, self.last_rule_search_authority)
                and self._next_enemy_finish_position(state, player, actions)):
            with self._measure_performance("inference"):
                next_finish = self._compare_next_enemy_finish_routes(state, player, actions, tracker)
            if next_finish and next_finish["applied"]:
                return self._keep_enemy_reach_counterattack(state, player, tracker, before, chosen, next_finish)
            if next_finish:
                tracker["last_enemy_reach_counterattack"] = next_finish
        if authority != "ordinary" or self.last_rule_search_authority not in (None, "", "ordinary"):
            return chosen
        remaining_seconds = float(self.TIME_SEARCH_HARD_MAX_SECONDS) - (time.perf_counter() - started)
        with self._measure_performance("search"):
            comparison = self._compare_late_receive_routes(state, player, actions, remaining_seconds)
        if comparison is None:
            attempt = self._late_receive_comparison_attempt
            if attempt is not None:
                self._track[id(state)]["last_late_receive_comparison"] = copy.deepcopy(attempt)
            return chosen
        comparison["applied"] = ((comparison.get("reliable", False)
                                  and comparison["margin"] >= self.LATE_RECEIVE_ROUTE_MARGIN)
                                 or comparison.get("selection_basis") == "royal_reserve_within_sample_dispersion")
        tracker = self._track[id(state)]
        tracker["last_late_receive_comparison"] = comparison
        if not comparison["applied"]:
            return chosen
        comparison["baseline_candidate_scores"] = copy.deepcopy(self.last_attack_candidate_scores)
        route = comparison["chosen"]
        if route[0] != chosen:
            tracker.clear()
            tracker.update(before)
            tracker["last_late_receive_comparison"] = comparison
            self._commit_timed_search_action(state, player, route[0])
        if len(route) == 2:
            after = self._timed_search_apply(state, player, route[0])
            tracker["pending_late_receive_route"] = {
                "key": self._late_receive_followup_key(after, player), "action": route[1]}
        root_values = {}
        for row in comparison["routes"]:
            action = tuple(row["actions"][0])
            root_values[action] = max(root_values.get(action, -float("inf")), row["value"])
        self.last_attack_candidate_scores = [
            {"action": action, "score": value, "candidate_role": "paired_receive_route"}
            for action, value in root_values.items()
        ]
        self._set_decision_reason("time_search")
        prefix = "ally_reach_rescue" if comparison.get("context") == "ally_reach_rescue" else "late_receive"
        self._set_score_fallback_detail(
            f"{prefix}_routes_depth_{comparison['depth']}_samples_{comparison['samples']}_"
            f"{'pass' if len(route) == 1 else 'receive_attack_' + str(route[1][2])}"
            f"{'_reserve_uncertain' if comparison.get('selection_basis') == 'royal_reserve_within_sample_dispersion' else ''}"
            f"{'_budget_limited' if comparison.get('status') == 'budget_limited' else ''}")
        self.last_rule_search_authority = "strong"
        return route[0]

    def _keep_enemy_reach_counterattack(self, state, player, tracker, before, previous, plan):
        receive = plan["receive"]
        context = plan.get("context", "enemy_reach_counterattack")
        if previous != receive:
            search = tracker.get("last_time_limited_search")
            tracker.clear()
            tracker.update(before)
            if search and search != before.get("last_time_limited_search"):
                tracker["last_time_limited_search"] = {
                    **search, "final_response_action": receive, "override_accepted": False,
                    "selection_stage": context,
                }
        self._commit_neural_tiebreak_action(state, player, receive)
        after = self._timed_search_apply(state, player, receive)
        tracker["pending_late_receive_route"] = {
            "action": plan["attack"], "key": self._late_receive_followup_key(after, player),
            "context": context,
        }
        tracker["last_enemy_reach_counterattack"] = {**plan, "previous_response": previous}
        if context == "next_enemy_finish":
            self.last_attack_candidate_scores = []
        self._set_decision_reason("score_fallback")
        self._set_score_fallback_detail("receive_to_stop_next_enemy_finish" if context == "next_enemy_finish"
                                        else "receive_stop_enemy_reach_keep_own_finish")
        self.last_rule_search_authority = "strong"
        return receive

    def _finalize_attack_candidate_snapshot(self, actions, chosen):
        super()._finalize_attack_candidate_snapshot(actions, chosen)
        tracker = self._track.get(getattr(self, "_live_plan_review_state_id", None), {})
        counterattack = tracker.get("last_enemy_reach_counterattack")
        if counterattack and (counterattack.get("context") == "next_enemy_finish"
                              or self.last_score_fallback_detail in (
                                  "receive_stop_enemy_reach_keep_own_finish", "attack_after_stopping_enemy_reach")):
            self.last_attack_candidate_snapshot["enemy_reach_counterattack"] = copy.deepcopy(counterattack)
        comparison = tracker.get("last_late_receive_comparison")
        if comparison and (self.last_score_fallback_detail.startswith(("late_receive_", "ally_reach_rescue_"))
                           or getattr(self, "_late_receive_comparison_attempt", None) is not None):
            self.last_attack_candidate_snapshot["late_receive_comparison"] = copy.deepcopy(comparison)
