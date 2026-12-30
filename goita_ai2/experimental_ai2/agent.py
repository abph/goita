"""強化中AI2: current-AI first, with neural tie-breaking for close choices."""

from __future__ import annotations

import copy
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from goita_ai2.current_ai.agent import RuleBasedAgent as CurrentRuleBasedAgent
from goita_ai2.current_ai.endgame import ForcedWinStatus
from goita_ai2.current_ai.forced_win_planner import (
    ForcedWinPlan,
    ForcedWinProofSource,
    ForcedWinRoute,
    ForcedWinScoreMode,
    ForcedWinTiming,
    ForcedWinWinner,
)
from goita_ai2.neural_policy import NeuralPolicyModel, live_state_payload
from goita_ai2.experimental_ai2.kyosha_continuation import KyoshaContinuationMixin
from goita_ai2.experimental_ai2.shi_approval import FirstShiApprovalMixin
from goita_ai2.experimental_ai2.belief_endgame import BeliefEndgameMixin
from goita_ai2.experimental_ai2.shi_block_reserve import ShiBlockReserveMixin
from goita_ai2.experimental_ai2.planned_block_reserve import PlannedBlockReserveMixin
from goita_ai2.experimental_ai2.public_response_inference import PublicResponseInferenceMixin
from goita_ai2.experimental_ai2.upside_search import UpsideSearchMixin
from goita_ai2.experimental_ai2.final_shi_continuation import FinalShiContinuationMixin
from goita_ai2.experimental_ai2.shi_support_change import ShiSupportChangeMixin
from goita_ai2.experimental_ai2.shi_opening_purpose import ShiOpeningPurposeMixin
from goita_ai2.experimental_ai2.live_plan_review import LivePlanReviewMixin
from goita_ai2.experimental_ai2.late_receive import LateReceiveMixin
from goita_ai2.experimental_ai2.opening_pair_receive import OpeningPairReceiveMixin
from goita_ai2.experimental_ai2.middle_signal_inference import MiddleSignalInferenceMixin
from goita_ai2.experimental_ai2.lance_reserve import LanceReserveMixin
from goita_ai2.experimental_ai2.public_receive_proof import PublicReceiveProofMixin
from goita_ai2.experimental_ai2.guaranteed_receive_comparison import GuaranteedReceiveComparisonMixin
from goita_ai2.experimental_ai2.attack_and_block_plan import AttackAndBlockPlanMixin
from goita_ai2.experimental_ai2.opening_receive_plans import OpeningReceivePlansMixin
from goita_ai2.experimental_ai2.ally_royal_continuation import AllyRoyalContinuationMixin
from goita_ai2.experimental_ai2.royal_receive_followup import RoyalReceiveFollowupMixin
from goita_ai2.experimental_ai2.ally_shi_lance import AllyShiLanceMixin


Action = Tuple[str, Optional[str], Optional[str]]
MODEL_PATH = Path(__file__).resolve().parent / "data" / "neural_policy.json"


class RuleBasedAgent(AllyShiLanceMixin, RoyalReceiveFollowupMixin, AllyRoyalContinuationMixin, GuaranteedReceiveComparisonMixin, PublicReceiveProofMixin, OpeningReceivePlansMixin, AttackAndBlockPlanMixin, LivePlanReviewMixin, MiddleSignalInferenceMixin, OpeningPairReceiveMixin, LateReceiveMixin, ShiSupportChangeMixin, FinalShiContinuationMixin, PublicResponseInferenceMixin, UpsideSearchMixin,
                     PlannedBlockReserveMixin, BeliefEndgameMixin, FirstShiApprovalMixin,
                     ShiBlockReserveMixin, LanceReserveMixin, KyoshaContinuationMixin,
                     ShiOpeningPurposeMixin, CurrentRuleBasedAgent):
    """Keep the current AI decision unless its own scores show a close tie."""

    _shared_neural_model: Optional[NeuralPolicyModel] = None
    _shared_neural_error: Optional[str] = None
    SECOND_ATTACK_SHI_RESERVE_SIGNAL_BONUS = 60.0

    def __init__(self, name: str = "強化中AI2"):
        super().__init__(name=name)
        self.PRESERVE_SHI_FOR_THIRD_ATTACK_ENABLED = True
        self.ALLY_SHI_SPARE_THIRD_BIG_ATTACK_ENABLED = True
        self.SHI_ATTACK_PACKAGE_ENABLED = True
        self.ALLY_GUARANTEED_WIN_NO_SELF_FINISH_ENABLED = True
        self.PRESERVE_PUBLIC_UNSTOPPABLE_FINISH_ENABLED = True
        self.LARGE_HAND_RECEIVE_PUBLIC_PROOF_ENABLED = True
        # Strong opening hands have enough value to protect that the hidden
        # piece must be judged by the whole continuation, not only by its
        # immediate piece value.  Keep this experiment isolated from the saved
        # Intermediate (Middle 3) profile.
        self.STRONG_OPENING_CONTINUATION_PROOF_ENABLED = True
        self.STRONG_OPENING_CONTINUATION_ABSOLUTE_RANKS = ("SS", "S", "A")
        self.PRESERVE_ROYALS_WITHOUT_OPENING_CONTINUATION_ENABLED = True
        # Retained for diagnostics and compatibility with older snapshots.
        self.NEURAL_PRIMARY_ENABLED = False
        self.NEURAL_TIEBREAK_ENABLED = True
        self.NEURAL_TIEBREAK_MIN_NEURAL_MARGIN = 0.5
        self.NEURAL_TIEBREAK_MIN_CURRENT_GAP = 5.0
        self.NEURAL_TIEBREAK_MAX_CURRENT_GAP = 20.0
        self.NEURAL_TIEBREAK_CURRENT_RELATIVE_GAP = 0.05
        self.last_neural_shadow: Dict[str, Any] = {}
        self._neural_public_history_by_state_id: Dict[int, List[dict]] = {}

    def _initial_upside_forced_win_plan(
        self,
        state,
        player: str,
        actions: List[Action],
    ) -> Optional[ForcedWinPlan]:
        """Use a singleton kyosha probe only when a strong hand still wins.

        After blocking one shi and attacking the only kyosha, every other
        kyosha may be returned before its stock is exhausted. The remaining
        shi receives shi, either royal receives every non-shi/non-kyosha
        attack, and the complete kaku or hisha pair cannot be received by an
        opponent. This proves a 50-point floor while preserving the branch
        where the two royals finish for 100 points.

        The absolute-rank gate keeps this exceptional one-card signal out of
        ordinary hands. No opponent hand is inspected by this proof.
        """
        established = super()._initial_upside_forced_win_plan(
            state,
            player,
            actions,
        )
        if established is not None:
            return established

        if not bool(self.STRONG_OPENING_CONTINUATION_PROOF_ENABLED):
            return None
        axes = self._initial_hand_axes_for_state(state, player)
        absolute_rank = str(axes.get("absolute_rank", axes.get("rank", "D")))
        if absolute_rank not in self.STRONG_OPENING_CONTINUATION_ABSOLUTE_RANKS:
            return None

        hand = list(state.hands[player])
        counts = Counter(hand)
        big_pair = next(
            (piece for piece in ("7", "6") if counts.get(piece, 0) == 2),
            None,
        )
        action: Action = ("attack_after_block", "1", "2")
        if not (
            len(hand) == 8
            and counts.get("1", 0) >= 2
            and counts.get("2", 0) == 1
            and counts.get("8", 0) == 1
            and counts.get("9", 0) == 1
            and big_pair is not None
            and action in actions
        ):
            return None

        return ForcedWinPlan(
            action=action,
            timing=ForcedWinTiming.INITIAL,
            score_mode=ForcedWinScoreMode.HIGH_SCORE_BRANCH,
            winner=ForcedWinWinner.SELF,
            route=ForcedWinRoute.BRANCHING,
            proof_source=ForcedWinProofSource.INITIAL_PATTERN,
            minimum_score=50.0,
            expected_score=50.0,
            maximum_score=100.0,
            immediate=False,
            trigger="strong_hand_single_kyosha_exhaustion_route",
            planned_steps=(("1", "2"),),
        )

    def _eight_card_shallow_plan_action(
        self, state, player: str, actions: List[Action], *, has_non_king_attack_option: bool
    ) -> Optional[Tuple[Action, Dict[str, object]]]:
        baseline = self._opening_continuation_plan(
            state, player, actions, has_non_king_attack_option=has_non_king_attack_option,
        )
        baseline = self._opening_lance_signal_plan(
            state, player, actions, baseline,
            has_non_king_attack_option=has_non_king_attack_option,
        )
        return self._apply_attack_and_block_plan(state, player, actions, baseline)

    def _opening_continuation_plan(
        self,
        state,
        player: str,
        actions: List[Action],
        *,
        has_non_king_attack_option: bool,
    ) -> Optional[Tuple[Action, Dict[str, object]]]:
        """Protect a strong opening's guaranteed score when choosing a block.

        The established planner first chooses the attack purpose. Compare the
        legal blocks by the exact solver for strong hands or when preserving
        receiving options would change the opening. This includes
        both a full lap of passes and branches where another player receives
        the opening attack and returns a different piece.
        """
        baseline = super()._eight_card_shallow_plan_action(
            state,
            player,
            actions,
            has_non_king_attack_option=has_non_king_attack_option,
        )
        if (
            baseline is None
            or not bool(self.STRONG_OPENING_CONTINUATION_PROOF_ENABLED)
        ):
            return baseline

        axes = self._initial_hand_axes_for_state(state, player)
        absolute_rank = str(axes.get("absolute_rank", axes.get("rank", "D")))

        baseline_action, baseline_plan = baseline
        baseline_attack = baseline_action[2]
        if baseline_attack is None:
            return baseline

        same_attack_actions = [
            action
            for action in actions
            if action[0] == "attack_after_block"
            and action[1] is not None
            and action[2] == baseline_attack
        ]
        if len(same_attack_actions) < 2:
            return baseline
        receive_preference = self._opening_block_receive_preference(
            state, player, same_attack_actions, baseline,
            has_non_king_attack_option=has_non_king_attack_option,
        )
        if (receive_preference is None
                and absolute_rank not in self.STRONG_OPENING_CONTINUATION_ABSOLUTE_RANKS):
            return baseline

        # The public exact solver normally begins at six cards.  An opening
        # block plus attack leaves exactly six, so permit this root only while
        # comparing these gated eight-card openings.
        had_instance_limit = "EXACT_FORCED_WIN_MAX_HAND" in self.__dict__
        previous_limit = getattr(self, "EXACT_FORCED_WIN_MAX_HAND", 6)
        self.EXACT_FORCED_WIN_MAX_HAND = max(8, int(previous_limit))
        proven = []
        try:
            for action in same_attack_actions:
                result = self._forced_win_result_after_attack_action(
                    state,
                    player,
                    action,
                )
                if (
                    result.status != ForcedWinStatus.PROVEN
                    or result.minimum_score is None
                ):
                    continue
                minimum = float(result.minimum_score)
                expected = (
                    minimum
                    if result.expected_score is None
                    else float(result.expected_score)
                )
                maximum = (
                    expected
                    if result.maximum_score is None
                    else float(result.maximum_score)
                )
                proven.append((minimum, expected, maximum, action))
        finally:
            if had_instance_limit:
                self.EXACT_FORCED_WIN_MAX_HAND = previous_limit
            else:
                self.__dict__.pop("EXACT_FORCED_WIN_MAX_HAND", None)

        if not proven:
            if receive_preference is not None:
                self._track[id(state)]["shallow_eight_card_plan"] = receive_preference[1]
                return receive_preference
            return baseline

        # Safe-thinking priority: guaranteed score, then expected score, then
        # the best reachable score. Use the wider receiving options on exact
        # ties before keeping the established shallow plan.
        preferred_action = receive_preference[0] if receive_preference else None
        minimum, expected, maximum, chosen = max(
            proven,
            key=lambda item: (
                item[0],
                item[1],
                item[2],
                item[3] == preferred_action,
                item[3] == baseline_action,
            ),
        )

        proof_rows = []
        for candidate_minimum, candidate_expected, candidate_maximum, action in proven:
            proof_rows.append({
                "action": list(action),
                "score": candidate_minimum,
                "minimum_score": round(candidate_minimum, 3),
                "expected_score": round(candidate_expected, 3),
                "maximum_score": round(candidate_maximum, 3),
                "candidate_role": "opening_continuation_proof",
            })
        proof_rows.sort(
            key=lambda row: (
                float(row["minimum_score"]),
                float(row["expected_score"]),
                float(row["maximum_score"]),
            ),
            reverse=True,
        )
        self.last_attack_candidate_scores = proof_rows

        future = self._future_attack_plan_for_action(state, player, chosen)
        if future is not None and len(future.get("steps", [])) == 3:
            steps = [(chosen[1], chosen[2])] + list(future["steps"])
            selected_plan = {
                "source_hand": sorted(str(piece) for piece in state.hands[player]),
                "steps": steps,
                "attacks": [step_attack for _block, step_attack in steps],
                "final_pair": steps[-1],
                "finish_score": float(future.get("finish_score", minimum)),
                "receive_width_after_opening": self._planned_receive_width(
                    list(future.get("remaining_hand", []))
                ),
                "projected_score": float(expected),
                "inference_revision": int(
                    self._track.get(id(state), {}).get("piece_inference_revision", 0)
                ),
            }
        else:
            selected_plan = dict(baseline_plan)
            selected_plan["steps"] = [
                (chosen[1], chosen[2]),
                *list(selected_plan.get("steps", []))[1:],
            ]

        selected_plan["opening_continuation_proof"] = {
            "absolute_rank": absolute_rank,
            "attack": baseline_attack,
            "minimum_score": round(minimum, 3),
            "expected_score": round(expected, 3),
            "maximum_score": round(maximum, 3),
            "compared_blocks": len(same_attack_actions),
            "proven_blocks": len(proven),
        }
        tracker = self._track.get(id(state))
        if tracker is not None:
            tracker["shallow_eight_card_plan"] = selected_plan
        return chosen, selected_plan

    @classmethod
    def _neural_model(cls) -> Optional[NeuralPolicyModel]:
        if cls._shared_neural_model is not None:
            return cls._shared_neural_model
        if cls._shared_neural_error is not None:
            return None
        try:
            cls._shared_neural_model = NeuralPolicyModel.load(MODEL_PATH)
        except Exception as error:  # A missing model must not stop a game.
            cls._shared_neural_error = f"{type(error).__name__}: {error}"
        return cls._shared_neural_model

    def remember_dealt_hand(self, state, hand: List[str]) -> None:
        """Seed this seat's tracker from the original deal before its first event."""
        if id(state) not in self._my_initial_hands_by_state_id:
            self._my_initial_hands_by_state_id[id(state)] = list(hand)

    def on_public_action(self, state, player: str, action: Action) -> None:
        super().on_public_action(state, player, action)
        action_type, block, attack = action
        visible_block = block
        if action_type == "attack_after_block" and player != self.me:
            visible_block = None
        self._neural_public_history_by_state_id.setdefault(id(state), []).append({
            "player": str(player),
            "action": [action_type, visible_block, attack],
        })

    def _opening_royal_without_continuation_fallback(
        self,
        state,
        player: str,
        actions: List[Action],
        rule_action: Action,
        *,
        rule_reason: str,
        rule_authority: str,
        attack_count_before: int,
    ) -> Optional[Action]:
        """Keep both royals when an ordinary first attack has no next route.

        A first royal attack is meaningful when a proven or strategic planner
        supplies its continuation.  A plain score fallback does not establish
        that route: playing the second royal next would still leave the third
        attack unexplained.  In that case prefer a truthful repeated attack,
        then an emergency kyosha/shi probe, before spending either royal.
        """
        action_type, _block, attack = rule_action
        tracker = self._track.get(id(state))
        hand = state.hands[player]
        if (
            not bool(self.PRESERVE_ROYALS_WITHOUT_OPENING_CONTINUATION_ENABLED)
            or rule_authority != "ordinary"
            or rule_reason != "score_fallback"
            or tracker is None
            or action_type not in ("attack", "attack_after_block")
            or attack not in ("8", "9")
            or int(attack_count_before) != 0
            or "8" not in hand
            or "9" not in hand
        ):
            return None

        if isinstance(tracker.get("active_forced_win_plan"), dict):
            return None
        planned_intent = tracker.get("planned_attack_intent")
        if (
            isinstance(planned_intent, dict)
            and str(planned_intent.get("attack_piece")) == str(attack)
            and bool(planned_intent.get("success_condition"))
        ):
            return None

        non_royal = [
            action
            for action in actions
            if action[0] in ("attack", "attack_after_block")
            and action[2] is not None
            and action[2] not in ("8", "9")
        ]
        if not non_royal:
            return None

        # Preserve the two royals as future receiving/finishing pieces when a
        # non-royal hidden piece is available as well.
        keep_both_royals = [
            action for action in non_royal if action[1] not in ("8", "9")
        ]
        if keep_both_royals:
            non_royal = keep_both_royals

        scores = {
            tuple(item.get("action", ())): float(item.get("score"))
            for item in self.last_attack_candidate_scores
            if isinstance(item, dict)
            and isinstance(item.get("action"), (list, tuple))
            and len(item.get("action")) == 3
            and item.get("score") is not None
        }

        def best(candidates: List[Action]) -> Optional[Action]:
            if not candidates:
                return None
            return max(candidates, key=lambda action: scores.get(action, -math.inf))

        truthful_repeat = [
            action
            for action in non_royal
            if action[2] != "1"
            and (
                action[2] in ("6", "7")
                or state.hands[player].count(action[2]) >= 2
                or self._singleton_first_attack_has_concrete_purpose(
                    state,
                    player,
                    action[0],
                    action[1],
                    action[2],
                )
            )
        ]
        selected = best(truthful_repeat)
        if selected is not None:
            return selected

        # When every ordinary piece would send a false multiplicity signal,
        # a kyosha or shi probe is the smaller concession.  It keeps both
        # royals available and avoids inventing a royal sequence with no third
        # attack.  Kyosha is preferred so two shi can still receive or finish.
        selected = best([action for action in non_royal if action[2] == "2"])
        if selected is not None:
            return selected
        selected = best([action for action in non_royal if action[2] == "1"])
        if selected is not None:
            return selected
        return best(non_royal)

    def select_action(self, state, player: str, actions: List[Action]) -> Action:
        previous_state_id = getattr(self, "_live_plan_review_state_id", None)
        self._live_plan_review_state_id = id(state)
        try:
            return self._select_action_with_neural_tiebreak(state, player, actions)
        finally:
            self._live_plan_review_state_id = previous_state_id

    def _adjust_second_attack_signal_scores(self, state, player, scored_actions) -> bool:
        tracker = self._track.get(id(state), {})
        shi_count = state.hands[player].count("1")
        if (
            self.final_shi_risk
            or tracker.get("my_attack_count") != 1
            or tracker.get("my_init_count", {}).get("1") != 3
            or shi_count < 2
        ):
            return False

        baseline = max(scored_actions, key=lambda item: item["score"])
        if (
            baseline["score"] >= 1e8
            or self._false_attack_sequence_signal_penalty(state, player, *baseline["action"]) <= 0
        ):
            return False

        # A shi attack can show the ally a reserve that really exists. Value it
        # in this comparison while leaving room for a materially stronger attack.
        for item in scored_actions:
            _, block, attack = item["action"]
            if attack == "1" and shi_count > 1 + (block == "1"):
                item["score"] += self.SECOND_ATTACK_SHI_RESERVE_SIGNAL_BONUS
        return True

    def _second_attack_preserving_royal(self, state, player, actions, tracker):
        """Keep a receiving piece when the early royal pair has no proven finish."""
        history = tracker.get("my_attack_history", ())
        if (
            state.phase != "attack"
            or self.final_shi_risk
            or not self.KING_GYOKU_FORCE_ORDER
            or not tracker.get("kg_plan_active")
            or len(history) != 1
            or history[0] not in ("8", "9")
        ):
            return actions, None

        remaining_royal = "9" if history[0] == "8" else "8"
        reserve_actions = [action for action in actions if remaining_royal not in action[1:]]
        if not reserve_actions or not any(action[2] == remaining_royal for action in actions):
            return actions, None

        # The proof accounts for the next hidden block, the third attack, and
        # the finish beyond it. A full lap on this royal alone is insufficient.
        proven_royal_actions = {
            action for action in actions
            if remaining_royal in action[1:]
            and self._forced_win_result_after_attack_action(state, player, action).status
            == ForcedWinStatus.PROVEN
        }
        if proven_royal_actions:
            # Keep proven royal routes and the regular alternatives available
            # to the existing high-score comparison.
            eligible_actions = [
                action for action in actions
                if action in proven_royal_actions or action in reserve_actions
            ]
            return eligible_actions, None
        return reserve_actions, remaining_royal

    def _select_action_with_neural_tiebreak(self, state, player: str, actions: List[Action]) -> Action:
        # The current AI still evaluates the position so proven wins and other
        # exact guards remain available. Keep a clean tracker snapshot because
        # its chosen move may be replaced by the learned human policy.
        self._ensure_trackers(state)
        tracker = self._track.get(id(state))
        tracker_before = copy.deepcopy(tracker) if tracker is not None else None
        actions, reserved_royal = self._second_attack_preserving_royal(
            state, player, actions, tracker or {},
        )
        guaranteed_cycle = self._ally_guaranteed_cycle_review(state, player, actions, tracker or {})
        rule_actions = [("pass", None, None)] if guaranteed_cycle is not None else actions
        rule_action = super().select_action(state, player, rule_actions)
        if guaranteed_cycle is not None:
            self._set_decision_reason("score_fallback")
            self._set_score_fallback_detail("pass_ally_guaranteed_cycle")
            self.last_rule_search_authority = "proven"
            self.last_attack_candidate_snapshot["ally_guaranteed_cycle"] = guaranteed_cycle
        active_plan = (
            self._track.get(id(state), {}).get("active_forced_win_plan")
            if self._track.get(id(state)) is not None
            else None
        )
        if (
            isinstance(active_plan, dict)
            and active_plan.get("trigger")
            == "strong_hand_single_kyosha_exhaustion_route"
            and rule_action == ("attack_after_block", "1", "2")
        ):
            self._set_decision_reason("tsume")
            self._set_score_fallback_detail(
                "high_score_strong_single_kyosha_exhaustion_"
                "safe_50_max_100"
            )
        rule_reason = str(self.last_decision_reason or "")
        rule_detail = str(self.last_score_fallback_detail or "")
        rule_authority = str(self.last_rule_search_authority or "ordinary")
        if reserved_royal is not None and rule_authority != "proven":
            rule_reason = "score_fallback"
            rule_detail = f"attack_preserve_last_royal_without_continuation_{reserved_royal}"
            rule_authority = "strong"
            self._set_decision_reason(rule_reason)
            self._set_score_fallback_detail(rule_detail)
            self.last_rule_search_authority = rule_authority
            self._finalize_attack_candidate_snapshot(actions, rule_action)
        royal_fallback = self._opening_royal_without_continuation_fallback(
            state,
            player,
            actions,
            rule_action,
            rule_reason=rule_reason,
            rule_authority=rule_authority,
            attack_count_before=int(
                (tracker_before or {}).get("my_attack_count", 0)
            ),
        )
        if royal_fallback is not None and royal_fallback != rule_action:
            original_royal = rule_action[2]
            if tracker_before is not None:
                live_tracker = self._track.get(id(state))
                if live_tracker is not None:
                    live_tracker.clear()
                    live_tracker.update(tracker_before)
            rule_action = royal_fallback
            self._commit_neural_tiebreak_action(state, player, rule_action)
            rule_reason = "score_fallback"
            rule_detail = (
                "attack_preserve_royals_without_continuation_"
                f"{rule_action[2]}"
            )
            rule_authority = "strong"
            self._set_decision_reason(rule_reason)
            self._set_score_fallback_detail(rule_detail)
            self.last_rule_search_authority = rule_authority
            self.last_attack_intent_comparison = {
                "kind": "preserve_royals_without_continuation",
                "selected": "fallback",
                "planned_attack": original_royal,
                "selected_attack": rule_action[2],
                "reason": "opening_royal_has_no_third_attack",
            }
            self.last_attack_candidate_snapshot = {}
            self._finalize_attack_candidate_snapshot(actions, rule_action)
        if rule_authority != "proven":
            shi_block_review = self._last_shi_block_review(
                state, player, actions, rule_action, tracker_before,
            )
            if shi_block_review is not None:
                self._invalidate_branched_attack_plan(state, "last_shi_block_reserve")
                rule_action = shi_block_review["selected_action"]
                rule_reason = "score_fallback"
                rule_detail = "block_keep_last_shi_after_ally_folds"
                rule_authority = "strong"
                self._set_decision_reason(rule_reason)
                self._set_score_fallback_detail(rule_detail)
                self.last_rule_search_authority = rule_authority
                self.last_attack_intent_comparison = None
                self._finalize_attack_candidate_snapshot(actions, rule_action)
                self.last_attack_candidate_snapshot["last_shi_block_reserve"] = shi_block_review
        protect_shi_continuation = rule_detail.startswith(
            "attack_enemy_team_shi_remaining_"
        )
        protect_attack_reserve = self._rule_preserves_continuation_reserve(
            state,
            player,
            rule_action,
        )
        protect_unstoppable_finish = rule_detail.startswith(
            "pass_preserve_public_unstoppable_finish_piece_"
        )
        if protect_shi_continuation or protect_attack_reserve:
            rule_authority = "strong"
        forced_receive, pass_risk = self._enemy_finish_receive_action(
            state,
            player,
            actions,
            rule_action,
            review_ally_cover=(rule_authority == "ordinary"
                               or (rule_action[0] == "pass" and rule_authority != "proven")),
        )
        # Either legal receive stops the immediate finish. Keep a receive
        # already paired with a proven follow-up by the score comparison.
        if (rule_action[0] == "receive"
                and self._track.get(id(state), {}).get("guaranteed_receive_comparison")):
            forced_receive = None
        prevent_enemy_immediate_finish = forced_receive is not None
        if prevent_enemy_immediate_finish:
            if forced_receive != rule_action:
                rule_action = forced_receive
                if tracker_before is not None:
                    live_tracker = self._track.get(id(state))
                    if live_tracker is not None:
                        search = live_tracker.get("last_time_limited_search")
                        live_tracker.clear()
                        live_tracker.update(tracker_before)
                        if pass_risk and search:
                            live_tracker["last_time_limited_search"] = {
                                **search, "final_response_action": rule_action,
                                "override_accepted": False, "selection_stage": "enemy_reach_pass_risk",
                            }
                self._commit_neural_tiebreak_action(
                    state,
                    player,
                    rule_action,
                )
            rule_reason = "score_fallback"
            rule_detail = ("receive_prevent_enemy_finish_without_ally_cover" if pass_risk
                           else "receive_prevent_enemy_immediate_finish")
            rule_authority = "strong" if pass_risk else "proven"
            self._set_decision_reason(rule_reason)
            self._set_score_fallback_detail(rule_detail)
            self.last_rule_search_authority = rule_authority
            if pass_risk:
                self.last_attack_candidate_snapshot["enemy_reach_pass_risk"] = {
                    **pass_risk, "selected_receive": rule_action[1],
                }

        if rule_reason == "time_search" and rule_authority == "ordinary":
            ally_royal_review = self._ally_royal_continuation_review(state, player, actions, rule_action)
            if ally_royal_review and ally_royal_review["applied"]:
                rule_action = ("pass", None, None)
                live_tracker = self._track[id(state)]
                search = live_tracker.get("last_time_limited_search")
                if tracker_before is not None:
                    live_tracker.clear()
                    live_tracker.update(tracker_before)
                if search:
                    live_tracker["last_time_limited_search"] = {
                        **search, "final_response_action": rule_action,
                        "override_accepted": False, "selection_stage": "ally_royal_continuation",
                    }
                self._commit_neural_tiebreak_action(state, player, rule_action)
                rule_reason = "score_fallback"
                rule_detail = "pass_ally_royal_keep_attack"
                rule_authority = "strong"
                self._set_decision_reason(rule_reason)
                self._set_score_fallback_detail(rule_detail)
                self.last_rule_search_authority = rule_authority
            if ally_royal_review:
                self.last_attack_candidate_snapshot["ally_royal_continuation"] = ally_royal_review

        current_comparison = self._current_ai_tiebreak_candidates(
            actions,
            rule_action,
            rule_authority,
        )
        self._record_neural_shadow(
            state,
            player,
            actions,
            rule_action,
            eligible_actions=current_comparison["eligible_actions"],
        )
        snapshot = self.last_neural_shadow
        recommended = tuple(snapshot.get("recommended_action", ()))
        neural_available = bool(snapshot.get("available")) and recommended in actions
        margin = float(snapshot.get("margin") or 0.0)
        current_comparison["selected_gap"] = snapshot.get(
            "current_score_gap"
        )
        safety_locked = rule_authority == "proven"
        block_only_disagreement = self._neural_block_only_disagreement(
            rule_action,
            recommended,
        )
        required_margin = float(self.NEURAL_TIEBREAK_MIN_NEURAL_MARGIN)
        current_choice_status = str(current_comparison["status"])
        confidence_deferred = bool(
            neural_available
            and recommended != rule_action
            and margin < required_margin
        )
        apply_neural = bool(
            self.NEURAL_TIEBREAK_ENABLED
            and neural_available
            and recommended != rule_action
            and not safety_locked
            and current_choice_status == "close"
            and recommended in current_comparison["eligible_actions"]
            and margin >= required_margin
        )

        selected = recommended if apply_neural else rule_action
        snapshot.update({
            "mode": "tiebreak",
            "applied": apply_neural,
            "selected_action": list(selected),
            "safety_locked": safety_locked,
            "confidence_deferred": confidence_deferred,
            "required_margin": required_margin,
            "block_only_disagreement": block_only_disagreement,
            "current_choice_status": current_choice_status,
            "current_score_gap": current_comparison.get("selected_gap"),
            "current_gap_limit": current_comparison.get("gap_limit"),
            "current_candidate_count": len(
                current_comparison["eligible_actions"]
            ),
            "prevent_enemy_immediate_finish": (
                prevent_enemy_immediate_finish
            ),
            "protect_shi_continuation": protect_shi_continuation,
            "protect_attack_reserve": protect_attack_reserve,
            "protect_unstoppable_finish": protect_unstoppable_finish,
            "rule_reason": rule_reason,
            "rule_detail": rule_detail,
            "rule_authority": rule_authority,
        })
        if not apply_neural:
            return rule_action

        if tracker_before is not None:
            live_tracker = self._track.get(id(state))
            if live_tracker is not None:
                live_tracker.clear()
                live_tracker.update(tracker_before)
        self._commit_neural_tiebreak_action(state, player, selected)
        self.last_attack_intent_comparison = None
        self.last_attack_candidate_snapshot = {}
        self._finalize_attack_candidate_snapshot(actions, selected)
        self._set_decision_reason("neural_tiebreak")
        self._set_score_fallback_detail(
            f"neural_tiebreak_current_gap_"
            f"{float(current_comparison['selected_gap'] or 0.0):.3f}_"
            f"neural_margin_{margin:.3f}"
        )
        return selected

    def _rule_preserves_continuation_reserve(
        self,
        state,
        player: str,
        rule_action: Action,
    ) -> bool:
        """Whether the rule keeps the last copy for a repeated attack plan."""
        action_type, block, attack = rule_action
        if (
            action_type != "attack_after_block"
            or attack is None
            or block == attack
        ):
            return False
        initial_hand = self._get_my_initial_hand(state)
        tracker = self._track.get(id(state), {})
        return bool(
            initial_hand.count(attack) >= 3
            and state.hands[player].count(attack) == 2
            and tracker.get("my_last_attack") == attack
        )

    def _enemy_finish_receive_action(
        self,
        state,
        player: str,
        actions: List[Action],
        rule_action: Action,
        *,
        review_ally_cover: bool,
    ) -> Tuple[Optional[Action], Optional[dict]]:
        """Protect both the last receive and a likely unopposed return."""
        attacker = state.attacker
        if not (
            state.phase == "receive"
            and self.last_score_fallback_detail != "receive_stop_enemy_reach_keep_own_finish"
            and attacker is not None
            and not self._same_team(attacker, player)
            and len(state.hands.get(attacker, ())) == 2
            and any(action[0] == "pass" for action in actions)
        ):
            return None, None
        receives = [action for action in actions if action[0] == "receive"]
        if not receives:
            return None, None
        pass_risk = None
        if state.next_player(player) != attacker:
            if not review_ally_cover:
                return None, None
            pass_risk = self._enemy_reach_pass_risk(state, player)
            if pass_risk is None or pass_risk["no_ally_receive_mass"] < self.ENEMY_REACH_PASS_RISK_MIN:
                return None, None
            if rule_action in receives:
                return rule_action, pass_risk
        scores = {
            tuple(item.get("action", ())): float(item.get("score"))
            for item in self.last_attack_candidate_scores
            if isinstance(item, dict)
            and isinstance(item.get("action"), (list, tuple))
            and len(item.get("action")) == 3
            and item.get("score") is not None
        }
        return max(receives, key=lambda action: scores.get(action, -math.inf)), pass_risk

    def _current_ai_tiebreak_candidates(
        self,
        actions: List[Action],
        rule_action: Action,
        rule_authority: str,
    ) -> Dict[str, Any]:
        """Return only actions that the current AI itself scored as very close."""
        result: Dict[str, Any] = {
            "status": "rule_locked",
            "eligible_actions": [rule_action],
            "selected_gap": None,
            "gap_limit": None,
        }
        if rule_authority != "ordinary" or len(actions) <= 1:
            return result

        scores: Dict[Action, float] = {}
        for item in self.last_attack_candidate_scores:
            if not isinstance(item, dict):
                continue
            raw_action = item.get("action")
            raw_score = item.get("score")
            if not isinstance(raw_action, (list, tuple)) or len(raw_action) != 3:
                continue
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(score):
                continue
            action = tuple(raw_action)
            if action in actions:
                scores[action] = score

        if rule_action not in scores or len(scores) < 2:
            result["status"] = "score_unavailable"
            return result
        rule_score = scores[rule_action]
        best_score = max(scores.values())
        if rule_score < best_score - 1e-6:
            result["status"] = "rule_selected_outside_score"
            return result

        relative_gap = abs(rule_score) * float(
            self.NEURAL_TIEBREAK_CURRENT_RELATIVE_GAP
        )
        gap_limit = min(
            float(self.NEURAL_TIEBREAK_MAX_CURRENT_GAP),
            max(
                float(self.NEURAL_TIEBREAK_MIN_CURRENT_GAP),
                relative_gap,
            ),
        )
        close_actions = []
        for action in actions:
            if action not in scores:
                continue
            gap = rule_score - scores[action]
            if gap < -1e-6 or gap > gap_limit + 1e-6:
                continue
            close_actions.append(action)

        result["gap_limit"] = round(gap_limit, 6)
        if len(close_actions) < 2:
            result["status"] = "clear"
            return result
        result["status"] = "close"
        result["eligible_actions"] = close_actions
        return result

    @staticmethod
    def _neural_block_only_disagreement(
        rule_action: Action,
        neural_action: Action,
    ) -> bool:
        """Whether both policies chose the same attack but different blocks."""
        return bool(
            len(rule_action) == 3
            and len(neural_action) == 3
            and rule_action[0] == neural_action[0] == "attack_after_block"
            and rule_action[2] == neural_action[2]
            and rule_action[1] != neural_action[1]
        )

    def _commit_neural_tiebreak_action(
        self,
        state,
        player: str,
        action: Action,
    ) -> None:
        """Commit only state needed before on_public_action sees the move."""
        tracker = self._track.get(id(state))
        if tracker is None:
            return
        for key in (
            "pending_weak_hand_shi_signal",
            "pending_ally_force_king_attack_piece",
            "pending_inferred_endgame_attack",
            "pending_low_reentry_attack_piece",
            "pending_kyosha_receive_attack_piece",
            "pending_kyosha_receive_source",
            "pending_conditional_response_attack_piece",
            "pending_shi_insertion_attack_piece",
        ):
            tracker[key] = False if key == "pending_weak_hand_shi_signal" else None

        action_type, block, _attack = action
        if action_type in ("attack", "attack_after_block"):
            self._commit_timed_search_action(state, player, action)
        elif (
            action_type == "receive"
            and block == "1"
            and state.attacker == tracker.get("ally")
            and state.current_attack == "1"
        ):
            tracker["my_shi_approval_pending"] = True

    def _record_neural_shadow(
        self,
        state,
        player: str,
        actions: List[Action],
        chosen: Action,
        *,
        eligible_actions: List[Action],
    ) -> None:
        started = time.perf_counter()
        model = self._neural_model()
        if model is None:
            self.last_neural_shadow = {
                "available": False,
                "error": self._shared_neural_error or "model unavailable",
            }
            return
        try:
            self._ensure_trackers(state)
            initial_hand = self._get_my_initial_hand(state)
            history = self._neural_public_history_by_state_id.get(id(state), [])
            payload = live_state_payload(
                state,
                player,
                initial_hand=initial_hand,
                history=history,
            )
            ranked = model.rank_actions(payload, actions)
            eligible = set(eligible_actions)
            eligible_ranked = [item for item in ranked if item[0] in eligible]
            considered = eligible_ranked if len(eligible_ranked) > 1 else ranked
            recommended, top_score = considered[0]
            second_score = considered[1][1] if len(considered) > 1 else top_score
            selected_gap = None
            current_scores: Dict[Action, float] = {}
            for item in self.last_attack_candidate_scores:
                if not isinstance(item, dict):
                    continue
                raw_action = item.get("action")
                if not isinstance(raw_action, (list, tuple)) or len(raw_action) != 3:
                    continue
                try:
                    score = float(item.get("score"))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(score):
                    current_scores[tuple(raw_action)] = score
            if chosen in current_scores and recommended in current_scores:
                selected_gap = round(
                    current_scores[chosen] - current_scores[recommended],
                    6,
                )
            self.last_neural_shadow = {
                "available": True,
                "mode": "tiebreak_candidate",
                "rule_action": list(chosen),
                "recommended_action": list(recommended),
                "global_recommended_action": list(ranked[0][0]),
                "match": tuple(recommended) == tuple(chosen),
                "margin": round(float(top_score - second_score), 6),
                "current_score_gap": selected_gap,
                "top_candidates": [
                    {"action": list(action), "score": round(float(score), 6)}
                    for action, score in ranked[:3]
                ],
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            }
        except Exception as error:
            self.last_neural_shadow = {
                "available": False,
                "error": f"{type(error).__name__}: {error}",
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            }


__all__ = ["RuleBasedAgent"]
