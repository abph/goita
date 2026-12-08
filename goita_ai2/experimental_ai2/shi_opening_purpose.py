"""Distinguish an opening that preserves receiving options from a shi attack."""


class ShiOpeningPurposeMixin:
    def on_public_action(self, state, player, action):
        super().on_public_action(state, player, action)
        if (
            self.final_shi_risk or player != self.me
            or action[0] not in ("attack", "attack_after_block")
        ):
            return

        tracker = self._track.get(id(state))
        if tracker is None:
            return
        if len(tracker["my_attack_history"]) != 1:
            tracker.pop("opening_shi_receive_probe", None)
            return

        action_type, block, attack = action
        initial = tracker["my_init_count"]
        if (
            player == state.dealer
            and action_type == "attack_after_block"
            and block == attack == "1"
            and initial["1"] == 3
            and initial["8"] and initial["9"]
            and not self._has_strong_repeat_attack(initial)
            and not tracker.get("attack_intent")
            and not tracker.get("active_forced_win_plan")
        ):
            # This opening spends two of the three shi and keeps both royals.
            # Derive its purpose from our own cards so a replay tracks it too.
            tracker["opening_shi_receive_probe"] = True
            tracker["shi_attack_mode"] = False
            tracker["shi_attack_mode_source"] = None

    def _weak_shi_attack_plan_value(self, state, player):
        tracker = self._track.get(id(state), {})
        if (
            tracker.get("opening_shi_receive_probe")
            and not tracker.get("shi_attack_mode")
            and not tracker.get("inherit_ally_shi_attack")
        ):
            # An independent relay or enemy exhaustion is still scored by
            # the existing tactics. A pass alone does not revive this plan.
            return 0.0
        return super()._weak_shi_attack_plan_value(state, player)

