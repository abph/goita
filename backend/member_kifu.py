"""Account-owned records. Ownership and entitlement are checked in each transaction."""

import json
import secrets
from collections import Counter
from datetime import datetime, timezone, timedelta

from backend.member_store import MemberError
from backend.research_kifu_store import normalize_research_kifu_tags


def automatic_hand_tags(payload, seat):
    """Tag the owner's original hand, using exact counts rather than thresholds."""
    if seat not in ("A", "B", "C", "D"):
        return []
    hands = payload.get("hand", {})
    hand = hands.get(f"p{'ABCD'.index(seat)}", "") if isinstance(hands, dict) else ""
    counts = Counter(hand if isinstance(hand, str) else "")
    tags = []
    if counts["王"] and counts["玉"]:
        tags.append("王玉")
    if counts["し"] in (3, 4):
        tags.append(f"{counts['し']}し")
    if counts["香"] in (2, 3, 4):
        tags.append(f"{counts['香']}香")
    for piece in ("馬", "銀", "金"):
        if counts[piece] in (2, 3, 4):
            tags.append(f"{counts[piece]}中駒")
    if counts["角"] == 2 or counts["飛"] == 2:
        tags.append("大駒ペア")
    return normalize_research_kifu_tags(tags)


class MemberKifuStore:
    LIMIT = 1000
    FREE_LIMIT = 20

    def __init__(self, members):
        self.members = members

    def _owner(self, db, token, *, paid=False):
        row = self.members._session_row(db, token)
        member = self.members._public(row)
        if member["must_change_password"]:
            raise MemberError(403, "先にパスワードを変更してください。")
        if paid and not member["paid_active"]:
            raise MemberError(403, "新規保存には有効な有料権限が必要です。")
        return member["member_id"]

    @staticmethod
    def _record(row, detail=True):
        payload = json.loads(row["payload_json"])
        result = {key: row[key] for key in ("id", "created_at", "title", "memo")}
        result["tags"] = json.loads(row["tags_json"])
        result["favorite"] = bool(row["favorite"])
        result["my_seat"] = payload.get("my_seat", "")
        for key, default in (("round_index", 1), ("dealer", "A"), ("winner", ""), ("gained_score", 0)):
            result[key] = payload.get(key, default)
        if detail:
            result["payload"] = payload
        return result

    def list(self, token):
        with self.members._db() as db:
            owner = self._owner(db, token)
            rows = db.execute("SELECT * FROM member_kifu WHERE member_id = ? ORDER BY created_at DESC, id DESC", (owner,)).fetchall()
            return [self._record(row, False) for row in rows]

    def statistics(self, token):
        # Read one owner-scoped snapshot; neither derived results nor seat data
        # are written to analytics or training stores.
        with self.members._db() as db:
            owner = self._owner(db, token)
            rows = db.execute("SELECT payload_json FROM member_kifu WHERE member_id = ?", (owner,)).fetchall()
        result = dict(total=len(rows), counted=0, wins=0, losses=0, points_for=0,
                      points_against=0, self_finishes=0, partner_finishes=0,
                      unset=0, spectator=0, incomplete=0)
        initial_shi = dict(counted=0, average=None, missing_hand=0, distribution=[
            dict(count=count, rounds=0, percentage=None) for count in range(5)
        ])
        total_shi = 0
        for row in rows:
            payload = json.loads(row["payload_json"])
            seat = payload.get("my_seat", "")
            if seat == "spectator":
                result["spectator"] += 1
                continue
            if seat not in ("A", "B", "C", "D"):
                result["unset"] += 1
                continue
            hands = payload.get("hand", {})
            hand = hands.get(f"p{'ABCD'.index(seat)}") if isinstance(hands, dict) else None
            if isinstance(hand, str) and len(hand) == 8 and all(piece in "し香馬銀金角飛王玉" for piece in hand):
                # Count the original deal, including unfinished saved rounds.
                # The final bucket groups hands with four or more shi.
                shi_count = hand.count("し")
                initial_shi["counted"] += 1
                total_shi += shi_count
                initial_shi["distribution"][min(shi_count, 4)]["rounds"] += 1
            else:
                initial_shi["missing_hand"] += 1
            winner = payload.get("winner")
            points = payload.get("gained_score")
            if winner not in ("A", "B", "C", "D") or type(points) is not int or points <= 0:
                result["incomplete"] += 1
                continue
            result["counted"] += 1
            if (seat in "AC") == (winner in "AC"):
                result["wins"] += 1
                result["points_for"] += points
                result["self_finishes" if seat == winner else "partner_finishes"] += 1
            else:
                result["losses"] += 1
                result["points_against"] += points
        result["win_rate"] = round(100 * result["wins"] / result["counted"], 1) if result["counted"] else None
        result["point_difference"] = result["points_for"] - result["points_against"]
        if initial_shi["counted"]:
            initial_shi["average"] = round(total_shi / initial_shi["counted"], 2)
            for bucket in initial_shi["distribution"]:
                bucket["percentage"] = round(100 * bucket["rounds"] / initial_shi["counted"], 1)
        result["initial_shi"] = initial_shi
        return result

    @staticmethod
    def _analysis_summary(rounds):
        summary = dict(
            counted=len(rounds),
            wins=0,
            losses=0,
            points_for=0,
            points_against=0,
            point_difference=0,
            self_finishes=0,
            partner_finishes=0,
            win_rate=None,
        )
        for item in rounds:
            if item["won"]:
                summary["wins"] += 1
                summary["points_for"] += item["points"]
                if item["self_finish"]:
                    summary["self_finishes"] += 1
                else:
                    summary["partner_finishes"] += 1
            else:
                summary["losses"] += 1
                summary["points_against"] += item["points"]
        if summary["counted"]:
            summary["win_rate"] = round(
                100 * summary["wins"] / summary["counted"],
                1,
            )
        summary["point_difference"] = (
            summary["points_for"] - summary["points_against"]
        )
        return summary

    @classmethod
    def _analysis_groups(cls, rounds, field, minimum=3):
        grouped = {}
        for item in rounds:
            for label in item[field]:
                grouped.setdefault(label, []).append(item)
        results = []
        for label, items in grouped.items():
            if len(items) < minimum:
                continue
            results.append({"label": label, **cls._analysis_summary(items)})
        return sorted(
            results,
            key=lambda item: (
                -float(item["win_rate"] or 0),
                -int(item["point_difference"]),
                -int(item["counted"]),
                str(item["label"]),
            ),
        )

    def analysis(self, token):
        """Return an owner-only, deterministic analysis of saved rounds."""
        with self.members._db() as db:
            owner = self._owner(db, token)
            rows = db.execute(
                "SELECT payload_json, tags_json FROM member_kifu "
                "WHERE member_id = ? ORDER BY created_at DESC, id DESC",
                (owner,),
            ).fetchall()

        rounds = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
                stored_tags = json.loads(row["tags_json"])
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            seat = payload.get("my_seat", "")
            winner = payload.get("winner")
            points = payload.get("gained_score")
            if (
                seat not in ("A", "B", "C", "D")
                or winner not in ("A", "B", "C", "D")
                or type(points) is not int
                or points <= 0
            ):
                continue
            dealer = payload.get("dealer")
            won = (seat in "AC") == (winner in "AC")
            rounds.append({
                "seat": seat,
                "dealer": dealer if dealer in ("A", "B", "C", "D") else "",
                "won": won,
                "points": points,
                "self_finish": won and seat == winner,
                "hand_features": automatic_hand_tags(payload, seat),
                "tags": normalize_research_kifu_tags(
                    stored_tags if isinstance(stored_tags, list) else []
                ),
            })

        counted = len(rounds)
        dealer_rounds = [item for item in rounds if item["dealer"] == item["seat"]]
        non_dealer_rounds = [
            item
            for item in rounds
            if item["dealer"] and item["dealer"] != item["seat"]
        ]
        return {
            "total": len(rows),
            "counted": counted,
            "sample_level": (
                "insufficient" if counted < 5
                else "reference" if counted < 10
                else "trend"
            ),
            "minimum_group_size": 3,
            "overall": self._analysis_summary(rounds),
            "recent": self._analysis_summary(rounds[:20]),
            "dealer": self._analysis_summary(dealer_rounds),
            "non_dealer": self._analysis_summary(non_dealer_rounds),
            "unknown_dealer": counted - len(dealer_rounds) - len(non_dealer_rounds),
            "hand_features": self._analysis_groups(rounds, "hand_features"),
            "tags": self._analysis_groups(rounds, "tags"),
        }

    def save(self, token, *, title, memo, tags, payload):
        return self.save_many(token, [dict(title=title, memo=memo, tags=tags, payload=payload)])[0]

    def save_many(self, token, records):
        """Save the complete import in one transaction, including capacity checks."""
        with self.members._db(write=True) as db:
            member_id = self._owner(db, token)
            member = self.members._public(self.members._session_row(db, token))
            if not self.members.can_save_kifu(member):
                raise MemberError(403, "新規保存には有効な会員権限が必要です。")
            limit = (self.LIMIT if member["paid_active"] and self.LIMIT != 1000 else
                     self.members.kifu_limit(member, self.members._reward_settings_from_db(db)))
            if db.execute("SELECT COUNT(*) FROM member_kifu WHERE member_id = ?", (member_id,)).fetchone()[0] + len(records) > limit:
                raise MemberError(409, f"保存上限の{limit}件に達しました。不要な棋譜を削除してください。")
            saved = []
            now = datetime.now(timezone.utc)
            for index, record in enumerate(records):
                record_id = "K-" + secrets.token_hex(16)
                created = (now - timedelta(microseconds=index)).isoformat(timespec="microseconds")
                db.execute("""INSERT INTO member_kifu
                    (id, member_id, created_at, title, memo, tags_json, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""", (
                    record_id, member_id, created, record["title"], record["memo"],
                    json.dumps(record["tags"], ensure_ascii=False), json.dumps(record["payload"], ensure_ascii=False),
                ))
                saved.append(self._record(db.execute("SELECT * FROM member_kifu WHERE id = ? AND member_id = ?", (record_id, member_id)).fetchone()))
            if saved:
                items = ["save_kifu"]
                if any(record["tags"] for record in records):
                    items.append("tag_kifu")
                self.members._record_achievements(db, member_id, items)
            return saved

    def save_automatic(self, token, *, round_id, seat, payload):
        """Commit the opt-in, capacity check and deduplication in one transaction."""
        with self.members._db(write=True) as db:
            owner = self._owner(db, token)
            member = self.members._public(self.members._session_row(db, token))
            if not self.members.can_save_kifu(member):
                raise MemberError(403, "新規保存には有効な会員権限が必要です。")
            setting = db.execute("SELECT auto_save FROM member_kifu_settings WHERE member_id = ?", (owner,)).fetchone()
            if not setting or not setting["auto_save"]:
                return None
            if db.execute("SELECT 1 FROM member_kifu_auto_saves WHERE member_id = ? AND round_id = ?", (owner, round_id)).fetchone():
                return None
            if seat not in ("A", "B", "C", "D") or payload.get("winner") not in ("A", "B", "C", "D"):
                raise MemberError(409, "棋譜は終局後に保存できます")
            limit = (self.LIMIT if member["paid_active"] and self.LIMIT != 1000 else
                     self.members.kifu_limit(member, self.members._reward_settings_from_db(db)))
            if db.execute("SELECT COUNT(*) FROM member_kifu WHERE member_id = ?", (owner,)).fetchone()[0] >= limit:
                db.execute("UPDATE member_kifu_settings SET auto_save = 0 WHERE member_id = ?", (owner,))
                return {"status": "limit", "member_id": owner, "limit": limit}
            saved = dict(payload, my_seat=seat, anonymous=False)
            now = datetime.now(timezone.utc)
            tags = automatic_hand_tags(saved, seat)
            db.execute("""INSERT INTO member_kifu
                (id, member_id, created_at, title, memo, tags_json, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)""", (
                "K-" + secrets.token_hex(16), owner, now.isoformat(timespec="seconds"),
                "", "", json.dumps(tags, ensure_ascii=False), json.dumps(saved, ensure_ascii=False),
            ))
            first_auto_save = db.execute(
                "SELECT 1 FROM member_kifu_auto_saves WHERE member_id = ? LIMIT 1", (owner,)
            ).fetchone() is None
            db.execute("INSERT INTO member_kifu_auto_saves VALUES (?, ?)", (owner, round_id))
            self.members._record_achievements(db, owner, ("save_kifu", "auto_save_kifu"))
            return {"status": "saved", "member_id": owner, "first_auto_save": first_auto_save}

    def access(self, token, record_id, *, action="get", title="", memo="", tags=None, my_seat=None):
        with self.members._db(write=action != "get") as db:
            owner = self._owner(db, token)
            row = db.execute("SELECT * FROM member_kifu WHERE member_id = ? AND id = ?", (owner, record_id)).fetchone()
            if row is None:
                raise MemberError(404, "棋譜が見つかりません")
            if action == "delete":
                if row["favorite"]:
                    raise MemberError(409, "お気に入りの棋譜は削除できません。先にお気に入りを解除してください。")
                db.execute("DELETE FROM member_kifu WHERE member_id = ? AND id = ?", (owner, record_id))
                return None
            if action == "edit":
                payload = json.loads(row["payload_json"])
                if my_seat is not None:
                    payload["my_seat"] = my_seat
                db.execute("UPDATE member_kifu SET title = ?, memo = ?, tags_json = ?, payload_json = ? WHERE member_id = ? AND id = ?", (
                    title.strip() or row["title"], memo.strip(),
                    row["tags_json"] if tags is None else json.dumps(tags, ensure_ascii=False),
                    json.dumps(payload, ensure_ascii=False), owner, record_id,
                ))
                row = db.execute("SELECT * FROM member_kifu WHERE member_id = ? AND id = ?", (owner, record_id)).fetchone()
                if tags:
                    self.members._record_achievements(db, owner, ["tag_kifu"])
            return self._record(row)

    def set_favorite(self, token, record_id, favorite):
        with self.members._db(write=True) as db:
            owner = self._owner(db, token)
            cursor = db.execute(
                "UPDATE member_kifu SET favorite = ? WHERE member_id = ? AND id = ?",
                (1 if favorite else 0, owner, record_id),
            )
            if cursor.rowcount <= 0:
                raise MemberError(404, "棋譜が見つかりません")
            if favorite:
                self.members._record_achievements(db, owner, ["favorite_kifu"])
            row = db.execute(
                "SELECT * FROM member_kifu WHERE member_id = ? AND id = ?",
                (owner, record_id),
            ).fetchone()
            return self._record(row)

    def delete_many(self, token, record_ids):
        """Delete an owner-scoped selection atomically, while preserving favorites."""
        unique_ids = list(dict.fromkeys(str(record_id) for record_id in record_ids))
        if not unique_ids:
            raise MemberError(400, "削除する棋譜を選択してください。")
        with self.members._db(write=True) as db:
            owner = self._owner(db, token)
            placeholders = ",".join("?" for _ in unique_ids)
            rows = db.execute(
                f"SELECT id, favorite FROM member_kifu WHERE member_id = ? AND id IN ({placeholders})",
                (owner, *unique_ids),
            ).fetchall()
            if len(rows) != len(unique_ids):
                raise MemberError(404, "棋譜が見つかりません")
            if any(row["favorite"] for row in rows):
                raise MemberError(409, "お気に入りの棋譜は削除できません。先にお気に入りを解除してください。")
            db.execute(
                f"DELETE FROM member_kifu WHERE member_id = ? AND id IN ({placeholders})",
                (owner, *unique_ids),
            )
            return len(unique_ids)
