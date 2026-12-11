"""Let players publish a projected copy of a completed public-room round."""

import json
import re
import secrets
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import Field, StrictBool

from backend.member_api import MEMBER_COOKIE, MemberInput, PrivateRoute, require_member_origin
from backend.member_store import MemberError
from goita_ai2.constants import ALL_SEATS, PIECE_KANJI


PIECES = frozenset(PIECE_KANJI.values())
SEAT_INDICES = frozenset(str(index) for index in range(len(ALL_SEATS)))
PUBLIC_HIGHLIGHTS = {
    "turnaround": "逆転勝ち",
    "teamwork": "相方との連携",
    "high_score": "高得点の上がり",
    "attack": "攻め方が面白い局",
    "decision": "判断に迷った局",
}


class Publication(MemberInput):
    highlight: str | None = Field(default=None, min_length=1, max_length=24)
    highlight_text: str | None = Field(default=None, max_length=80)
    highlight_piece: str | None = Field(default=None, pattern=r"^[ABCD]:(attack|receive):[1-4]$")
    description: str = Field(default="", max_length=300)
    anonymous: StrictBool = True
    author_name: str = Field(default="", max_length=9)
    confirmed: StrictBool


class RoundTarget(MemberInput):
    game_id: str = Field(min_length=1, max_length=100)
    client_id: str = Field(min_length=1, max_length=100)
    round_id: str = Field(min_length=1, max_length=64)


class RoundPublication(RoundTarget, Publication):
    pass


class LikeInput(MemberInput):
    liked: StrictBool


def public_board(payload):
    if payload.get("public_showcase_eligible") is not True:
        raise HTTPException(403, "公開部屋で自分が対局し、終局後に保存した棋譜を紹介できます。")
    dealer, winner = payload.get("dealer"), payload.get("winner")
    score = payload.get("gained_score")
    hands, moves = payload.get("hand"), payload.get("moves")
    if (dealer not in ALL_SEATS or winner not in ALL_SEATS or type(score) is not int
            or not 0 < score <= 100 or not isinstance(hands, dict)
            or not isinstance(moves, list) or not 1 <= len(moves) <= 128):
        raise HTTPException(400, "公開用の棋譜を作成できませんでした。")

    public_hands = {}
    for index in range(len(ALL_SEATS)):
        key = f"p{index}"
        hand = hands.get(key)
        if not isinstance(hand, str) or len(hand) != 8 or not set(hand) <= PIECES:
            raise HTTPException(400, "公開用の棋譜を作成できませんでした。")
        public_hands[key] = "".join(sorted(hand))

    public_moves = []
    for row in moves:
        if not isinstance(row, list) or len(row) < 3 or not all(isinstance(value, str) for value in row[:3]):
            raise HTTPException(400, "公開用の棋譜を作成できませんでした。")
        seat, receive, attack = row[:3]
        if seat not in SEAT_INDICES or receive not in PIECES | {"", "パス"} or attack not in PIECES | {""}:
            raise HTTPException(400, "公開用の棋譜を作成できませんでした。")
        public_moves.append([seat, receive, attack])

    return {
        "anonymous": True,
        "dealer": dealer,
        "winner": winner,
        "gained_score": score,
        "score_before": {"AC": 0, "BD": 0},
        "score_after": {"AC": score if winner in ("A", "C") else 0, "BD": score if winner in ("B", "D") else 0},
        "hand": public_hands,
        "moves": public_moves,
    }


def _publication_title(data):
    if data.highlight_text is not None:
        title = " ".join(data.highlight_text.split())
        if not data.confirmed or data.highlight is not None or not title or any(ord(c) < 32 for c in title):
            raise HTTPException(400, "見どころを入力し、公開内容を確認してください。")
        return title
    if not data.confirmed or data.highlight not in PUBLIC_HIGHLIGHTS:
        raise HTTPException(400, "見どころを選び、公開内容を確認してください。")
    return PUBLIC_HIGHLIGHTS[data.highlight]


def _check_piece(board, piece):
    if piece is None:
        return
    seat, kind, ordinal = piece.split(":")
    seat_id = str("ABCD".index(seat))
    column = 2 if kind == "attack" else 1
    # A receive and its attack may occupy separate rows. Count only played pieces.
    played = sum(row[0] == seat_id and row[column] in PIECES for row in board["moves"])
    if int(ordinal) > played:
        raise HTTPException(400, "盤面に出た駒を選んでください。")


def _author_name(data):
    # A display name is opt-in. Do not fall back to an account ID or a name from the record.
    name = data.author_name.strip()
    if (data.anonymous or not name or re.fullmatch(r"ゲスト(?:[0-9]{3})?|プレイヤー[ABCD]", name)
            or not name.isprintable()):
        return None
    return name


def _public_table(payload):
    # Only immutable seat information is added to new saves. Legacy records may have my_seat only.
    ai_seats = [seat for seat in "ABCD" if seat in (payload.get("ai_seats") or [])]
    bottom = payload.get("showcase_seat", payload.get("my_seat"))
    if bottom not in ALL_SEATS or bottom in ai_seats:
        bottom = None
    return {"bottom": bottom, "ai_seats": ai_seats} if bottom or ai_seats else None


def _preview(board, table=None):
    if table:
        board = dict(board, public_table=table)
    return {"payload": board, "highlights": PUBLIC_HIGHLIGHTS}


def _post(row, *, detail=False, status=False):
    post = {key: row[key] for key in ("id", "title", "description", "like_count")}
    if row["author_name"]:
        post["author_name"] = row["author_name"]
    if detail:
        post["payload"] = json.loads(row["payload_json"])
        if row["public_table_json"]:
            post["payload"]["public_table"] = json.loads(row["public_table_json"])
        if row["highlight_piece"]:
            post["payload"]["highlight_piece"] = row["highlight_piece"]
    if status:
        post["status"] = "published" if row["published_at"] is not None else "pending"
    return post


def create_public_kifu_router(library, require_admin, *, round_snapshot=None):
    router = APIRouter()
    private = APIRouter(route_class=PrivateRoute)
    members = library.members
    like_count = "(SELECT COUNT(*) FROM public_kifu_likes WHERE post_id = public_kifu_posts.id) AS like_count"

    def token(request):
        return request.cookies.get(MEMBER_COOKIE, "")

    def page(where, args, sort, limit, offset, *, status=False):
        with members._db() as db:
            rows = db.execute(f"""SELECT id, title, description, author_name, published_at, {like_count} FROM public_kifu_posts
                                  WHERE {where} ORDER BY {sort}, id DESC LIMIT ? OFFSET ?""",
                              (*args, limit + 1, offset)).fetchall()
        return {"items": [_post(row, status=status) for row in rows[:limit]], "has_more": len(rows) > limit}

    def get_post(post_id, *, public=False, session=""):
        with members._db() as db:
            member_id = ""
            if public and session:
                try:
                    member_id = library._owner(db, session)
                except MemberError:
                    pass
            row = db.execute(f"""SELECT public_kifu_posts.*, {like_count},
                                 EXISTS(SELECT 1 FROM public_kifu_likes
                                        WHERE post_id = public_kifu_posts.id AND member_id = ?) AS liked
                                 FROM public_kifu_posts WHERE id = ? AND (? = 0 OR published_at IS NOT NULL)""",
                             (member_id, post_id, public)).fetchone()
        if row is None:
            raise HTTPException(404, "紹介棋譜が見つかりません。", headers={"Cache-Control": "no-store"})
        post = _post(row, detail=True, status=not public)
        if public:
            post.update(can_like=bool(member_id), liked=bool(row["liked"]))
        return post

    @router.get("/api/public-kifu")
    def public_list(response: Response, limit: int = Query(3, ge=1, le=24), offset: int = Query(0, ge=0)):
        response.headers["Cache-Control"] = "no-store"
        return page("published_at IS NOT NULL", (), "published_at DESC", limit, offset)

    @router.get("/api/public-kifu/{post_id}")
    def public_detail(post_id: str, request: Request, response: Response):
        response.headers["Cache-Control"] = "no-store"
        session = ""
        try:
            require_member_origin(request)
            session = token(request)
        except HTTPException:
            pass  # A public viewer can still read the aggregate count.
        return {"post": get_post(post_id, public=True, session=session)}

    @private.post("/api/member/kifu/{record_id}/showcase-preview")
    def preview(record_id: str, request: Request):
        payload = library.access(token(request), record_id)["payload"]
        return _preview(public_board(payload), _public_table(payload))

    def publish(session, payload, data):
        board = public_board(payload)
        title = _publication_title(data)
        _check_piece(board, data.highlight_piece)
        # Keep annotations separate so changing them cannot bypass duplicate detection.
        encoded = json.dumps(board, ensure_ascii=False, separators=(",", ":"))
        table = _public_table(payload)
        table_json = json.dumps(table) if table else None
        author = _author_name(data)
        with members._db(write=True) as db:
            owner = library._owner(db, session)
            prior = db.execute("SELECT id, published_at FROM public_kifu_posts WHERE member_id = ? AND payload_json = ?",
                               (owner, encoded)).fetchone()
            now = members.clock()
            if prior is None:
                post_id = secrets.token_hex(12)
                db.execute("""INSERT INTO public_kifu_posts
                              (id, member_id, title, description, highlight_piece, author_name,
                               public_table_json, payload_json, created_at, published_at)
                              VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                           (post_id, owner, title, data.description.strip(), data.highlight_piece,
                            author, table_json, encoded, now, now))
            elif prior["published_at"] is not None:
                raise HTTPException(409, "この棋譜はすでに公開しています。")
            else:
                post_id = prior["id"]
                db.execute("""UPDATE public_kifu_posts SET title = ?, description = ?, highlight_piece = ?,
                              author_name = ?, public_table_json = ?, published_at = ? WHERE id = ?""",
                           (title, data.description.strip(), data.highlight_piece, author, table_json, now, post_id))
        return {"id": post_id}

    @private.post("/api/member/kifu/{record_id}/showcase")
    def submit(record_id: str, data: Publication, request: Request):
        session = token(request)
        return publish(session, library.access(session, record_id)["payload"], data)

    if round_snapshot is not None:
        def current_public_round(request, data):
            session = token(request)
            if not members.can_save_kifu(members.authenticate(session)):
                raise MemberError(403, "棋譜の公開には有効な会員権限が必要です。")
            return round_snapshot(request, data.game_id, data.round_id, data.client_id)

        @private.post("/api/member/showcase/round/preview")
        def preview_round(data: RoundTarget, request: Request):
            payload = current_public_round(request, data)
            return _preview(public_board(payload), _public_table(payload))

        @private.post("/api/member/showcase/round")
        def submit_round(data: RoundPublication, request: Request):
            return publish(token(request), current_public_round(request, data), data)

    @private.get("/api/member/showcase")
    def mine(request: Request, limit: int = Query(12, ge=1, le=24), offset: int = Query(0, ge=0)):
        owner = members.authenticate(token(request))["member_id"]
        return page("member_id = ?", (owner,), "created_at DESC", limit, offset, status=True)

    @private.get("/api/member/showcase/{post_id}/preview")
    def preview_draft(post_id: str, request: Request):
        with members._db() as db:
            owner = library._owner(db, token(request))
            draft = db.execute("""SELECT payload_json, public_table_json FROM public_kifu_posts
                                  WHERE id = ? AND member_id = ? AND published_at IS NULL""", (post_id, owner)).fetchone()
        if draft is None:
            raise HTTPException(404, "紹介棋譜が見つかりません。")
        return _preview(json.loads(draft["payload_json"]), json.loads(draft["public_table_json"] or "null"))

    @private.post("/api/member/showcase/{post_id}/publish")
    def publish_draft(post_id: str, data: Publication, request: Request):
        title = _publication_title(data)
        with members._db(write=True) as db:
            owner = library._owner(db, token(request))
            draft = db.execute("""SELECT payload_json FROM public_kifu_posts
                                  WHERE id = ? AND member_id = ? AND published_at IS NULL""",
                               (post_id, owner)).fetchone()
            if draft is None:
                raise HTTPException(404, "紹介棋譜が見つかりません。")
            _check_piece(json.loads(draft["payload_json"]), data.highlight_piece)
            updated = db.execute("""UPDATE public_kifu_posts SET title = ?, description = ?, highlight_piece = ?,
                                    author_name = ?, published_at = ?
                                    WHERE id = ? AND member_id = ? AND published_at IS NULL""",
                                 (title, data.description.strip(), data.highlight_piece, _author_name(data),
                                  members.clock(), post_id, owner)).rowcount
        if not updated:
            raise HTTPException(404, "紹介棋譜が見つかりません。")
        return {"id": post_id}

    @private.delete("/api/member/showcase/{post_id}")
    def withdraw(post_id: str, request: Request):
        with members._db(write=True) as db:
            owner = library._owner(db, token(request))
            removed = db.execute("DELETE FROM public_kifu_posts WHERE id = ? AND member_id = ?", (post_id, owner)).rowcount
        if not removed:
            raise HTTPException(404, "紹介棋譜が見つかりません。")
        return {"ok": True}

    @private.put("/api/member/showcase/{post_id}/like")
    def set_like(post_id: str, data: LikeInput, request: Request):
        with members._db(write=True) as db:
            owner = library._owner(db, token(request))
            if not db.execute("SELECT 1 FROM public_kifu_posts WHERE id = ? AND published_at IS NOT NULL",
                              (post_id,)).fetchone():
                raise HTTPException(404, "紹介棋譜が見つかりません。")
            if data.liked:
                db.execute("""INSERT INTO public_kifu_likes(post_id, member_id) VALUES (?, ?)
                              ON CONFLICT(post_id, member_id) DO NOTHING""", (post_id, owner))
            else:
                db.execute("DELETE FROM public_kifu_likes WHERE post_id = ? AND member_id = ?", (post_id, owner))
            count = db.execute("SELECT COUNT(*) FROM public_kifu_likes WHERE post_id = ?", (post_id,)).fetchone()[0]
        return {"liked": data.liked, "like_count": count}

    @private.get("/admin/api/public-kifu")
    def admin_list(request: Request, status: Literal["pending", "published"] = "published",
                   limit: int = Query(12, ge=1, le=24), offset: int = Query(0, ge=0)):
        require_admin(request)
        if status == "published":
            return page("published_at IS NOT NULL", (), "published_at DESC", limit, offset, status=True)
        return page("published_at IS NULL", (), "created_at ASC", limit, offset, status=True)

    @private.get("/admin/api/public-kifu/{post_id}")
    def admin_detail(post_id: str, request: Request):
        require_admin(request)
        return {"post": get_post(post_id)}

    @private.delete("/admin/api/public-kifu/{post_id}")
    def remove(post_id: str, request: Request):
        require_admin(request)
        with members._db(write=True) as db:
            removed = db.execute("DELETE FROM public_kifu_posts WHERE id = ?", (post_id,)).rowcount
        if not removed:
            raise HTTPException(404, "紹介棋譜が見つかりません。")
        return {"ok": True}

    router.include_router(private)
    return router
