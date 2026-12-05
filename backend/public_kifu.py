"""Publish only reviewed, name-free copies of completed public-room rounds."""

import json
import secrets
import unicodedata
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import Field, StrictBool

from backend.member_api import MEMBER_COOKIE, MemberInput, PrivateRoute
from goita_ai2.constants import ALL_SEATS, PIECE_KANJI


PIECES = frozenset(PIECE_KANJI.values())
SEAT_INDICES = frozenset(str(index) for index in range(len(ALL_SEATS)))


class Submission(MemberInput):
    title: str = Field(min_length=1, max_length=60)
    description: str = Field(min_length=1, max_length=240)
    confirmed: StrictBool


class Publication(MemberInput):
    privacy_checked: StrictBool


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


def _submission_text(data, payload):
    title, description = data.title.strip(), data.description.strip()
    if not data.confirmed or not title or not description:
        raise HTTPException(400, "タイトルと紹介文を入力し、公開内容を確認してください。")

    def normalized(value):
        return unicodedata.normalize("NFKC", str(value)).casefold().strip()

    names = {normalized(name) for name in (payload.get("player_names") or {}).values()}
    names.difference_update(normalized(f"プレイヤー{seat}") for seat in ALL_SEATS)
    # Short names can be ordinary goita terms, so the operator checks those in context.
    if any(len(name) >= 3 and (name in normalized(title) or name in normalized(description)) for name in names):
        raise HTTPException(400, "タイトルや紹介文から対局者の名前を外してください。")
    return title, description


def _post(row, *, detail=False, status=False):
    post = {key: row[key] for key in ("id", "title", "description")}
    if detail:
        post["payload"] = json.loads(row["payload_json"])
    if status:
        post["status"] = "published" if row["published_at"] is not None else "pending"
    return post


def create_public_kifu_router(library, require_admin):
    router = APIRouter()
    private = APIRouter(route_class=PrivateRoute)
    members = library.members

    def token(request):
        return request.cookies.get(MEMBER_COOKIE, "")

    def page(where, args, sort, limit, offset, *, status=False):
        with members._db() as db:
            rows = db.execute(f"""SELECT id, title, description, published_at FROM public_kifu_posts
                                  WHERE {where} ORDER BY {sort}, id DESC LIMIT ? OFFSET ?""",
                              (*args, limit + 1, offset)).fetchall()
        return {"items": [_post(row, status=status) for row in rows[:limit]], "has_more": len(rows) > limit}

    def get_post(post_id, *, public=False):
        with members._db() as db:
            row = db.execute("""SELECT * FROM public_kifu_posts
                                WHERE id = ? AND (? = 0 OR published_at IS NOT NULL)""", (post_id, public)).fetchone()
        if row is None:
            raise HTTPException(404, "紹介棋譜が見つかりません。", headers={"Cache-Control": "no-store"})
        return _post(row, detail=True, status=not public)

    @router.get("/api/public-kifu")
    def public_list(response: Response, limit: int = Query(3, ge=1, le=24), offset: int = Query(0, ge=0)):
        response.headers["Cache-Control"] = "no-store"
        return page("published_at IS NOT NULL", (), "published_at DESC", limit, offset)

    @router.get("/api/public-kifu/{post_id}")
    def public_detail(post_id: str, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return {"post": get_post(post_id, public=True)}

    @private.post("/api/member/kifu/{record_id}/showcase-preview")
    def preview(record_id: str, request: Request):
        return {"payload": public_board(library.access(token(request), record_id)["payload"])}

    @private.post("/api/member/kifu/{record_id}/showcase")
    def submit(record_id: str, data: Submission, request: Request):
        session = token(request)
        payload = library.access(session, record_id)["payload"]
        board = public_board(payload)
        title, description = _submission_text(data, payload)
        encoded = json.dumps(board, ensure_ascii=False, separators=(",", ":"))
        post_id = secrets.token_hex(12)
        with members._db(write=True) as db:
            owner = library._owner(db, session)
            created = db.execute("""INSERT INTO public_kifu_posts(id, member_id, title, description, payload_json, created_at)
                                    VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(member_id, payload_json) DO NOTHING""",
                                 (post_id, owner, title, description, encoded, members.clock())).rowcount
        if not created:
            raise HTTPException(409, "この棋譜はすでに掲載を申請しています。")
        return {"id": post_id}

    @private.get("/api/member/showcase")
    def mine(request: Request, limit: int = Query(12, ge=1, le=24), offset: int = Query(0, ge=0)):
        owner = members.authenticate(token(request))["member_id"]
        return page("member_id = ?", (owner,), "created_at DESC", limit, offset, status=True)

    @private.delete("/api/member/showcase/{post_id}")
    def withdraw(post_id: str, request: Request):
        with members._db(write=True) as db:
            owner = library._owner(db, token(request))
            removed = db.execute("DELETE FROM public_kifu_posts WHERE id = ? AND member_id = ?", (post_id, owner)).rowcount
        if not removed:
            raise HTTPException(404, "紹介棋譜が見つかりません。")
        return {"ok": True}

    @private.get("/admin/api/public-kifu")
    def admin_list(request: Request, status: Literal["pending", "published"] = "pending",
                   limit: int = Query(12, ge=1, le=24), offset: int = Query(0, ge=0)):
        require_admin(request)
        if status == "published":
            return page("published_at IS NOT NULL", (), "published_at DESC", limit, offset, status=True)
        return page("published_at IS NULL", (), "created_at ASC", limit, offset, status=True)

    @private.get("/admin/api/public-kifu/{post_id}")
    def admin_detail(post_id: str, request: Request):
        require_admin(request)
        return {"post": get_post(post_id)}

    @private.post("/admin/api/public-kifu/{post_id}/publish")
    def publish(post_id: str, data: Publication, request: Request):
        require_admin(request)
        if not data.privacy_checked:
            raise HTTPException(400, "対局者を特定できる情報がないことを確認してください。")
        with members._db(write=True) as db:
            updated = db.execute("UPDATE public_kifu_posts SET published_at = ? WHERE id = ? AND published_at IS NULL",
                                 (members.clock(), post_id)).rowcount
        if not updated:
            raise HTTPException(409, "掲載申請の状態が変わりました。一覧を更新してください。")
        return {"ok": True}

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
