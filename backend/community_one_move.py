"""Collect anonymous answers to the fixed community Goita positions."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import re
import sqlite3
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from backend.member_api import require_member_origin

QUESTIONS = {
    item["id"]: item
    for item in json.loads(Path(__file__).with_name("community_one_move_positions.json").read_text(encoding="utf-8"))
}
VOTER_COOKIE = "goita_one_move_voter"
VOTER_KEY = re.compile(r"[0-9a-f]{32}")


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    choice: str = Field(min_length=1, max_length=32)
    reason: str = Field(default="", max_length=600)


class OneMoveStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("""
                CREATE TABLE IF NOT EXISTS community_one_move_answers (
                    question TEXT NOT NULL, voter TEXT NOT NULL, choice TEXT NOT NULL,
                    reason TEXT NOT NULL, answered_at TEXT NOT NULL,
                    PRIMARY KEY (question, voter)
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS community_one_move_answers_recent
                ON community_one_move_answers(question, answered_at DESC)
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS community_one_move_answers_voter
                ON community_one_move_answers(voter)
            """)
            yield db

    def own_answers(self, voter: str):
        if not self.path.exists():
            return {}
        with self.connect() as db:
            rows = db.execute(
                "SELECT question, choice, reason FROM community_one_move_answers WHERE voter = ?",
                (voter,),
            ).fetchall()
        return {row["question"]: {"choice": row["choice"], "reason": row["reason"]} for row in rows}

    def save(self, question: str, voter: str, answer: Answer):
        reason = answer.reason.strip()
        with self.connect() as db:
            db.execute("""
                INSERT INTO community_one_move_answers(question, voter, choice, reason, answered_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(question, voter) DO UPDATE SET
                    choice = excluded.choice, reason = excluded.reason, answered_at = excluded.answered_at
            """, (question, voter, answer.choice, reason, datetime.now(timezone.utc).isoformat()))
        return {"choice": answer.choice, "reason": reason}

    @staticmethod
    def _counts(db, question: str):
        return {
            row["choice"]: row["votes"]
            for row in db.execute("""
                SELECT choice, COUNT(*) AS votes FROM community_one_move_answers
                WHERE question = ? GROUP BY choice
            """, (question,))
        }

    @staticmethod
    def _has_answer(db, question: str, voter: str):
        return db.execute("""
            SELECT 1 FROM community_one_move_answers WHERE question = ? AND voter = ?
        """, (question, voter)).fetchone() is not None

    def has_answer(self, question: str, voter: str):
        if not self.path.exists():
            return False
        with self.connect() as db:
            return self._has_answer(db, question, voter)

    def answered_counts(self, question: str, voter: str):
        if not self.path.exists():
            return None
        with self.connect() as db:
            if self._has_answer(db, question, voter):
                return self._counts(db, question)
        return None

    def results(self, question: str, offset: int, limit: int):
        with self.connect() as db:
            counts = self._counts(db, question)
            rows = db.execute("""
                SELECT choice, reason, answered_at FROM community_one_move_answers
                WHERE question = ? AND reason <> ''
                ORDER BY answered_at DESC, rowid DESC LIMIT ? OFFSET ?
            """, (question, limit + 1, offset)).fetchall()
        return {"counts": counts, "comments": [dict(row) for row in rows[:limit]],
                "more": len(rows) > limit, "total": sum(counts.values())}


def create_one_move_router(data_dir: Path, require_admin):
    store = OneMoveStore(data_dir / "goita-one-move.sqlite3")
    router = APIRouter()

    def position(question_id: str):
        question = QUESTIONS.get(question_id)
        if question is None:
            raise HTTPException(404, "この局面が見つかりません。")
        return question

    @router.get("/api/one-move")
    def questions(request: Request, response: Response):
        require_member_origin(request)
        response.headers["Cache-Control"] = "no-store"
        voter = request.cookies.get(VOTER_COOKIE, "")
        if not VOTER_KEY.fullmatch(voter):
            voter = uuid4().hex
            response.set_cookie(VOTER_COOKIE, voter, path="/api/one-move", httponly=True,
                                secure=request.url.scheme == "https", samesite="lax", max_age=365 * 86400)
        public_questions = []
        for item in QUESTIONS.values():
            turn = item["turn"]
            public_questions.append({
                **item,
                "hands": {turn: item["hands"][turn]},
                "covered": {turn: item["covered"][turn]},
            })
        return {"questions": public_questions, "answers": store.own_answers(voter)}

    @router.get("/api/one-move/{question_id}/hidden-pieces")
    def hidden_pieces(question_id: str, request: Request, response: Response):
        require_member_origin(request)
        question = position(question_id)
        voter = request.cookies.get(VOTER_COOKIE, "")
        if not VOTER_KEY.fullmatch(voter) or not store.has_answer(question_id, voter):
            raise HTTPException(403, "この問題に回答すると、他のプレイヤーの手駒と伏せ駒を見られます。")
        response.headers["Cache-Control"] = "no-store"
        other_seats = [seat for seat in question["hands"] if seat != question["turn"]]
        return {
            "hands": {seat: question["hands"][seat] for seat in other_seats},
            "covered": {seat: question["covered"][seat] for seat in other_seats},
        }

    @router.post("/api/one-move/{question_id}")
    def answer(question_id: str, data: Answer, request: Request, response: Response):
        require_member_origin(request)
        response.headers["Cache-Control"] = "no-store"
        question = position(question_id)
        if data.choice not in {choice["id"] for choice in question["choices"]}:
            raise HTTPException(400, "この局面で選べる手を指定してください。")
        voter = request.cookies.get(VOTER_COOKIE, "")
        if not VOTER_KEY.fullmatch(voter):
            raise HTTPException(400, "回答を保存するにはCookieを有効にしてください。")
        return {"answer": store.save(question_id, voter, data)}

    @router.get("/api/one-move/{question_id}/results")
    def public_results(question_id: str, request: Request, response: Response):
        require_member_origin(request)
        question = position(question_id)
        voter = request.cookies.get(VOTER_COOKIE, "")
        counts = store.answered_counts(question_id, voter) if VOTER_KEY.fullmatch(voter) else None
        if counts is None:
            raise HTTPException(403, "この問題に回答すると、みんなの回答を見られます。")
        response.headers["Cache-Control"] = "no-store"
        counts = {choice["id"]: counts.get(choice["id"], 0) for choice in question["choices"]}
        return {"counts": counts, "total": sum(counts.values())}

    @router.get("/admin/api/one-move/{question_id}")
    def results(question_id: str, request: Request, response: Response,
                offset: int = Query(default=0, ge=0)):
        require_member_origin(request)
        require_admin(request)
        response.headers["Cache-Control"] = "no-store"
        return store.results(position(question_id)["id"], offset, limit=50)

    @router.get("/admin/api/one-move")
    def admin_questions(request: Request, response: Response):
        require_member_origin(request)
        require_admin(request)
        response.headers["Cache-Control"] = "no-store"
        return {"questions": [{key: value for key, value in item.items() if key != "covered"} for item in QUESTIONS.values()]}

    return router
