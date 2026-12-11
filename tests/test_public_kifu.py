import asyncio
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi import FastAPI
from starlette.datastructures import URL

from backend import app as game_app
from backend.kifu_import import parse_kifu_rounds
from backend.member_api import MEMBER_COOKIE
from backend.member_kifu import MemberKifuStore
from backend.member_kifu_api import create_member_kifu_router
from backend.member_kifu_auto import save_connected_round
from backend.member_store import MemberStore
from backend.public_kifu import create_public_kifu_router


HEADERS = {"X-Goita-Member": "1", "Origin": "https://testserver"}
FIXTURE = Path(__file__).parent / "fixtures" / "external_match.yaml"


def test_old_public_records_keep_their_description_without_a_selected_piece(tmp_path):
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE public_kifu_posts (
            id TEXT PRIMARY KEY, member_id TEXT, title TEXT, description TEXT,
            payload_json TEXT, created_at REAL, published_at REAL, UNIQUE(member_id, payload_json))""")
        db.execute("INSERT INTO public_kifu_posts VALUES ('old','player','題','以前の説明','{}',1,2)")
    db.close()
    for _ in range(2):
        with MemberStore(path)._db() as db:
            old = db.execute("SELECT * FROM public_kifu_posts WHERE id = 'old'").fetchone()
            assert old["description"] == "以前の説明" and old["highlight_piece"] is None
            assert old["author_name"] is None and old["public_table_json"] is None


def test_only_verified_public_participants_can_publish_and_manage_records(tmp_path, monkeypatch):
    members = MemberStore(tmp_path / "members.sqlite3")
    library = MemberKifuStore(members)
    _, member_token, _ = members.register("publisher", "publication-password")
    _, other_token, _ = members.register("somebody", "somebody-password")
    payload = parse_kifu_rounds(FIXTURE.read_text(encoding="utf-8-sig"), game_app._parse_research_kifu_text)[0]
    payload.update(move_times=[840, 1200], source_room="room-identifier", private_log="PRIVATE", ai_seats=["D"])
    original = dict(payload)
    room_id = game_app.MAIN_GID
    game = {"state": SimpleNamespace(finished=True), "last_completed_kifu": payload,
            "last_completed_kifu_round_id": "completed-round",
            "human_seats": {"A": "browser-member", "B": "replacement", "C": "inactive"},
            "achievement_round_roster": {"A": "browser-member", "B": "original-B", "C": "inactive"},
            "achievement_actors": {"A", "B"}, "ai_seats": ["D"]}
    socket = SimpleNamespace(url=URL("wss://testserver/ws/main"), headers={"origin": "https://testserver"},
                             cookies={MEMBER_COOKIE: member_token})
    monkeypatch.setitem(game_app.GAMES, room_id, game)
    game["last_completed_kifu_public_clients"] = game_app._public_kifu_round_clients(game)
    game["last_completed_kifu_public_seats"] = {"browser-member": "A"}
    assert game["last_completed_kifu_public_clients"] == ("browser-member",)
    monkeypatch.setitem(game_app.manager.client_connections, (room_id, "browser-member"), [socket])
    monkeypatch.setattr(game_app, "LOBBY_ADMIN_PASSWORD", "admin-test-passphrase")
    monkeypatch.setattr(game_app, "MEMBER_PERSISTENT", True)

    app = FastAPI()
    app.include_router(create_member_kifu_router(library, game_app._member_kifu_snapshot, game_app._parse_research_kifu_text))
    app.include_router(create_public_kifu_router(
        library, game_app._require_member_admin, round_snapshot=game_app._public_kifu_round_snapshot,
    ))
    admin_token = game_app._admin_session_token(int(time.time()) + 300)

    async def flow():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="https://testserver", headers=HEADERS) as client:
            member = {"Cookie": f"{MEMBER_COOKIE}={member_token}"}
            other = {"Cookie": f"{MEMBER_COOKIE}={other_token}"}
            admin = {"Cookie": f"{game_app.ADMIN_SESSION_COOKIE}={admin_token}"}
            save_url = "/api/member/kifu/save"
            url = "/api/public-kifu"
            admin_url = "/admin/api/public-kifu"
            post_data = {"highlight": "teamwork", "confirmed": True}
            live_url = "/api/member/showcase/round"
            round_target = {"game_id": room_id, "round_id": "completed-round", "client_id": "browser-member"}

            viewer = (await client.post(save_url, headers=other, json={"game_id": room_id, "client_id": "browser-member"})).json()["record"]
            assert viewer["payload"]["public_showcase_eligible"] is False
            assert (await client.post(f"/api/member/kifu/{viewer['id']}/showcase", headers=other, json=post_data)).status_code == 403

            saved = (await client.post(save_url, headers=member, json={
                "game_id": room_id, "client_id": "browser-member", "my_seat": "C"})).json()["record"]
            assert saved["payload"]["public_showcase_eligible"] is True
            imported = (await client.post("/api/member/kifu/import", headers=member,
                                          json={"kifu_text": FIXTURE.read_text(encoding="utf-8-sig")})).json()["record"]
            assert (await client.post(f"/api/member/kifu/{imported['id']}/showcase", headers=member, json=post_data)).status_code == 403

            request = f"/api/member/kifu/{saved['id']}/showcase"
            assert (await client.post(request, json=post_data)).status_code == 401
            assert (await client.post(request, headers=other, json=post_data)).status_code == 404
            assert (await client.post(request, headers={**member, "Origin": "https://other.example"}, json=post_data)).status_code == 403
            assert (await client.post(request, headers=member, json=dict(post_data, confirmed=False))).status_code == 400
            assert (await client.post(request, headers=member, json=dict(post_data, highlight="PRIVATE"))).status_code == 400
            assert (await client.post(request, headers=member, json=dict(post_data, title="PRIVATE"))).status_code == 422
            draft_preview = (await client.post(f"{request}-preview", headers=member, json={})).json()
            preview = draft_preview["payload"]
            assert draft_preview["highlights"]["teamwork"] == "相方との連携"
            assert preview["public_table"] == {"bottom": "A", "ai_seats": ["D"]}
            assert (await client.post(request, headers=member, json=dict(post_data, public_table={}))).status_code == 422
            posted = await client.post(request, headers=member, json=dict(post_data, author_name="非公開の名前"))
            assert posted.status_code == 200, posted.text
            post_id = posted.json()["id"]
            assert (await client.post(request, headers=member, json=post_data)).status_code == 409
            assert (await client.post(request, headers=member, json=dict(
                post_data, highlight_piece="B:receive:1", description="同じ棋譜の別の駒"))).status_code == 409
            assert (await client.get(admin_url, headers=member)).status_code == 401
            assert (await client.get(admin_url, headers=admin)).json()["items"][0]["status"] == "published"
            assert (await client.post(f"{admin_url}/{post_id}/publish", headers=admin, json={"privacy_checked": True})).status_code == 404

            entry = (await client.get(url)).json()["items"][0]
            assert set(entry) == {"id", "title", "description", "like_count"}
            assert entry["title"] == "相方との連携" and entry["description"] == ""
            assert entry["like_count"] == 0
            public = (await client.get(f"{url}/{post_id}")).json()["post"]
            assert public["payload"] == preview
            assert set(preview) == {"anonymous", "dealer", "winner", "gained_score", "score_before", "score_after", "hand", "moves", "public_table"}
            assert preview["score_before"] == {"AC": 0, "BD": 0}
            assert (await client.post(f"{live_url}/preview", json=round_target)).status_code == 401
            assert (await client.post(f"{live_url}/preview", headers=other, json=round_target)).status_code == 403
            assert (await client.post(f"{live_url}/preview", headers=member,
                                      json=dict(round_target, round_id="different-round"))).status_code == 409
            direct_preview = await client.post(f"{live_url}/preview", headers=member, json=round_target)
            assert direct_preview.status_code == 200
            assert direct_preview.json()["payload"] == preview
            assert (await client.post(live_url, headers=member,
                                      json=dict(round_target, **post_data))).status_code == 409
            text = json.dumps(public, ensure_ascii=False)
            for secret in ("publisher", "room-identifier", "PRIVATE", saved["id"], payload["player_names"]["B"], "move_times", "非公開の名前"):
                assert secret not in text

            like_url = f"/api/member/showcase/{post_id}/like"
            add_like = {"liked": True}
            assert (await client.put(like_url, json=add_like)).status_code == 401
            assert (await client.put(like_url, headers={**other, "Origin": "https://other.example"}, json=add_like)).status_code == 403
            assert (await client.put(like_url, headers=other, json={"liked": "true"})).status_code == 422
            retries = await asyncio.gather(*(client.put(like_url, headers=other, json=add_like) for _ in range(2)))
            assert [result.json() for result in retries] == [{"liked": True, "like_count": 1}] * 2
            assert (await client.put(like_url, headers=member, json=add_like)).json() == {"liked": True, "like_count": 2}
            assert (await client.get(url)).json()["items"][0]["like_count"] == 2
            guest_post = (await client.get(f"{url}/{post_id}")).json()["post"]
            assert guest_post["like_count"] == 2 and not guest_post["can_like"] and not guest_post["liked"]
            assert "somebody" not in json.dumps(guest_post)
            mine = (await client.get(f"{url}/{post_id}", headers=other)).json()["post"]
            assert mine["can_like"] and mine["liked"]
            cross_site = (await client.get(f"{url}/{post_id}", headers={**other, "Origin": "https://other.example"})).json()["post"]
            assert cross_site["like_count"] == 2 and not cross_site["can_like"] and not cross_site["liked"]
            for _ in range(2):
                assert (await client.put(like_url, headers=other, json={"liked": False})).json() == {"liked": False, "like_count": 1}
            assert not (await client.get(f"{url}/{post_id}", headers=other)).json()["post"]["liked"]

            assert (await client.delete(f"/api/member/showcase/{post_id}", headers=other)).status_code == 404
            # A pre-upgrade submission stays private and can be published by its
            # owner with a preset even after the private original is deleted.
            with members._db(write=True) as db:
                db.execute("""UPDATE public_kifu_posts SET published_at = NULL,
                              title = '旧タイトル', description = '旧紹介文' WHERE id = ?""", (post_id,))
            assert (await client.post(f"/api/member/kifu/{saved['id']}/delete", headers=member)).status_code == 200
            assert (await client.get(url)).json()["items"] == []
            assert (await client.get(f"{url}/{post_id}")).status_code == 404
            assert (await client.put(like_url, headers=other, json=add_like)).status_code == 404
            assert (await client.get("/api/member/showcase", headers=member)).json()["items"][0]["status"] == "pending"
            draft_url = f"/api/member/showcase/{post_id}"
            assert (await client.get(f"{draft_url}/preview", headers=other)).status_code == 404
            assert (await client.get(f"{draft_url}/preview", headers=member)).json()["payload"] == preview
            assert (await client.post(f"{draft_url}/publish", headers=other, json=post_data)).status_code == 404
            assert (await client.post(f"{draft_url}/publish", headers=member,
                                      json=dict(post_data, highlight_piece="C:attack:1"))).status_code == 400
            assert (await client.post(f"{draft_url}/publish", headers=member, json=post_data)).status_code == 200
            published = (await client.get(f"{url}/{post_id}")).json()["post"]
            assert published["title"] == "相方との連携" and published["description"] == ""
            assert (await client.delete(f"/api/member/showcase/{post_id}", headers=member)).status_code == 200
            next_game = dict(game, state=SimpleNamespace(finished=False), member_kifu_round_id="next-round")
            game_app._preserve_match_progress(next_game, game)
            monkeypatch.setitem(game_app.GAMES, room_id, next_game)
            assert (await client.post(live_url, headers=member,
                                      json=dict(round_target, **{**post_data, "confirmed": False}))).status_code == 400
            records_before = library.list(member_token)
            custom = dict(round_target, highlight_text="  終盤に相方へつないだ一手  ", confirmed=True)
            assert (await client.post(live_url, headers=member,
                                      json=dict(custom, highlight_text="  "))).status_code == 400
            for invalid in ({"highlight_piece": "A:attack:0"}, {"highlight_piece": ["A:attack:1", "A:attack:2"]},
                            {"highlight_piece": "B:pass:1"}, {"description": "し" * 301}):
                assert (await client.post(live_url, headers=member, json={**custom, **invalid})).status_code == 422
            assert (await client.post(live_url, headers=member,
                                      json=dict(custom, highlight_piece="A:attack:4"))).status_code == 400
            custom.update(highlight_piece="A:attack:3", description="  攻めの飛に注目。\nここが決め手です。  ",
                          anonymous=False, author_name="  こさか ")
            direct_post = await client.post(live_url, headers=member, json=custom)
            assert direct_post.status_code == 200
            direct_id = direct_post.json()["id"]
            direct_record = (await client.get(f"{url}/{direct_id}")).json()["post"]
            assert direct_record["payload"] == dict(preview, highlight_piece="A:attack:3")
            assert direct_record["description"] == "攻めの飛に注目。\nここが決め手です。"
            assert (await client.get(url)).json()["items"][0]["description"] == direct_record["description"]
            assert direct_record["title"] == "終盤に相方へつないだ一手"
            assert direct_record["author_name"] == "こさか"
            assert (await client.get(url)).json()["items"][0]["author_name"] == "こさか"
            assert "publisher" not in json.dumps(direct_record)
            assert library.list(member_token) == records_before
            assert (await client.delete(f"/api/member/showcase/{direct_id}", headers=member)).status_code == 200
            monkeypatch.setitem(game_app.GAMES, room_id, game)
            assert (await client.get(f"{url}/{post_id}")).status_code == 404
            assert (await client.put(like_url, headers=member, json=add_like)).status_code == 404
            with members._db() as db:
                assert not db.execute("SELECT 1 FROM public_kifu_likes WHERE post_id = ?", (post_id,)).fetchone()
            assert (await client.get(url)).json()["items"] == []

            stored = (await client.post(save_url, headers=member, json={"game_id": room_id, "client_id": "browser-member"})).json()["record"]
            new_post = await client.post(f"/api/member/kifu/{stored['id']}/showcase", headers=member,
                                         json=dict(post_data, highlight_piece="B:receive:1", anonymous=False, author_name="ゲスト123"))
            assert new_post.status_code == 200
            published_url = f"{admin_url}/{new_post.json()['id']}"
            assert "author_name" not in (await client.get(url)).json()["items"][0]
            assert (await client.get(published_url, headers=admin)).json()["post"]["payload"]["highlight_piece"] == "B:receive:1"
            assert (await client.delete(published_url, headers=member)).status_code == 401
            assert (await client.delete(published_url, headers=admin)).status_code == 200
            assert (await client.get(url)).json()["items"] == []

    asyncio.run(flow())
    assert payload == original
    members.kifu_auto_save(member_token, True)
    events = save_connected_round(library, game, {"browser-member": [socket]})
    assert events[0][1]["status"] == "saved"
    auto = next(record for record in library.list(member_token) if not record["title"])
    assert library.access(member_token, auto["id"])["payload"]["public_showcase_eligible"] is True
    assert library.access(member_token, auto["id"])["payload"]["showcase_seat"] == "A"

    game["password"] = "test-room-password"
    assert game_app._public_kifu_round_clients(game) == ()
