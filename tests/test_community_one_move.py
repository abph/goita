from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.community_one_move import QUESTIONS, create_one_move_router


ORIGIN = {"X-Goita-Member": "1", "Origin": "https://testserver"}


def test_four_fixed_questions_have_only_the_decision_board():
    assert list(QUESTIONS) == ["ai2-42-3", "ai2-43-2", "ai2-23-1", "ai2-34-3"]
    for question in QUESTIONS.values():
        assert set(question) == {
            "id", "title", "turn", "dealer", "mode", "target", "hands", "board", "covered", "history", "choices",
        }
        assert set(question["hands"]) == set("ABCD")
        assert set(question["board"]) == set("ABCD")
        assert set(question["title"]) == {"ja", "en", "zh"}
        assert len(question["choices"]) == len({choice["id"] for choice in question["choices"]})
        assert all(block is None for _, kind, block, _ in question["history"] if kind == "attack_after_block")
        assert set(question["covered"]) == set("ABCD")
        for seat, covered in question["covered"].items():
            assert set(covered) == {
                str(index) for index, piece in enumerate(question["board"][seat]["receive"]) if piece is None
            }
            assert set(covered.values()) <= set("123456789")
        assert sum(len(hand) for hand in question["hands"].values()) == 32 - sum(
            len(row["receive"]) + len(row["attack"]) for row in question["board"].values()
        )
    assert {"pass-pass", "2-9"} <= {choice["id"] for choice in QUESTIONS["ai2-34-3"]["choices"]}
    client = TestClient(app_module.app, base_url="https://testserver", headers=ORIGIN)
    public_questions = client.get("/api/one-move").json()["questions"]
    assert len(public_questions) == 4
    for item in public_questions:
        full = QUESTIONS[item["id"]]
        turn = item["turn"]
        assert item["hands"] == {turn: full["hands"][turn]}
        assert item["covered"] == {turn: full["covered"][turn]}
        assert item["board"] == full["board"]
        assert item["history"] == full["history"]
    assert client.get("/admin/api/one-move").status_code == 401


def test_guest_ballot_updates_and_admin_results_are_private(tmp_path):
    def admin(request):
        if request.cookies.get("admin") != "ok":
            raise HTTPException(401)

    def make_app():
        app = FastAPI()
        app.include_router(create_one_move_router(tmp_path, admin))
        return app

    app = make_app()
    first = TestClient(app, base_url="https://testserver", headers=ORIGIN)
    second = TestClient(app, base_url="https://testserver", headers=ORIGIN)
    path = "/api/one-move/ai2-42-3"
    public_path = f"{path}/results"
    hidden_path = f"{path}/hidden-pieces"
    admin_path = "/admin/api/one-move/ai2-42-3"
    assert first.get(public_path).status_code == 403
    assert first.get(hidden_path).status_code == 403
    layout = first.get("/api/one-move")
    assert "HttpOnly" in layout.headers["set-cookie"]
    assert layout.headers["cache-control"] == "no-store"
    assert first.get(public_path).status_code == 403
    assert first.get(hidden_path).status_code == 403
    assert first.post(path, json={"choice": "invalid"}).status_code == 400
    assert first.post(path, json={"choice": "pass-pass", "reason": "a" * 601}).status_code == 422
    assert first.post(path, json={"choice": "pass-pass"}, headers={"Origin": "https://other.example"}).status_code == 403
    assert first.post("/api/one-move/unknown", json={"choice": "pass-pass"}).status_code == 404

    assert first.post(path, json={"choice": "pass-pass", "reason": "  しを残す  "}).json()["answer"]["reason"] == "しを残す"
    assert first.get("/api/one-move").json()["answers"]["ai2-42-3"] == {"choice": "pass-pass", "reason": "しを残す"}
    revealed = first.get(hidden_path)
    assert revealed.status_code == 200
    assert revealed.headers["cache-control"] == "no-store"
    full = QUESTIONS["ai2-42-3"]
    assert revealed.json() == {
        key: {seat: full[key][seat] for seat in "ACD"} for key in ("hands", "covered")
    }
    assert second.get("/api/one-move").json()["answers"] == {}
    assert second.get(public_path).status_code == 403
    assert second.get(hidden_path).status_code == 403
    assert first.get("/api/one-move/ai2-34-3/results").status_code == 403
    assert first.get("/api/one-move/ai2-34-3/hidden-pieces").status_code == 403
    assert second.post(path, json={"choice": "pass-pass"}).status_code == 200
    assert first.get(admin_path).status_code == 401
    assert first.post(path, json={"choice": "1-2", "reason": "先に攻める"}).status_code == 200
    tally = second.get(public_path)
    assert tally.headers["cache-control"] == "no-store"
    assert tally.json() == {"counts": {"1-2": 1, "1-4": 0, "pass-pass": 1}, "total": 2}

    restarted = TestClient(make_app(), base_url="https://testserver", headers=ORIGIN, cookies={"admin": "ok"})
    result = restarted.get(admin_path).json()
    assert result["total"] == 2
    assert result["counts"] == {"1-2": 1, "pass-pass": 1}
    assert len(result["comments"]) == 1
    assert result["comments"][0]["choice"] == "1-2"
    assert result["comments"][0]["reason"] == "先に攻める"
    assert "voter" not in result["comments"][0]
