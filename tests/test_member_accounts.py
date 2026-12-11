from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import sqlite3

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend.member_api import MEMBER_COOKIE, create_member_router
from backend.member_store import (
    KIFU_REGISTRATION_CHOICE_AT, MemberError, MemberStore, SESSION_SECONDS, TEMP_PASSWORD_SECONDS,
    TEMP_SESSION_SECONDS, hash_password, resolve_member_path, verify_password,
)


PASSWORD = "a different member password 2026"
HEADERS = {"X-Goita-Member": "1", "Origin": "https://testserver"}


@pytest.fixture
def store(tmp_path):
    return MemberStore(tmp_path / "members.sqlite3")


@pytest.fixture
def client(store):
    app = FastAPI()

    def admin(request):
        if request.cookies.get("test_admin") != "authorized":
            raise HTTPException(401, "Admin required")

    app.include_router(create_member_router(store, admin, persistent=True))
    with TestClient(app, base_url="https://testserver", headers=HEADERS) as client:
        yield client


def ready(store, member_id="tester"):
    issued = store.create(member_id)
    _, old_token, _ = store.login(member_id, issued["temporary_password"])
    member, token, _ = store.change_password(old_token, issued["temporary_password"], PASSWORD)
    return member, token


def test_hash_is_salted_and_not_plaintext():
    first = hash_password(PASSWORD)
    second = hash_password(PASSWORD)
    assert first != second and PASSWORD not in first
    assert verify_password(PASSWORD, first)
    assert not verify_password("wrong", first)
    assert not verify_password(PASSWORD, "invalid")


def test_password_change_accepts_eight_but_rejects_seven(client, store):
    issued = store.create("tester")
    client.post("/api/member/login", json={"member_id": "tester", "password": issued["temporary_password"]})
    for invalid in ("1234567", " " * 8):
        response = client.post("/api/member/password", json={
            "current_password": issued["temporary_password"], "new_password": invalid,
        })
        assert response.status_code in (400, 422)
    response = client.post("/api/member/password", json={
        "current_password": issued["temporary_password"], "new_password": "abcd1234",
    })
    assert response.status_code == 200
    assert not response.json()["member"]["must_change_password"]
    assert store.login("tester", "abcd1234")[0]["member_id"] == "tester"


def test_delete_requires_admin_and_revokes_only_target_sessions(client, store):
    _, token = ready(store)
    _, other_token = ready(store, "other")
    client.cookies.set(MEMBER_COOKIE, token)
    assert client.delete("/admin/api/members/tester").status_code == 401
    client.cookies.set("test_admin", "authorized")
    assert client.delete("/admin/api/members/tester", headers={"Origin": "https://evil.example"}).status_code == 403
    response = client.delete("/admin/api/members/tester")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert client.get("/api/member/me").status_code == 401
    assert store.authenticate(other_token)["member_id"] == "other"
    assert [m["member_id"] for m in store.list_members()] == ["other"]
    assert client.delete("/admin/api/members/tester").status_code == 404
    store.create("tester")
    with pytest.raises(MemberError):
        store.authenticate(token)


def test_store_path_precedence(tmp_path):
    fallback = tmp_path / "fallback.sqlite3"
    assert resolve_member_path({}, fallback) == fallback
    assert resolve_member_path({"GOITA_PERSISTENT_DATA_DIR": str(tmp_path)}, fallback) == tmp_path / "goita-members.sqlite3"
    assert resolve_member_path({"GOITA_MEMBER_DB_PATH": str(fallback), "GOITA_PERSISTENT_DATA_DIR": "/var/data"}, tmp_path) == fallback


@pytest.mark.parametrize("member_id", ["a", "UPPER space", "日本語", "../test", "x" * 33, "_tester"])
def test_invalid_id(store, member_id):
    with pytest.raises(MemberError):
        store.create(member_id)


def test_ids_case_insensitive_and_unique(store):
    issued = store.create("Test-User")
    assert issued["member"]["member_id"] == "test-user"
    assert store.login(" TEST-USER ", issued["temporary_password"])[0]["member_id"] == "test-user"
    with pytest.raises(MemberError) as error:
        store.create("test-user")
    assert error.value.status == 409


def test_no_password_or_token_exposed_or_stored_plaintext(store):
    issued = store.create("tester")
    _, token, seconds = store.login("tester", issued["temporary_password"])
    assert seconds == TEMP_SESSION_SECONDS
    public = store.list_members()
    assert "password_hash" not in str(public)
    assert "temporary_password" not in str(public)
    with sqlite3.connect(store.path) as db:
        content = "\n".join(db.iterdump())
    assert issued["temporary_password"] not in content
    assert token not in content
    assert "client_id" not in content and "analytics_id" not in content


def test_first_change_is_mandatory_and_rotates_sessions(store):
    issued = store.create("tester")
    _, first, _ = store.login("tester", issued["temporary_password"])
    _, second, _ = store.login("tester", issued["temporary_password"])
    with pytest.raises(MemberError) as error:
        store.authenticate(first)
    assert error.value.status == 403
    member, new_token, seconds = store.change_password(first, issued["temporary_password"], PASSWORD)
    assert not member["must_change_password"] and seconds == SESSION_SECONDS
    for old in (first, second):
        with pytest.raises(MemberError):
            store.authenticate(old)
    assert store.authenticate(new_token)["member_id"] == "tester"
    with pytest.raises(MemberError):
        store.login("tester", issued["temporary_password"])


@pytest.mark.parametrize("password", ["short", " " * 20, "x" * 129])
def test_password_policy(store, password):
    issued = store.create("tester")
    _, token, _ = store.login("tester", issued["temporary_password"])
    with pytest.raises(MemberError):
        store.change_password(token, issued["temporary_password"], password)


def test_password_change_checks_current_and_difference(store):
    issued = store.create("tester")
    _, token, _ = store.login("tester", issued["temporary_password"])
    with pytest.raises(MemberError):
        store.change_password(token, "wrong", PASSWORD)
    with pytest.raises(MemberError):
        store.change_password(token, issued["temporary_password"], issued["temporary_password"])


def test_logout_and_session_expiration(store):
    _, first = ready(store)
    _, other, _ = store.login("tester", PASSWORD)
    store.logout(first)
    with pytest.raises(MemberError):
        store.authenticate(first)
    assert store.authenticate(other)
    now = store.clock()
    store.clock = lambda: now + SESSION_SECONDS + 1
    with pytest.raises(MemberError):
        store.authenticate(other)


def test_temp_credentials_and_temp_sessions_expire(store):
    issued = store.create("tester")
    now = store.clock()
    _, token, _ = store.login("tester", issued["temporary_password"])
    store.clock = lambda: now + TEMP_SESSION_SECONDS + 1
    with pytest.raises(MemberError):
        store.authenticate(token, allow_temporary=True)
    store.clock = lambda: now + TEMP_PASSWORD_SECONDS + 1
    with pytest.raises(MemberError):
        store.login("tester", issued["temporary_password"])


def test_suspension_and_reset_revoke_all_devices(store):
    _, first = ready(store)
    _, second, _ = store.login("tester", PASSWORD)
    store.update("tester", enabled=False, paid_enabled=True, paid_until=None)
    for token in (first, second):
        with pytest.raises(MemberError):
            store.authenticate(token)
    with pytest.raises(MemberError):
        store.login("tester", PASSWORD)
    store.update("tester", enabled=True, paid_enabled=True, paid_until=None)
    with pytest.raises(MemberError):
        store.authenticate(first)
    _, third, _ = store.login("tester", PASSWORD)
    issued = store.reset_password("tester")
    with pytest.raises(MemberError):
        store.authenticate(third)
    with pytest.raises(MemberError):
        store.login("tester", PASSWORD)
    assert store.login("tester", issued["temporary_password"])[0]["must_change_password"]


def test_paid_expiry_is_japan_end_of_day_and_not_login_suspension(store):
    _, token = ready(store)
    store.clock = lambda: datetime(2026, 9, 4, 14, 59, 59, tzinfo=timezone.utc).timestamp()
    # Make session time independent of the actual execution date.
    _, token, _ = store.login("tester", PASSWORD)
    store.update("tester", enabled=True, paid_enabled=True, paid_until="2026-09-04")
    assert store.authenticate(token, require_paid=True)["paid_active"]
    store.clock = lambda: datetime(2026, 9, 4, 15, 0, 0, tzinfo=timezone.utc).timestamp()
    assert not store.authenticate(token)["paid_active"]
    with pytest.raises(MemberError) as error:
        store.authenticate(token, require_paid=True)
    assert error.value.status == 403
    store.update("tester", enabled=True, paid_enabled=True, paid_until=None)
    assert store.authenticate(token, require_paid=True)
    store.update("tester", enabled=True, paid_enabled=False, paid_until=None)
    with pytest.raises(MemberError):
        store.authenticate(token, require_paid=True)


@pytest.mark.parametrize("expiry", ["2026-02-30", "20260904", "2026-9-4", "9999-01-01"])
def test_invalid_expiry(store, expiry):
    with pytest.raises(MemberError):
        store.create("tester", paid_until=expiry)


def test_login_rate_limit_unknown_and_existing_accounts_survives_restart(store):
    store.create("tester")
    for member_id in ("tester", "unknown"):
        for _ in range(5):
            with pytest.raises(MemberError) as error:
                store.login(member_id, "wrong")
            assert error.value.status == 401
        restarted = MemberStore(store.path)
        with pytest.raises(MemberError) as error:
            restarted.login(member_id, "wrong")
        assert error.value.status == 429
    now = store.clock()
    store.clock = lambda: now + 901
    with pytest.raises(MemberError) as error:
        store.login("tester", "wrong")
    assert error.value.status == 401


def test_global_limit_prevents_many_account_guesses(store):
    for i in range(10):
        store._attempt(f"id{i}")
    with pytest.raises(MemberError) as error:
        store._attempt("another")
    assert error.value.status == 429


def test_rate_limit_is_atomic_across_store_instances(store):
    def attempt(_):
        try:
            MemberStore(store.path)._attempt("same")
            return True
        except MemberError:
            return False
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(attempt, range(10))) == 5


def test_persistence_and_member_isolation(store):
    _, token = ready(store, "first")
    _, other = ready(store, "second")
    restarted = MemberStore(store.path)
    assert restarted.authenticate(token)["member_id"] == "first"
    restarted.reset_password("second")
    assert restarted.authenticate(token)
    with pytest.raises(MemberError):
        restarted.authenticate(other)


def test_full_http_flow_and_cookie_protection(client, store):
    assert client.get("/api/member/session").json()["authenticated"] is False
    assert client.post("/admin/api/members", json={"member_id": "tester"}).status_code == 401
    client.cookies.set("test_admin", "authorized")
    response = client.post("/admin/api/members", json={"member_id": "tester"})
    assert response.status_code == 200
    temporary = response.json()["temporary_password"]
    response = client.post("/api/member/login", json={"member_id": "tester", "password": temporary})
    assert response.status_code == 200
    assert response.json()["member"]["must_change_password"]
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "secure" in cookie and "samesite=strict" in cookie
    assert response.headers["cache-control"] == "no-store"
    assert client.get("/api/member/me").status_code == 403
    response = client.post("/api/member/password", json={"current_password": temporary, "new_password": PASSWORD})
    assert response.status_code == 200 and not response.json()["member"]["must_change_password"]
    assert client.get("/api/member/me").status_code == 200
    client.cookies.delete("test_admin")
    assert client.get("/admin/api/members").status_code == 401
    assert client.post("/admin/api/members/tester/reset-password", json={}).status_code == 401
    assert client.post("/api/member/logout", json={}).status_code == 200
    assert client.get("/api/member/me").status_code == 401


def test_public_registration_creates_free_account_and_logs_in(client, store):
    response = client.post("/api/member/register", json={
        "member_id": "new-player",
        "password": PASSWORD,
        "confirm_password": PASSWORD,
    })
    assert response.status_code == 200, response.text
    member = response.json()["member"]
    assert member["member_id"] == "new-player"
    assert member["registration_source"] == "self"
    assert member["auto_save_kifu"] is False  # Older forms have no checkbox.
    assert member["paid_enabled"] is False
    assert member["paid_active"] is False
    assert member["kifu_count"] == 0
    assert member["kifu_limit"] == 20
    assert member["can_save_kifu"] is True
    assert client.get("/api/member/me").status_code == 200
    duplicate = client.post("/api/member/register", json={
        "member_id": "new-player",
        "password": PASSWORD,
        "confirm_password": PASSWORD,
    })
    assert duplicate.status_code == 409
    mismatch = client.post("/api/member/register", json={
        "member_id": "another-player",
        "password": PASSWORD,
        "confirm_password": PASSWORD + "x",
    })
    assert mismatch.status_code == 400


@pytest.mark.parametrize("enabled", [True, False])
def test_registration_saves_the_chosen_kifu_setting(client, enabled):
    credentials = {"member_id": "save-choice", "password": PASSWORD}
    data = {**credentials, "confirm_password": PASSWORD, "auto_save_kifu": enabled}
    url = "/api/member/register"
    assert client.post(url, json={**data, "auto_save_kifu": "on"}).status_code == 422
    assert client.post(url, json=data).json()["member"]["auto_save_kifu"] is enabled
    assert client.post(url, json={**data, "auto_save_kifu": not enabled}).status_code == 409
    assert client.post("/api/member/logout", json={}).status_code == 200
    assert client.post("/api/member/login", json=credentials).json()["member"]["auto_save_kifu"] is enabled


def test_legacy_guide_migration_and_one_display_across_devices(store):
    names = ("untouched", "enabled", "previously-saved", "opted-out")
    tokens = {name: store.register(name, PASSWORD)[1] for name in names}
    store.kifu_auto_save(tokens["enabled"], True)
    # Recreate the pre-guide database, including an owner who deleted all their records.
    with store._db(write=True) as db:
        db.execute("ALTER TABLE members DROP COLUMN kifu_guide_pending")
        db.execute("UPDATE members SET created_at = ?", (KIFU_REGISTRATION_CHOICE_AT - 1,))
        db.execute("UPDATE members SET created_at = ? WHERE member_id='opted-out'", (KIFU_REGISTRATION_CHOICE_AT,))
        db.execute("INSERT INTO member_kifu_auto_saves VALUES ('previously-saved', 'old-round')")
    migrated = MemberStore(store.path)
    assert migrated.kifu_auto_save(tokens["enabled"]) is True
    for name in names[1:]:
        assert not migrated.claim_kifu_guide(tokens[name], name)
    assert migrated.authenticate(tokens["untouched"])["kifu_guide_pending"]
    second = migrated.login("untouched", PASSWORD)[1]
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(lambda t: migrated.claim_kifu_guide(t, "untouched"),
                            (tokens["untouched"], second))) == 1
    assert not MemberStore(store.path).claim_kifu_guide(second, "untouched")
    assert not migrated.kifu_auto_save(second)
    new_token = migrated.register("new-user", PASSWORD)[1]
    assert not migrated.claim_kifu_guide(new_token, "new-user")


def test_kifu_guide_rechecks_quota_and_preserves_choice(client, store):
    _, token, _ = store.register("tester", PASSWORD)
    client.cookies.set(MEMBER_COOKIE, token)
    with store._db(write=True) as db:
        db.execute("UPDATE members SET kifu_guide_pending = 1")
        db.execute("UPDATE member_reward_settings SET free_base_limit = 1")
        db.execute("INSERT INTO member_kifu VALUES ('game', 'tester', '2026', '', '', '[]', '{}', 0)")
    url = "/api/member/kifu-guide"
    body = {"expected_member_id": "tester"}
    assert client.get("/api/member/session").json()["member"]["kifu_guide_pending"]
    assert not client.post(url, json=body).json()["show"]
    with store._db(write=True) as db:
        db.execute("UPDATE members SET admin_kifu_bonus = 1")
    assert not client.post(url, json={"expected_member_id": "another"}).json()["show"]
    assert client.post(url, json=body).json()["show"]
    assert not client.post(url, json=body).json()["show"]
    assert not store.kifu_auto_save(token)
    enable = "/api/member/kifu-auto-save"
    assert client.post(enable, json={"enabled": True, "expected_member_id": "another"}).status_code == 409
    assert not store.kifu_auto_save(token)
    assert client.post(enable, json={**body, "enabled": True}).json()["member"]["auto_save_kifu"]
    assert store.kifu_auto_save(token)


def test_public_registration_requires_five_character_member_id(client, store):
    response = client.post("/api/member/register", json={
        "member_id": "abcd",
        "password": PASSWORD,
        "confirm_password": PASSWORD,
    })
    assert response.status_code == 422
    assert response.json()["detail"] == "会員IDは5文字以上で入力してください。"
    assert store.list_members() == []


def test_public_registration_cannot_assign_admin_fields(client, store):
    response = client.post("/api/member/register", json={
        "member_id": "new-player",
        "password": PASSWORD,
        "confirm_password": PASSWORD,
        "paid_enabled": True,
    })
    assert response.status_code == 422
    assert store.list_members() == []


def test_http_rejects_csrf_including_reads(client, store):
    _, token = ready(store)
    client.cookies.set(MEMBER_COOKIE, token)
    for headers in ({"Origin": "https://evil.example"}, {"X-Goita-Member": ""}, {"Sec-Fetch-Site": "cross-site"}, {"Origin": "https://sub.testserver"}):
        assert client.get("/api/member/me", headers=headers).status_code == 403
        assert client.post("/api/member/logout", json={}, headers=headers).status_code == 403
    assert client.get("/api/member/me").status_code == 200


def test_admin_update_and_reset_http(client, store):
    _, token = ready(store)
    client.cookies.set(MEMBER_COOKIE, token)
    client.cookies.set("test_admin", "authorized")
    response = client.put("/admin/api/members/tester", json={"enabled": True, "paid_enabled": False, "paid_until": None})
    assert response.status_code == 200 and not response.json()["member"]["paid_active"]
    assert not client.get("/api/member/me").json()["member"]["paid_active"]
    response = client.post("/admin/api/members/tester/reset-password", json={})
    assert response.status_code == 200
    assert client.get("/api/member/me").status_code == 401
    assert "temporary_password" not in client.get("/admin/api/members").text


def test_validation_does_not_echo_password_or_allow_self_grant(client):
    secret = "my-private-value" * 30
    response = client.post("/api/member/login", json={"member_id": "tester", "password": secret})
    assert response.status_code == 422 and secret not in response.text
    assert response.headers["cache-control"] == "no-store"
    response = client.post("/api/member/login", json={"member_id": "tester", "password": "valid", "paid_enabled": True})
    assert response.status_code == 422


def test_anonymous_visit_does_not_create_member_database(client, store):
    assert not store.path.exists()
    assert client.get("/api/member/session").json() == {"authenticated": False, "member": None}
    assert client.post("/api/member/logout", json={}).status_code == 200
    assert not store.path.exists()


def test_member_ids_never_grant_site_or_room_admin(monkeypatch, store):
    from backend import app as app_module
    from starlette.requests import Request

    _, token = ready(store)
    scope = {"type": "http", "headers": [(b"cookie", f"{MEMBER_COOKIE}={token}".encode())]}
    with pytest.raises(HTTPException) as error:
        app_module._require_site_admin(Request(scope))
    assert error.value.status_code == 401
    monkeypatch.setattr(app_module, "LOBBY_ADMIN_PASSWORD", app_module.DEFAULT_LOBBY_ADMIN_PASSWORD)
    monkeypatch.setattr(app_module, "_require_site_admin", lambda request: None)
    with pytest.raises(HTTPException) as error:
        app_module._require_member_admin(Request(scope))
    assert error.value.status_code == 503
    monkeypatch.setattr(app_module, "LOBBY_ADMIN_PASSWORD", "unique-local-test-admin")
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setattr(app_module, "MEMBER_PERSISTENT", False)
    with pytest.raises(HTTPException) as error:
        app_module._require_member_admin(Request(scope))
    assert error.value.status_code == 503


def test_missing_member_and_account_expiry_checks_do_not_mutate_others(store):
    _, token = ready(store)
    with pytest.raises(MemberError) as error:
        store.update("missing", enabled=False, paid_enabled=False, paid_until=None)
    assert error.value.status == 404
    with pytest.raises(MemberError) as error:
        store.reset_password("missing")
    assert error.value.status == 404
    assert store.authenticate(token)


def test_session_tokens_are_not_accepted_as_other_credentials(client, store):
    _, token = ready(store)
    client.cookies.set(MEMBER_COOKIE, token + "forged")
    assert client.get("/api/member/me").status_code == 401
    assert client.get("/api/member/session").json()["authenticated"] is False


def test_password_changes_are_throttled_and_reset_clears_lock(store):
    _, token = ready(store)
    for _ in range(5):
        with pytest.raises(MemberError) as error:
            store.change_password(token, "wrong", PASSWORD + "next")
        assert error.value.status == 400
    with pytest.raises(MemberError) as error:
        store.change_password(token, PASSWORD, PASSWORD + "next")
    assert error.value.status == 429
    issued = store.reset_password("tester")
    assert store.login("tester", issued["temporary_password"])


def test_site_admin_login_is_throttled_before_member_management(monkeypatch):
    from backend import app as app_module

    app_module.ADMIN_LOGIN_FAILURES.clear()
    monkeypatch.setattr(app_module, "LOBBY_ADMIN_PASSWORD", "a-site-admin-test-password")
    try:
        for _ in range(app_module.ADMIN_LOGIN_MAX_FAILURES):
            app_module._record_site_admin_login(False)
        with pytest.raises(HTTPException) as error:
            app_module._check_site_admin_login_limit()
        assert error.value.status_code == 429
        app_module._record_site_admin_login(True)
        app_module._check_site_admin_login_limit()
    finally:
        app_module.ADMIN_LOGIN_FAILURES.clear()
