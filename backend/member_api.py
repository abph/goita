"""Same-origin member APIs. Only site administrators can assign research rooms."""

from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from backend.member_achievements import BROWSER_ACTIONS
from backend.member_store import MemberError, MemberStore


MEMBER_COOKIE = "goita_member_session"


def require_member_origin(request):
    if request is None or request.headers.get("X-Goita-Member") != "1" or request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "同じサイトから操作してください。")
    origin = request.headers.get("origin")
    if origin:
        source = urlsplit(origin)
        if source.scheme != request.url.scheme or source.netloc != request.url.netloc:
            raise HTTPException(403, "同じサイトから操作してください。")


class PrivateRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def private_handler(request):
            try:
                # The custom header prevents simple cross-origin form submissions.
                # Origin validation also protects reads despite the legacy CORS policy.
                require_member_origin(request)
                response = await handler(request)
            except MemberError as error:
                response = JSONResponse({"detail": str(error)}, status_code=error.status)
            except HTTPException as error:
                response = JSONResponse({"detail": error.detail}, status_code=error.status_code)
            except RequestValidationError as error:
                # Do not echo rejected credential fields in validation responses.
                detail = "入力内容を確認してください。"
                if request.url.path == "/api/member/register" and any(
                    tuple(item.get("loc", ())[-1:]) == ("member_id",) and item.get("type") == "string_too_short"
                    for item in error.errors()
                ):
                    detail = "会員IDは5文字以上で入力してください。"
                response = JSONResponse({"detail": detail}, status_code=422)
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"
            return response

        return private_handler


class MemberInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginInput(MemberInput):
    member_id: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class RegisterInput(MemberInput):
    member_id: str = Field(min_length=5, max_length=32)
    password: str = Field(min_length=8, max_length=128)
    confirm_password: str = Field(min_length=8, max_length=128)
    auto_save_kifu: StrictBool = False


class PasswordInput(MemberInput):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class CreateInput(MemberInput):
    member_id: str = Field(min_length=4, max_length=32)
    paid_enabled: StrictBool = True
    paid_until: str | None = Field(default=None, max_length=10)
    is_operator: StrictBool = False
    research_enabled: StrictBool = False
    managed_room_id: str = Field(default="", max_length=64)


class UpdateInput(MemberInput):
    enabled: StrictBool
    paid_enabled: StrictBool
    paid_until: str | None = Field(default=None, max_length=10)
    is_operator: StrictBool | None = None
    research_enabled: StrictBool | None = None
    managed_room_id: str | None = Field(default=None, max_length=64)


class RewardSettingsInput(MemberInput):
    free_base_limit: int = Field(ge=1, le=10000)
    paid_base_limit: int = Field(ge=1, le=10000)
    rank1_bonus: int = Field(ge=0, le=1000)
    rank2_bonus: int = Field(ge=0, le=1000)
    rank3_bonus: int = Field(ge=0, le=1000)
    reward_bonus_cap: int = Field(ge=0, le=10000)


class KifuQuotaInput(MemberInput):
    admin_kifu_bonus: int = Field(ge=0, le=10000)
    note: str = Field(default="", max_length=500)


class AutoKifuInput(MemberInput):
    enabled: StrictBool
    expected_member_id: str | None = Field(default=None, max_length=64)


class KifuGuideInput(MemberInput):
    expected_member_id: str = Field(min_length=1, max_length=64)


def create_member_router(store: MemberStore, require_admin, *, persistent=False, force_secure=False,
                         room_options=lambda: [], settle_rewards=lambda: None,
                         score_achievement_progress=lambda _member_id: {}):
    router = APIRouter(route_class=PrivateRoute)

    def token(request):
        return request.cookies.get(MEMBER_COOKIE, "")

    def validate_room(room_id):
        if room_id and room_id not in {room["game_id"] for room in room_options()}:
            raise MemberError(400, "割り当てるプライベートルームを選択してください。")

    def with_settings(member, value):
        settle_rewards()
        member = store.with_usage(member)
        member["auto_save_kifu"] = False if member["must_change_password"] else store.kifu_auto_save(value)
        member["achievement_titles"] = {} if member["must_change_password"] else store.achievement_titles(member["member_id"])
        return member

    def set_session(request, response, value, seconds):
        response.set_cookie(MEMBER_COOKIE, value, max_age=seconds, path="/", httponly=True,
                            secure=force_secure or request.url.scheme == "https", samesite="strict")

    @router.get("/api/member/session")
    def session(request: Request):
        if not token(request):
            return {"authenticated": False, "member": None}
        try:
            member = store.authenticate(token(request), allow_temporary=True)
            return {"authenticated": True, "member": with_settings(member, token(request))}
        except MemberError as error:
            if error.status != 401:
                raise
            return {"authenticated": False, "member": None}

    @router.post("/api/member/login")
    def login(request: Request, response: Response, data: LoginInput):
        member, value, seconds = store.login(data.member_id, data.password)
        # Replace the previous session on this device, without touching other members.
        store.logout(token(request))
        set_session(request, response, value, seconds)
        return {"authenticated": True, "member": with_settings(member, value)}

    @router.post("/api/member/register")
    def register(request: Request, response: Response, data: RegisterInput):
        if data.password != data.confirm_password:
            raise MemberError(400, "確認用パスワードが一致しません。")
        forwarded = request.headers.get("x-forwarded-for", "").split(",", 1)[0].strip()
        source_key = forwarded or (request.client.host if request.client else "unknown")
        member, value, seconds = store.register(
            data.member_id, data.password, source_key, auto_save_kifu=data.auto_save_kifu
        )
        # A new account is active immediately as a free member.
        store.logout(token(request))
        set_session(request, response, value, seconds)
        return {"authenticated": True, "member": with_settings(member, value)}

    @router.get("/api/member/me")
    def me(request: Request):
        settle_rewards()
        return {"member": store.with_usage(store.authenticate(token(request)))}

    @router.get("/api/member/achievements")
    def achievements(request: Request):
        member_id = store.authenticate(token(request))["member_id"]
        settle_rewards()
        granted = store.record_achievements(member_id, store.retained_achievement_items(member_id),
                                           progress=score_achievement_progress(member_id))
        limit = store.kifu_limit(store.authenticate(token(request)))
        return {**store.achievement_list(member_id), "granted": granted, "kifu_limit": limit}

    @router.post("/api/member/achievements/{action}")
    def browser_achievement(action: str, request: Request):
        member_id = store.authenticate(token(request))["member_id"]
        if action not in BROWSER_ACTIONS:
            raise MemberError(404, "この達成項目は対局結果から判定します。")
        granted = store.record_achievements(member_id, [action])
        return {"granted": granted, "kifu_limit": store.kifu_limit(store.authenticate(token(request)))}

    @router.post("/api/member/password")
    def password(request: Request, response: Response, data: PasswordInput):
        member, value, seconds = store.change_password(token(request), data.current_password, data.new_password)
        set_session(request, response, value, seconds)
        return {"authenticated": True, "member": with_settings(member, value)}

    @router.post("/api/member/kifu-guide")
    def claim_kifu_guide(request: Request, data: KifuGuideInput):
        return {"show": store.claim_kifu_guide(token(request), data.expected_member_id)}

    @router.post("/api/member/kifu-auto-save")
    def kifu_auto_save(request: Request, data: AutoKifuInput):
        store.kifu_auto_save(token(request), data.enabled, expected_member_id=data.expected_member_id)
        return {"member": with_settings(store.authenticate(token(request)), token(request))}

    @router.post("/api/member/logout")
    def logout(request: Request, response: Response):
        store.logout(token(request))
        response.delete_cookie(MEMBER_COOKIE, path="/", httponly=True,
                               secure=force_secure or request.url.scheme == "https", samesite="strict")
        return {"ok": True}

    @router.get("/admin/api/members")
    def members(request: Request):
        require_admin(request)
        settle_rewards()
        return {"members": store.list_members(), "persistent": persistent, "rooms": room_options(),
                "reward_settings": store.reward_settings()}

    @router.put("/admin/api/members/settings/rewards")
    def reward_settings(request: Request, data: RewardSettingsInput):
        require_admin(request)
        return {"reward_settings": store.update_reward_settings(**data.model_dump())}

    @router.post("/admin/api/members")
    def create(request: Request, data: CreateInput):
        require_admin(request)
        validate_room(data.managed_room_id)
        return store.create(**data.model_dump())

    @router.put("/admin/api/members/{member_id}")
    def update(request: Request, member_id: str, data: UpdateInput):
        require_admin(request)
        validate_room(data.managed_room_id)
        return {"member": store.update(member_id, **data.model_dump())}

    @router.put("/admin/api/members/{member_id}/kifu-quota")
    def kifu_quota(request: Request, member_id: str, data: KifuQuotaInput):
        require_admin(request)
        return {"member": store.update_admin_kifu_bonus(member_id, data.admin_kifu_bonus, data.note)}

    @router.post("/admin/api/members/{member_id}/reset-password")
    def reset(request: Request, member_id: str):
        require_admin(request)
        return store.reset_password(member_id)

    @router.delete("/admin/api/members/{member_id}")
    def delete(request: Request, member_id: str):
        require_admin(request)
        store.delete(member_id)
        return {"ok": True}

    return router
