from __future__ import annotations

import asyncio
from pathlib import Path

import backend.app as app_module


ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")


def test_stamp_controls_are_available_in_lobby_and_room_chat() -> None:
    assert 'id="lobbyChatStampButton"' in HTML
    assert 'id="lobbyChatStampPicker"' in HTML
    assert 'id="chatStampButton"' in HTML
    assert 'id="chatStampPicker"' in HTML
    assert "const CHAT_STAMP_DEFINITIONS" in HTML
    assert "function initializeChatStampPickers()" in HTML
    assert "function sendChatStamp(kind, stampId)" in HTML
    send_stamp_body = HTML.split("function sendChatStamp(kind, stampId)", 1)[1].split("}", 1)[0]
    assert "closeChatStampPickers();" in send_stamp_body
    assert "function buildChatStampVisual(definition, owner, decorative = false)" in HTML
    assert 'owner?.classList.add("has-image");' in HTML
    assert "fallback.hidden = true;" in HTML
    assert "if(box._chatRenderKey === renderKey) return;" in HTML
    assert "box._chatRenderKey = renderKey;" in HTML
    assert "/static/stamps/${encodeURIComponent(definition.asset || definition.id)}.png" in HTML
    assert 'pickerLabel: "よろしく"' in HTML
    assert 'pickerLabel: "ありがとう"' in HTML
    assert 'pickerLabel: "考え中"' in HTML
    assert 'label.textContent = uiText(definition.pickerLabel || definition.label)' in HTML
    assert HTML.count('class="chat-content"') >= 2
    assert 'const PUBLIC_CHAT_STAMP_IDS = new Set(["greeting", "thanks", "thinking", "nice", "sorry", "surprised", "next"]);' in HTML
    assert 'kind === "room" && (PRIVATE_ROOM_IDS.has(gid) || gid === DEBUG_GID' in HTML
    assert 'MAIN_ROOM_IDS.has(gid) && window.goitaMembers?.canUseAllStamps()' in HTML
    assert 'definition.rewardOnly' in HTML
    assert 'window.goitaMembers?.canUseChampionStamp()' in HTML
    assert "gid = targetGid;" in HTML
    assert "initializeChatStampPickers();" in HTML
    assert '? `${uiText(stamp.label)}${stamp.emoji}`' in HTML
    assert '? `${stamp.emoji} ${uiText(stamp.label)}`' not in HTML
    assert "function scrollChatToLatest(kind)" in HTML
    assert "const CHAT_STAMP_SCROLL_FOLLOW_MS = 5000;" in HTML
    assert 'const chatLatestScrollUntil = { room: 0, lobby: 0 };' in HTML
    assert "function requestChatLatestScroll(kind)" in HTML
    assert "function shouldFollowLatestChat(kind)" in HTML
    assert "requestChatLatestScroll(kind);" in send_stamp_body
    assert 'shouldFollowLatestChat("room")' in HTML
    assert 'shouldFollowLatestChat("lobby")' in HTML
    assert 'if(stamp) scrollChatToLatest("room");' in HTML
    assert 'if(stamp) scrollChatToLatest("lobby");' in HTML
    assert (ROOT / "frontend" / "stamps" / "greeting.png").is_file()
    assert 'message_type === "stamp"' in HTML


def test_stamp_catalog_matches_available_stamps() -> None:
    expected_stamps = {
        "greeting": "よろしくおねがいします！",
        "thanks": "ありがとうございました！",
        "thinking": "考え中です",
        "nice": "ナイス！",
        "sorry": "ごめん！",
        "surprised": "えっ！？",
        "next": "次いこう",
        "happy": "やった！",
        "leave_it": "あとはまかせた！",
        "got_me": "やられた！",
        "goita_fun": "ごいたのしい！",
        "weekly_champion": "週間王者！",
    }
    assert app_module.CHAT_STAMPS == expected_stamps
    for stamp_id in set(expected_stamps) - {"weekly_champion"}:
        assert (ROOT / "frontend" / "stamps" / f"{stamp_id}.png").is_file()
    assert (ROOT / "frontend" / "stamps" / "king.png").is_file()
    assert 'asset: "king"' in HTML


def test_live_stamp_spans_the_second_and_third_receive_and_attack_slots() -> None:
    renderer = HTML.split("function showBoardStamp(seat, definition) {", 1)[1].split(
        "function syncLiveBoardStamps", 1
    )[0]
    assert "[...slots.receive.slice(1, 3), ...slots.attack.slice(1, 3)]" in renderer
    assert "setGridSlotSpan(stamp, cells);" in renderer
    assert "effects.appendChild(stamp);" in renderer
    assert "const BOARD_STAMP_DISPLAY_MS = 2000;" in HTML


def test_paid_stamp_uses_the_score_panel_bounds() -> None:
    score = HTML.split("\n    .center-score {", 1)[1].split("}", 1)[0]
    stamp = HTML.split("\n    .live-board-center-stamp {", 1)[1].split("}", 1)[0]
    assert "grid-row: 4 / 6" in score and "grid-column: 4 / 6" in score
    assert "grid-area: 4 / 4 / 6 / 6" in stamp
    assert "#board:has(.live-board-center-stamp) .center-score {" in HTML
    assert 'uiText("点数欄に表示")' in HTML


async def _test_stamp_delivery() -> None:
    app_module.setup_main_rooms()
    main_id = next(iter(app_module.MAIN_ROOM_NAMES))
    game = app_module.GAMES[main_id]
    original_room_messages = list(game.get("chat_messages", []))
    original_public_messages = list(app_module.PUBLIC_CHAT_MESSAGES)
    original_everyone_messages = list(app_module.EVERYONE_CHAT_MESSAGES)
    original_lobby_here_messages = list(app_module.LOBBY_HERE_CHAT_MESSAGES)
    original_last_timestamp = app_module.LAST_CHAT_TIMESTAMP
    original_broadcast = app_module.manager.broadcast_update
    broadcasts: list[str] = []

    async def record_broadcast(channel: str) -> None:
        broadcasts.append(channel)

    try:
        game["chat_messages"] = []
        app_module.PUBLIC_CHAT_MESSAGES.clear()
        app_module.EVERYONE_CHAT_MESSAGES.clear()
        app_module.LOBBY_HERE_CHAT_MESSAGES.clear()
        app_module.manager.broadcast_update = record_broadcast

        room_result = await app_module.post_chat_message(
            main_id,
            app_module.ChatRequest(
                name="Stamp User",
                message="@here altered label",
                stamp_id="nice",
            ),
        )
        room_stamp = room_result["chat_messages"][-1]
        assert room_stamp["message"] == "@here ナイス！"
        assert room_stamp["message_type"] == "stamp"
        assert room_stamp["stamp_id"] == "nice"
        assert room_stamp["mention_scope"] == "here"
        assert broadcasts == [main_id]

        broadcasts.clear()
        lobby_result = await app_module.post_lobby_chat_message(
            app_module.ChatRequest(
                name="Lobby Stamp User",
                message="",
                stamp_id="thanks",
            ),
        )
        lobby_stamp = lobby_result["chat_messages"][-1]
        assert lobby_stamp["message"] == "ありがとうございました！"
        assert lobby_stamp["message_type"] == "stamp"
        assert lobby_stamp["stamp_id"] == "thanks"
        assert set(broadcasts) == {"lobby", *app_module.MAIN_ROOM_NAMES.keys()}

        try:
            await app_module.post_lobby_chat_message(
                app_module.ChatRequest(message="", stamp_id="unknown")
            )
        except app_module.HTTPException as error:
            assert error.status_code == 400
        else:
            raise AssertionError("unknown stamp must be rejected")
    finally:
        game["chat_messages"] = original_room_messages
        app_module.PUBLIC_CHAT_MESSAGES[:] = original_public_messages
        app_module.EVERYONE_CHAT_MESSAGES[:] = original_everyone_messages
        app_module.LOBBY_HERE_CHAT_MESSAGES[:] = original_lobby_here_messages
        app_module.LAST_CHAT_TIMESTAMP = original_last_timestamp
        app_module.manager.broadcast_update = original_broadcast


if __name__ == "__main__":
    test_stamp_controls_are_available_in_lobby_and_room_chat()
    test_initial_stamp_catalog_matches_the_ten_requested_stamps()
    asyncio.run(_test_stamp_delivery())
    print("CHAT_STAMPS_TEST_OK")
