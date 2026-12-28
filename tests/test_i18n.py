from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_language_switcher_and_translation_runtime_are_loaded() -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    i18n = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    i18n_en = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")

    assert 'data-language-choice="ja"' in html
    assert 'data-language-choice="zh"' in html
    assert 'data-language-choice="en"' in html
    assert "setSiteLanguage('ja')" in html
    assert "setSiteLanguage('zh')" in html
    assert "setSiteLanguage('en')" in html
    assert "openSiteInfo('support')" in html
    assert '"https://vrcgoita.com/support/"' in html
    assert re.search(r'<script src="/static/i18n-en\.js\?v=[^"]+"></script>', html)
    assert re.search(r'<script src="/static/i18n\.js\?v=[^"]+"></script>', html)
    for label in ("一覧を見る", "前の公開部屋を表示", "次の公開部屋を表示", "着席中のプレイヤーがいます",
                  "みどころの駒（任意）", "選択解除", "説明（任意・300文字まで）", "見どころのタイトル",
                  "投稿者", "匿名", "匿名を希望する", "匿名でも、あなたの席は盤面の下に表示されます。",
                  "確定で一巡するときの専用演出（非常に大きな音が出ます）"):
        assert f'"{label}"' in i18n_en
        assert f'"{label}"' in i18n
    for source in ("参加した局の棋譜をサーバーに自動保存する", "初めての棋譜を保存しました！", "棋譜ライブラリを見る",
                   "対局を振り返ってみませんか？", "自動保存をオンにする", "今はしない"):
        assert f'"{source}"' in i18n_en
        assert f'"{source}"' in i18n
    assert '"棋譜をみんなに見せる": "Show Everyone"' in i18n_en
    assert '"棋譜をみんなに見せる": "向大家展示棋谱"' in i18n
    assert 'const STORAGE_KEY = "goita-ui-language"' in i18n
    assert 'const SUPPORTED_LANGUAGES = new Set(["ja", "zh", "en"])' in i18n
    assert 'new URLSearchParams(window.location.search).get("lang")' in i18n
    assert "let currentLanguage = urlLanguage || readStoredLanguage()" in i18n
    assert "if (options.persist !== false)" in i18n
    assert "setLanguage(currentLanguage, { dispatch: false, persist: false })" in i18n
    assert 'currentLanguage === "en" ? "en" : "ja"' in i18n
    assert "new MutationObserver" in i18n
    assert 'parent.closest(".hand .val, .cell .val, .piece-value")' in i18n
    assert 'parent.closest(".chat-message")' in i18n
    assert '"そろうごいた": "Solo Goita"' in i18n
    assert '"支援について": "关于支持"' in i18n
    assert '"请选择公开房间或私人房间进入。' in i18n
    assert '"研究や練習に使えるプライベートルームです。": "这是可用于研究和练习的私人房间。"' in i18n
    assert '"プライベートA・Bは、どなたでも自由に使えます。": "任何人都可以自由使用私人房间A和B。"' in i18n
    assert '"研究用棋譜ライブラリ": "研究棋谱库"' in i18n
    assert "凑齐Goita" not in i18n


def test_footer_information_modal_has_close_button_and_current_notice() -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    chinese = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    english = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")

    assert 'onclick="closeSiteInfo()" aria-label="案内を閉じる"' in html
    assert ".site-info-modal-content > h3 { padding-right: 36px; }" in html
    assert "そろうごいたは現在ベータ版です" not in html
    for source in [
        "そろうごいたでは、サービスの改善や保守のため、予告なく機能の変更、一時停止、メンテナンスなどを行う場合があります。",
        "保存した棋譜などのデータが、障害や仕様変更によって利用できなくなる場合があります。大切な棋譜は「棋譜DL」で端末にも保存してください。",
    ]:
        assert source in html
        assert source in chinese
        assert source in english


def test_discord_community_is_available_from_lobby_and_menus() -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    chinese = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    english = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")

    assert 'class="lobby-discord-card"' in html
    assert html.count('onclick="openSiteInfo(\'discord\')"') == 2
    assert 'onclick="openDiscordCommunity()"' in html
    assert html.index('id="lobbyRoomsSection"') < html.index('class="lobby-footer"') < html.index('class="lobby-discord-card"')
    assert 'class="lobby-footer-main"' in html
    assert 'class="lobby-footer-navigation"' in html
    assert "grid-template-columns: minmax(0, 1.2fr) minmax(280px, 0.8fr);" in html
    assert ".lobby-discord-card p { display: none; }" in html
    footer_links = html.split('class="lobby-footer-links lobby-footer-links-primary"', 1)[1].split("</nav>", 1)[0]
    assert ">Discord</button>" not in footer_links
    assert 'href: "https://discord.gg/JvNE7VfDXQ"' in html
    for source in [
        "Discordで対局相手を探す",
        "初心者歓迎。対局募集、質問、感想・改善要望などに利用できます。",
        "Discordを見る",
        "「AIは、なぜこの駒を出したんだろう？」",
        "気になった打ち方を、Discordで一緒に考えてみませんか？ ごいたの質問や、棋譜を使った相談も歓迎です。",
        "「VRCとごいた」Discordサーバーでは、対局相手の募集、ごいたについての質問・交流、そろうごいたへの感想・改善要望を受け付けています。",
        "サーバーは主に日本語で運営しています。英語・中国語での投稿も歓迎します。",
        "Discordサーバーに参加する",
    ]:
        assert source in html
        assert f'"{source}"' in chinese
        assert f'"{source}"' in english
    assert 'trackAnalytics("discord_info_opened", {}, "lobby")' in html
    assert 'trackAnalytics("discord_invite_clicked", {}, analyticsRoomType())' in html


def test_dynamic_ui_and_ai_help_follow_selected_language() -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    backend = (ROOT / "backend" / "app.py").read_text(encoding="utf-8")
    board_3d = (ROOT / "frontend" / "board3d.js").read_text(encoding="utf-8")
    board_pixel = (ROOT / "frontend" / "boardPixel.js").read_text(encoding="utf-8")
    english = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")
    ask_chat_block = html.split("async function askChatAi(){", 1)[1].split(
        "function seatTurnLabel", 1
    )[0]
    ask_lobby_chat_block = html.split("async function askLobbyChatAi(){", 1)[1].split(
        "async function askChatAi(){", 1
    )[0]

    assert "window.goitaI18n?.translate?.(source)" in html
    assert 'language: window.goitaI18n?.getLanguage?.() || "ja"' in ask_chat_block
    assert 'language: window.goitaI18n?.getLanguage?.() || "ja"' in ask_lobby_chat_block
    assert 'window.addEventListener("goita-language-change"' in html
    assert "function shouldTranslateChatItem(item)" in html
    assert "function localizedChatSender(item, viewerKind = chatViewerKind())" in html
    assert '"同じ部屋": "Same room"' in english
    assert '"プライベート": "Private room"' in english
    assert "window.goitaI18n?.translate?.(text)" in board_3d
    assert "window.goitaI18n?.translate?.(text)" in board_pixel
    assert '"そろうごいた": "Solo Goita"' in english
    assert '"支援について": "Support"' in english
    assert '"Choose a public or private room to enter.' in english
    assert '"支援ページを開く": "Open Support Page"' in english
    assert '"研究や練習に使えるプライベートルームです。": "Private rooms for study and practice."' in english
    assert '"プライベートA・Bは、どなたでも自由に使えます。": "Private A and B are open for everyone to use."' in english
    assert '"研究用棋譜ライブラリ": "Research Game Record Library"' in english
    assert '"空席": "Open"' in english
    assert '"現在: 空席": "Current: Open"' in english
    assert '["空席", "Open"]' in english
    assert '"Vacant"' not in english
    assert '"設定": "Settings"' in english
    assert "window.GOITA_I18N_EN" in english
    assert 'language: str = "ja"' in backend
    assert "_normalize_ui_language(req.language)" in backend
    assert "请仅使用简体中文" in backend
    assert "日文说明只作为内部参考" in backend
    assert "Answer the user in concise, natural English" in backend


def test_language_packs_cover_site_presence_ui() -> None:
    chinese = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    english = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")

    for source in [
        "このサイトにいる人",
        "現在いる人を表示",
        "人の一覧を閉じる",
        "トップページ",
        "観戦者",
        "現在、このサイトにいる人はいません。",
    ]:
        assert source in chinese
        assert source in english


def test_hand_reveal_confirmation_is_translated() -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    chinese = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    english = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")

    assert 'id="handRevealConfirmModal"' in html
    assert 'id="handRevealConfirmAccept"' in html
    for source in ["手札を公開しますか？", "公開する", "キャンセル"]:
        assert source in chinese
        assert source in english


def test_lobby_feature_guide_is_translated() -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    chinese = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    english = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")

    assert "日本ごいた協会認定　オンライン対局室へようこそ。" not in html
    assert "日本ごいた協会認定" in html
    assert "オンライン対局室" in html
    assert "日本ごいた協会に認定されました。" not in html
    assert "「5し」以上の配牌はまだ実装していません" not in html
    for source in [
        "日本ごいた協会認定",
        "オンライン対局室",
        "何をしてみますか？",
        "ごいた初心者です。",
        "初心者です",
        "どのように遊んでみますか？",
        "ルールから覚えたい",
        "実際の盤面を操作するチュートリアルを始めます。",
        "ごいたチュートリアル",
        "チュートリアル",
        "最初からやり直す",
        "AIと練習する",
        "チュートリアルを終了する",
        "王か玉の使い方",
        "王か玉で受ける",
        "馬・銀・金・飛・角を受けられます。",
        "同じ種類の駒を持っていなくても受けられます。",
        "王か玉でも、しと香は受けられません。",
        "王か玉で攻めるための条件",
        "誰かが王か玉を受けに使った後",
        "最初から王と玉の両方を持っていた場合",
        "王か玉を出すことで上がれる場合",
        "得点",
        "王か玉で上がると50点です。",
        "最後の2枚が王と玉で、片方を伏せ、もう片方で上がると100点です。",
        "王か玉を盤面で練習する",
        "とりあえず対局したい",
        "対局したい",
        "ごいたを研究したい",
        "研究したい",
        "人間とAI、どちらと対局しますか？",
        "最初の選択に戻る",
        "AIと対局してみたい",
        "AIと練習してみたい",
        "初心者サポートをONにして、AIと練習します。",
        "初心者サポートをONにして、誰かと対局します。",
        "初心者サポートをONにし、プレイヤータグを「ごいた初心者」にしました。A席を選ぶと対局できます。",
        "初心者サポートをONにし、プレイヤータグを「ごいた初心者」にしました。空いている席を選ぶと対局できます。",
        "ごいた初心者",
        "誰かと対局したい",
        "よくある手駒で練習する",
        "手駒の配り方を決めて、練習する",
        "どのような手駒で練習しますか？",
        "極端な強弱を除いて練習する",
        "手札を指定して練習する",
        "対局を振り返る",
        "手札指定 ON",
        "対局ルーム",
        "表示する対局ルーム",
        "公開部屋を表示",
        "プライベートルームを表示",
    ]:
        assert source in html
        assert f'"{source}"' in chinese
        assert f'"{source}"' in english


def test_practice_replay_controls_are_translated() -> None:
    chinese = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    english = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")

    for source in [
        "もう一度練習する",
        "元のゲームに戻る",
        "場面を指定して練習する",
        "ここから練習を始める",
        "選んだ手番を打つ前の状態から練習を始めます。",
        "練習する手番を選べませんでした。",
        "この局の得点は加算されません",
        "練習を終了して元のゲームに戻りますか？",
        "練習局を開始できませんでした。",
    ]:
        assert source in chinese
        assert source in english


def test_research_kifu_tags_are_translated() -> None:
    chinese = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    english = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")

    for source in [
        "タグで絞り込み",
        "すべてのタグ",
        "棋譜をサーバーに保存",
        "タイトル　例：終盤の王受け",
        "気になった点をメモできます",
        "棋譜一覧",
        "表示中の棋譜をすべて選択",
        "表示中の棋譜をすべて解除",
        "棋譜再生",
        "停止",
        "もう一度再生",
        "棋譜を再生しています。",
        "再生が終了しました。",
        "再生できる手順がありません。",
        "棋譜読込",
        "棋譜を読み込みました。",
        "棋譜を読み込めませんでした。",
        "棋譜ファイルは200KB以下にしてください。",
        "現在の盤面を画像で保存",
        "この盤面を画像で保存",
        "盤面画像を作成しています。",
        "盤面画像を保存しました。",
        "盤面画像を保存できませんでした。",
        "表示できる盤面がありません。",
        "匿名で保存",
        "匿名で保存しました。",
        "棋譜一覧へ",
        "棋譜DL",
        "王玉",
        "3し",
        "4し",
        "2香",
        "3香",
        "4香",
        "2中駒",
        "3中駒",
        "4中駒",
        "大駒ペア",
        "し攻め",
        "差し込み",
        "ダブル狙い",
        "だまし香",
        "だましし",
    ]:
        assert source in chinese
        assert source in english


def test_lobby_name_prompt_is_translated() -> None:
    chinese = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    english = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")

    for source in ["プレイヤー名", "名前の設定", "名前の変更", "名前の設定を閉じる", "設定する", "キャンセル"]:
        assert source in chinese
        assert source in english


def test_score_attack_ui_is_translated() -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    chinese = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
    english = (ROOT / "frontend" / "i18n-en.js").read_text(encoding="utf-8")
    score_scripts = "\n".join(
        (ROOT / "frontend" / name).read_text(encoding="utf-8")
        for name in ["score-rankings.js", "score-rooms.js", "kifu-files.js", "trace-results.js"]
    )

    for source in [
        "スコアアタック",
        "挑戦する",
        "ランキングを見る",
        "棋譜と同じ手駒・親でAIに挑戦し、元の対局を超える1人用モードです。結果はランキングで競えます。",
        "同じ手駒・親でAIと対戦します。",
        "スコアアタック開始",
        "スコアアタックの遊び方",
        "過去の対局と同じ条件でAIに挑み、元の対局より良い結果を目指す1人用モードです。",
        "AIは元の棋譜と同じ局面ではその手順を参考にし、展開が変わった後はその局面を判断して打ちます。",
        "元の棋譜と同じ手駒・同じ親で対局します。",
        "対局結果と元の棋譜の得点を比べ、その差がスコアになります。",
        "スコア ＝ 今回の点差（AC−BD）− 元の棋譜の点差（AC−BD）",
        "スコアアタックに戻る",
        "挑戦履歴・ランキング",
        "スコアアタックのランキング",
        "スコアアタックの結果",
        "元の対局",
        "元々の棋譜を見る",
        "この棋譜のランキング",
        "スコアアタックの挑戦履歴・ランキング",
        "元々の棋譜を見る：結果に戻る",
        "今週",
        "前週の結果",
        "週の選択",
        "今日のランキング",
        "デイリーランキングを読み込んでいます。",
    ]:
        assert source in html
        assert source in chinese
        assert source in english

    for source in [
        "結果を見る",
        "結果を読み込んでいます。",
        "元の棋譜を読み込んでいます。",
        "スコアアタックを開始しました。",
        "スコアアタックの棋譜を選んでいます。",
        "スコアアタックのルームで開いてください。",
        "前週分の対戦結果をもとに集計しています。日ごとのマイナスは0点として合計します。",
        "今日の記録はまだありません。",
    ]:
        assert source in score_scripts
        assert source in chinese
        assert source in english

    for source in [
        "スコアアタック終了。元棋譜との差　AC：",
        "元の対局との差　",
        "（日本時間）",
        "（★は自己ベスト）",
        "（ゲスト）",
        "（自分）",
        "回目",
        "位",
        "局",
        "点",
    ]:
        assert source in chinese
        assert source in english


if __name__ == "__main__":
    test_language_switcher_and_translation_runtime_are_loaded()
    test_dynamic_ui_and_ai_help_follow_selected_language()
    test_language_packs_cover_site_presence_ui()
    test_hand_reveal_confirmation_is_translated()
    test_lobby_certification_and_hand_limit_are_translated()
    test_research_kifu_tags_are_translated()
    test_score_attack_ui_is_translated()
    print("I18N_TEST_OK")
