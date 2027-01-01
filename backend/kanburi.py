"""Shared Kanburi reactions. The dice are independent of deals and AI search."""

import secrets


# Cue -> (stamp face, weighted lines). Each pool totals 100.
LINES = {
    "hello": ("smile", (
        (50, "よろしくね！"),
        (42, "寒ブリ、参上！"),
        (5, "能登の海が呼んでいる…"),
        (3, "ブリだけに、久しぶり！"),
    )),
    "start": ("smile", (
        (50, "今日も脂がのってます！"),
        (42, "さあ、泳ぐぞ！"),
        (5, "そろそろ旬です"),
        (3, "泳ぐよりごいたが得意です"),
    )),
    "win": ("happy", (
        (50, "やった！"),
        (45, "脂がのってきたぞ！"),
        (5, "ごいた、楽しすぎる！"),
    )),
    "partner_win": ("happy", (
        (30, "さすが相方！"),
        (25, "お見事！"),
        (20, "頼りになるねぇ！"),
        (15, "ありがとう！"),
        (7, "惚れちゃうねぇ！"),
        (3, "一生ついていきます！"),
    )),
    "loss": ("sorry", (
        (55, "参りました！"),
        (40, "うまいなぁ…"),
        (5, "お寿司にはしないでね"),
    )),
    "reach": ("smile", (
        (60, "リーチ！"),
        (40, "あとひと泳ぎ！"),
    )),
    "partner_reach": ("nice", (
        (55, "あと一歩！"),
        (45, "相方、あと少し！"),
    )),
    "danger": ("surprised", (
        (55, "敵がリーチ！"),
        (45, "これはピンチ！"),
    )),
    "receive": ("nice", (
        (50, "受けたよ！"),
        (50, "ここで受けます！"),
    )),
    "nice": ("nice", (
        (50, "ナイス！"),
        (50, "いい受けだね！"),
    )),
    "royal": ("surprised", (
        (50, "王が出た！"),
        (50, "ここで王か！"),
    )),
    "gyoku": ("surprised", (
        (50, "玉が出た！"),
        (50, "ここで玉か！"),
    )),
    "pawn": ("smile", (
        (50, "し攻めだ！"),
        (50, "しで勝負！"),
    )),
    "repeat": ("surprised", (
        (50, "もう一枚！？"),
        (50, "また来た！"),
    )),
    "attack": ("happy", (
        (50, "いくよ！"),
        (50, "攻めるぞ！"),
    )),
    "cheer": ("nice", (
        (50, "いいぞ相方！"),
        (50, "その調子！"),
    )),
    "watch": ("thinking", (
        (50, "ふむふむ…"),
        (50, "そう来たか…"),
    )),
    "echo": ("happy", (
        (55, "気が合うねぇ！"),
        (45, "おっ、おそろい！"),
    )),
    "three_lances": ("surprised", (
        (55, "香ばっかりだ！"),
        (45, "香が三枚も！？"),
    )),
    "both_royals": ("thinking", (
        (55, "王も玉もなくなったね"),
        (45, "王と玉が出そろった！"),
    )),
    "partner_lap": ("nice", (
        (55, "もう一回いこう！"),
        (45, "相方、通ったよ！"),
    )),
    "double_loss": ("sorry", (
        (65, "そんなぁ～！"),
        (35, "倍付けかぁ～！"),
    )),
    "comeback": ("smile", (
        (55, "まだまだこれから！"),
        (45, "ここから巻き返そう！"),
    )),
    "partner_pawn_two": ("nice", (
        (50, "し攻め、続行だ！"),
        (50, "またしで来たね！"),
    )),
    "partner_pawn_three": ("happy", (
        (50, "とことんし攻めだ！"),
        (50, "しでリーチだ！"),
    )),
    "enemy_pawn_three": ("surprised", (
        (50, "また、しぃ～！？"),
        (50, "し、し、しだ！"),
    )),
    "pawn_return": ("happy", (
        (60, "し返しだ！"),
        (40, "しでお返し！"),
    )),
    "pawn_team": ("nice", (
        (50, "息ぴったり！"),
        (50, "二人でし攻め！"),
    )),
    "last_pawn": ("surprised", (
        (60, "し、完売です！"),
        (40, "しが十枚出たよ！"),
    )),
    "royal_drawn": ("happy", (
        (50, "王を使わせたぞ！"),
        (50, "王が来たぞ！"),
    )),
    "partner_royal": ("nice", (
        (50, "いい仕事するねぇ！"),
        (50, "玉を引き出したね！"),
    )),
    "royal_block": ("nice", (
        (50, "ここは任せて！"),
        (50, "切り札だよ！"),
    )),
    "enemy_royals": ("surprised", (
        (50, "王と玉で攻めるの！？"),
        (50, "なんて豪快な！"),
    )),
    "partner_royal_win": ("happy", (
        (50, "豪快だねぇ！"),
        (50, "さすがの大技！"),
    )),
    "royal_pair": ("surprised", (
        (50, "ひゃ、100点！？"),
        (50, "王玉そろった！"),
    )),
    "own_lap": ("happy", (
        (50, "もう一丁！"),
        (50, "通った通った！"),
    )),
    "enemy_laps": ("surprised", (
        (50, "ちょっと待ってぇ！"),
        (50, "止まらないよぉ！"),
    )),
    "partner_save": ("nice", (
        (50, "助かったぁ～！"),
        (50, "ナイスストップ！"),
    )),
    "own_save": ("thinking", (
        (50, "危ない危ない！"),
        (50, "なんとか止めた！"),
    )),
    "enemy_pair_reach": ("surprised", (
        (50, "大ピンチ！"),
        (50, "二人ともリーチ！？"),
    )),
    "team_reach": ("happy", (
        (50, "どっちが上がる！？"),
        (50, "二人でリーチ！"),
    )),
    "all_reach": ("surprised", (
        (50, "なんだこの勝負！"),
        (50, "全員リーチ！？"),
    )),
    "fed_enemy": ("sorry", (
        (50, "やっちゃった…"),
        (50, "そこだったかぁ…"),
    )),
    "fed_partner": ("smile", (
        (50, "作戦通り！"),
        (50, "相方に届いた！"),
    )),
    "ten_points": ("smile", (
        (50, "10点も大事！"),
        (50, "こつこつ10点！"),
    )),
    "partner_double": ("happy", (
        (50, "お見事～！"),
        (50, "相方、倍付けだ！"),
    )),
    "lead": ("happy", (
        (50, "ひっくり返した！"),
        (50, "逆転だ！"),
    )),
    "lost_lead": ("surprised", (
        (50, "そんなバナナ！"),
        (50, "逆転された～！"),
    )),
    "one_more": ("nice", (
        (50, "あと10点！"),
        (50, "ゴールが見えた！"),
    )),
    "decider": ("surprised", (
        (50, "運命の一局だ！"),
        (50, "両方140点！？"),
    )),
    "shutout": ("sorry", (
        (50, "海に帰ります…"),
        (50, "一点も取れず…"),
    )),
    "big_win": ("happy", (
        (50, "奇跡だぁ～！"),
        (50, "出世魚ですから！"),
    )),
    "match_win": ("happy", (
        (50, "相方のおかげです！"),
        (50, "二人で勝ったぞ！"),
    )),
    "match_loss": ("sorry", (
        (50, "次はもっと出世するぞ！"),
        (50, "また勝負しよう！"),
    )),
    "streak": ("happy", (
        (50, "大漁だぁ～！"),
        (50, "波に乗ってる！"),
    )),
    "enemy_streak": ("sorry", (
        (50, "さばかれてる…"),
        (50, "敵もノってるね！"),
    )),
    "big_loss": ("surprised", (
        (50, "刺身にされちゃう！"),
        (50, "大物が来たぁ！"),
    )),
    "thinking": ("thinking", (
        (50, "ちょっと考えさせて…"),
        (50, "うーん、悩むなぁ…"),
    )),
}


def choose(cue: str) -> str:
    roll = secrets.randbelow(100)
    for weight, text in LINES[cue][1]:
        if roll < weight:
            return text
        roll -= weight
    raise ValueError(f"Missing probability in Kanburi cue: {cue}")


def public_reaction(event, remaining_ms: int) -> dict:
    cue, expires, text = event
    # The deadline stays fixed while remaining_ms changes on every refresh.
    return {"id": round(expires * 1_000_000), "cue": cue, "face": LINES[cue][0],
            "text": text, "remaining_ms": remaining_ms}


def finish_cue(game, seat, partner, player, attack, effects, points, source):
    """Scores still reflect the start of this round when the last move is recorded."""
    ours = player in (seat, partner)
    if not game.get("practice_replay_active"):
        our_team, their_team = ("AC", "BD") if seat in ("A", "C") else ("BD", "AC")
        scores = game["total_team_score"]
        us, them = scores[our_team], scores[their_team]
        if ours and us + points >= 150:
            return "big_win" if our_team == game.get("kanburi_trailed_team") else "match_win"
        if not ours and them + points >= 150:
            return "shutout" if us == 0 else "match_loss"
        if "damadama_agari" in effects:
            return "royal_pair"
        if ours and us + points == 140:
            return "decider" if them == 140 else "one_more"
        if not ours and them + points == us == 140:
            return "decider"
        if ours and us < them < us + points:
            return "lead"
        if not ours and them < us < them + points:
            return "lost_lead"
        previous = (game.get("last_completed_kifu") or {}).get("winner")
        if previous == seat == player:
            return "streak"
        if not ours and previous and previous not in (seat, partner) and "baizuke" not in effects:
            return "enemy_streak"

    if "damadama_agari" in effects:
        return "royal_pair"
    if not ours and "baizuke" in effects:
        return "double_loss"
    if player == partner and "baizuke" in effects:
        return "partner_double"
    if player == seat:
        return "ten_points" if points == 10 else "win"
    if source == seat:
        return "fed_partner" if ours else "fed_enemy"
    if ours:
        return "partner_royal_win" if attack in ("8", "9") else "partner_win"
    return "big_loss" if points >= 50 else "loss"


def public_count(board, target):
    return sum(
        row["attack"].count(target)
        + sum(not hidden and piece == target
              for piece, hidden in zip(row["receive"], row["receive_hidden"]))
        for row in board.values()
    )


def placement_cue(board, seat, partner, player, action_type, attack, effects, source, busy):
    """Inspect only exposed pieces. More specific milestones can replace ordinary chatter."""
    own = player == seat
    ally = player == partner
    enemy = not (own or ally)
    row = board[player]
    attacks = [piece for piece in row["attack"] if piece]
    placed = attack
    if action_type == "receive":
        index = len(attacks)
        if row["receive_hidden"][index]:
            return None
        placed = row["receive"][index]

    if ally and "kakarigotae" in effects:
        return "echo"
    if placed == "1" and public_count(board, "1") == 10:
        return "last_pawn"
    if placed in ("8", "9"):
        if enemy and attack and attacks[-2:] in (["8", "9"], ["9", "8"]):
            return "enemy_royals"
        if public_count(board, "9" if placed == "8" else "8"):
            return "both_royals"

    if action_type == "receive":
        if (not enemy and source and source not in (seat, partner)
                and board[source]["attack"].count(None) == 1):
            return "own_save" if own else "partner_save"
        if placed in ("8", "9"):
            if own:
                return "royal_block"
            if enemy and source == seat and placed == "9":
                return "royal_drawn"
            if enemy and source == partner and placed == "8":
                return "partner_royal"

    if attack and len(attacks) == 3:
        ready = {s for s, r in board.items() if r["attack"].count(None) == 1}
        if len(ready) == 4:
            return "all_reach"
        if enemy and attacks == ["2"] * 3:
            return "three_lances"
        if attacks == ["1"] * 3 and not own:
            return "enemy_pawn_three" if enemy else "partner_pawn_three"
        if not enemy and {seat, partner} <= ready:
            return "team_reach"
        if enemy and len(ready - {seat, partner}) == 2:
            return "enemy_pair_reach"
        return "reach" if own else "partner_reach" if ally else "danger"

    if attack == "1" and not enemy:
        index = len(attacks) - 1
        if own and action_type == "attack" and not row["receive_hidden"][index] and row["receive"][index] == "1":
            return "pawn_return"
        if ally and attacks == ["1", "1"]:
            return "partner_pawn_two"
        other = [p for p in board[partner if own else seat]["attack"] if p]
        if other and other[-1] == "1":
            return "pawn_team"

    if busy:
        return None
    if placed in ("8", "9"):
        return "gyoku" if placed == "8" else "royal"
    if action_type == "receive":
        return "receive" if own else "nice" if ally else None
    if attack == "1" and not enemy:
        return "pawn"
    if len(attacks) == 2 and attacks[0] == attack:
        return "repeat"
    if own or ally:
        return "attack" if own else "cheer"
    return "watch" if len(attacks) == 1 else None


def lap_cue(board, seat, partner, attacker):
    if attacker == partner:
        return "partner_lap"
    if attacker == seat:
        return "own_lap"
    # A face-down placement before this attack means the previous one also went around.
    row = board[attacker]
    count = 4 - row["attack"].count(None)
    if count >= 2 and row["receive_hidden"][count - 1]:
        return "enemy_laps"
    return None
