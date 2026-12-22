(() => {
  const byId = id => document.getElementById(id);
  const seats = ["A", "B", "C", "D"];
  const pieces = {1:"し", 2:"香", 3:"馬", 4:"銀", 5:"金", 6:"角", 7:"飛", 8:"玉", 9:"王"};
  const sides = [
    {area:"bottom", angle:0, receive:[[3,7],[4,7],[5,7],[6,7]], attack:[[3,8],[4,8],[5,8],[6,8]]},
    {area:"right", angle:-90, receive:[[7,6],[7,5],[7,4],[7,3]], attack:[[8,6],[8,5],[8,4],[8,3]]},
    {area:"top", angle:180, receive:[[6,2],[5,2],[4,2],[3,2]], attack:[[6,1],[5,1],[4,1],[3,1]]},
    {area:"left", angle:90, receive:[[2,3],[2,4],[2,5],[2,6]], attack:[[1,3],[1,4],[1,5],[1,6]]},
  ];
  const copy = {
    ja: {
      title:"みんなの一手", note:"※ ごいたAIがよりよい一手を選べるよう、みなさんの意見を集めています。「みんなの一手」で選んだ手や、その理由を、AIの判断基準を見直す参考にします。",
      prompt:"この手駒の配置なら、あなたはどう打ちますか？", board:"判断直前の盤面", history:"ここまでの手順",
      attack:"攻め駒", receive:"受けるかパスするか", block:"伏せ駒", pass:"パス", hidden:"伏せる", dealer:"親",
      choose:"選択してください", reason:"理由（任意）", send:"回答を送る", update:"回答を更新する",
      saved:"回答を保存しました。", answered:"回答済み", error:"通信に失敗しました。", loading:"読み込んでいます。", back:"一覧に戻る", close:"閉じる",
      attacked:piece => `${piece}で攻める`, received:piece => `${piece}で受ける`, covered:piece => `${piece}を伏せる`,
    },
    en: {
      title:"Your Goita Move", note:"Help our Goita AI choose better moves. We use your choices and reasons when reviewing how the AI makes decisions.",
      prompt:"How would you play with these hands?", board:"Board before the decision", history:"Moves so far",
      attack:"Attack piece", receive:"Receive or pass", block:"Piece to hide", pass:"Pass", hidden:"Hide a piece", dealer:"Dealer",
      choose:"Choose an option", reason:"Reason (optional)", send:"Submit answer", update:"Update answer",
      saved:"Answer saved.", answered:"Answered", error:"Could not connect.", loading:"Loading…", back:"Back to list", close:"Close",
      attacked:piece => `Attack with ${piece}`, received:piece => `Receive with ${piece}`, covered:piece => `Hide ${piece}`,
    },
    zh: {
      title:"大家的一手", note:"欢迎分享你的下法，帮助ごいた AI 选择更好的走法。你的选择和理由将用于改进 AI 的判断标准。",
      prompt:"看到这样的手牌，你会怎么下？", board:"出手前的棋盘", history:"此前的走法",
      attack:"进攻棋子", receive:"接棋或跳过", block:"伏棋", pass:"跳过", hidden:"伏一枚棋", dealer:"庄家",
      choose:"请选择", reason:"理由（选填）", send:"提交回答", update:"更新回答",
      saved:"回答已保存。", answered:"已回答", error:"连接失败。", loading:"正在加载…", back:"返回列表", close:"关闭",
      attacked:piece => `用${piece}进攻`, received:piece => `用${piece}接棋`, covered:piece => `伏下${piece}`,
    },
  };
  const language = () => window.goitaI18n?.getLanguage() || "ja";
  const ui = () => copy[language()] || copy.ja;
  const title = item => item.title[language()] || item.title.ja;

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  async function request(path, body) {
    const options = {credentials:"same-origin", cache:"no-store", headers:{"X-Goita-Member":"1"}};
    if (body) {
      options.method = "POST";
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    const response = await fetch(path, options);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(language() === "ja" && typeof data.detail === "string" ? data.detail : ui().error);
    return data;
  }

  function positionBoard(item) {
    const layout = element("div", null, "one-move-position");
    const board = element("div", null, "one-move-board");
    board.setAttribute("aria-label", ui().board);
    layout.append(board);
    const offset = seats.indexOf(item.turn);
    sides.forEach((side, index) => {
      const seat = seats[(index + offset) % 4];
      const hand = element("section", null, "one-move-hand");
      hand.style.gridArea = side.area;
      const label = `${seat === item.turn ? "▶ " : ""}${seat}${seat === item.dealer ? ` · ${ui().dealer}` : ""}`;
      hand.append(element("strong", label));
      const cards = element("div", null, "one-move-hand-cards");
      item.hands[seat].forEach(piece => cards.append(element("span", pieces[piece])));
      hand.append(cards);
      layout.append(hand);
      for (const type of ["receive","attack"]) {
        item.board[seat][type].forEach((entry, index) => {
          const [column, row] = side[type][index];
          const piece = type === "attack" ? entry.piece : entry;
          const slot = element("div", null, "one-move-slot");
          slot.style.gridArea = `${row} / ${column}`;
          const tile = element("span", pieces[piece], piece ? "one-move-tile" : "one-move-tile facedown");
          if (!piece) tile.setAttribute("aria-label", ui().hidden);
          tile.style.transform = `rotate(${side.angle}deg)`;
          slot.append(tile);
          if (type === "attack") slot.append(element("small", entry.number, "one-move-order"));
          board.append(slot);
        });
      }
    });
    if (item.target) board.append(element("span", ui().attacked(pieces[item.target]), "one-move-target"));
    return layout;
  }

  function previousMoves(item) {
    const detail = element("details", null, "one-move-history");
    detail.append(element("summary", ui().history));
    const list = element("ol");
    item.history.forEach(([seat, kind, receive, attack]) => {
      const label = kind === "pass" ? ui().pass : kind === "receive" ? ui().received(pieces[receive])
        : (kind === "attack_after_block" ? ui().hidden + " → " : "") + ui().attacked(pieces[attack]);
      list.append(element("li", `${seat}　${label}`));
    });
    detail.append(list);
    return detail;
  }

  function answerLabel(item, choice) {
    if (!choice) return "";
    if (choice.first === "pass") return ui().pass;
    const attack = ui().attacked(pieces[choice.attack]);
    if (item.mode === "attack") return attack;
    const first = item.mode === "receive" ? ui().received(pieces[choice.first]) : ui().covered(pieces[choice.first]);
    return first + " → " + attack;
  }

  function choiceOptions(select, values, format) {
    select.replaceChildren(new Option(ui().choose, ""), ...values.map(value => new Option(format(value), value)));
  }

  function makeBallot(item, saved, send) {
    const form = element("form", null, "one-move-ballot");
    const first = element("select");
    first.required = true;
    const firstLabel = element("label", ui()[item.mode]);
    firstLabel.append(first);
    form.append(firstLabel);
    const follow = element("select");
    const followLabel = element("label", ui().attack);
    followLabel.append(follow);
    form.append(followLabel);
    const key = choice => item.mode === "attack" ? choice.attack : choice.first;
    const savedChoice = item.choices.find(choice => choice.id === saved?.choice);
    const firstValues = [...new Set(item.choices.map(key))];
    const firstText = value => value === "pass" ? ui().pass : item.mode === "receive"
      ? ui().received(pieces[value]) : pieces[value];
    choiceOptions(first, firstValues, firstText);

    function updateFollow(attack = "") {
      followLabel.hidden = item.mode === "attack" || !first.value || first.value === "pass";
      follow.required = !followLabel.hidden;
      follow.disabled = followLabel.hidden;
      if (!followLabel.hidden) {
        const values = item.choices.filter(choice => key(choice) === first.value).map(choice => choice.attack);
        choiceOptions(follow, values, value => pieces[value]);
        follow.value = attack;
      }
    }
    first.value = savedChoice ? key(savedChoice) : "";
    updateFollow(savedChoice?.attack || "");
    first.addEventListener("change", () => updateFollow());

    const reason = element("textarea");
    reason.rows = 3;
    reason.maxLength = 600;
    reason.value = saved?.reason || "";
    const reasonLabel = element("label", ui().reason);
    reasonLabel.append(reason);
    const submit = element("button", saved ? ui().update : ui().send);
    submit.type = "submit";
    const status = element("p", null, "one-move-answer-status");
    status.setAttribute("role","status");
    form.append(reasonLabel, submit, status);
    form.addEventListener("submit", async event => {
      event.preventDefault();
      const choice = item.choices.find(option => key(option) === first.value
        && (followLabel.hidden || option.attack === follow.value));
      if (!choice || submit.disabled) return;
      submit.disabled = true;
      status.textContent = "";
      try {
        await send({choice:choice.id, reason:reason.value});
        submit.textContent = ui().update;
        status.textContent = ui().saved;
      } catch (error) {
        status.textContent = error.message;
      } finally {
        submit.disabled = false;
      }
    });
    return form;
  }

  const opener = byId("lobbyOneMoveOpen");
  if (opener) {
    const dialog = byId("oneMoveDialog");
    const heading = byId("oneMoveTitle");
    const body = byId("oneMoveBody");
    const back = byId("oneMoveBack");
    let questions = [];
    let answers = {};
    let selected = null;
    let revision = 0;

    function render() {
      heading.textContent = ui().title;
      back.hidden = !selected;
      body.replaceChildren();
      if (!selected) {
        const list = element("ul", null, "one-move-question-list");
        questions.forEach(item => {
          const li = element("li");
          const open = element("button", title(item));
          open.type = "button";
          open.addEventListener("click", () => {
            selected = item;
            render();
            back.focus({preventScroll:true});
          });
          li.append(open);
          if (answers[item.id]) li.append(element("small", ui().answered));
          list.append(li);
        });
        body.append(element("p", ui().note), list);
      } else {
        const item = selected;
        const ballot = makeBallot(item, answers[item.id], async answer => {
          const result = await request(`/api/one-move/${item.id}`, answer);
          answers[item.id] = result.answer;
        });
        body.append(element("h3", title(item)), element("p", ui().prompt), positionBoard(item),
                    previousMoves(item), ballot);
      }
      dialog.scrollTop = 0;
    }
    opener.textContent = ui().title;
    opener.addEventListener("click", async () => {
      selected = null;
      back.hidden = true;
      back.setAttribute("aria-label", ui().back);
      byId("oneMoveClose").setAttribute("aria-label", ui().close);
      heading.textContent = ui().title;
      body.replaceChildren(element("p", ui().loading));
      dialog.showModal();
      const current = ++revision;
      try {
        const data = await request("/api/one-move");
        if (current !== revision || !dialog.open) return;
        questions = data.questions;
        answers = data.answers;
        render();
      } catch (error) {
        if (current === revision && dialog.open) body.replaceChildren(element("p", error.message));
      }
    });
    back.addEventListener("click", () => {
      selected = null;
      render();
      body.querySelector("button")?.focus({preventScroll:true});
    });
    dialog.addEventListener("close", () => { revision += 1; });
    window.addEventListener("goita-language-change", () => { opener.textContent = ui().title; });
  }

  const selector = byId("oneMoveAdminQuestion");
  if (selector) {
    const status = byId("oneMoveAdminStatus");
    const body = byId("oneMoveAdminResults");
    const next = byId("oneMoveAdminNext");
    const previous = byId("oneMoveAdminPrevious");
    let questions = [];
    let revision = 0;
    let offset = 0;
    async function results(page = 0) {
      const item = questions.find(question => question.id === selector.value);
      if (!item) return;
      const current = ++revision;
      status.textContent = ui().loading;
      body.replaceChildren();
      next.disabled = previous.disabled = true;
      try {
        const data = await request(`/admin/api/one-move/${item.id}?offset=${page}`);
        if (current !== revision) return;
        const votes = element("ul");
        const ordered = item.choices.filter(choice => data.counts[choice.id])
          .sort((a, b) => data.counts[b.id] - data.counts[a.id]);
        ordered.forEach(choice => votes.append(element("li", `${answerLabel(item, choice)}　${data.counts[choice.id]}票`)));
        body.append(positionBoard(item), previousMoves(item), element("h3", `回答 ${data.total}件`), votes);
        data.comments.forEach(comment => {
          const card = element("article", null, "one-move-comment");
          card.append(element("strong", answerLabel(item, item.choices.find(choice => choice.id === comment.choice))),
                      element("p", comment.reason));
          body.append(card);
        });
        if (!data.comments.length) body.append(element("p", "理由の記入はありません。"));
        offset = page;
        next.disabled = !data.more;
        previous.disabled = offset === 0;
        status.textContent = "";
      } catch (error) {
        if (current === revision) status.textContent = error.message;
      }
    }
    async function load() {
      const current = ++revision;
      const selected = selector.value;
      selector.disabled = true;
      next.disabled = previous.disabled = true;
      body.replaceChildren();
      status.textContent = ui().loading;
      try {
        const data = await request("/admin/api/one-move");
        if (current !== revision) return;
        questions = data.questions;
        selector.replaceChildren(...questions.map(question => new Option(title(question), question.id)));
        if (questions.some(question => question.id === selected)) selector.value = selected;
        selector.disabled = false;
        await results();
      } catch (error) {
        if (current === revision) {
          selector.disabled = false;
          status.textContent = error.message;
        }
      }
    }
    selector.addEventListener("change", () => results());
    byId("oneMoveAdminRefresh").addEventListener("click", load);
    next.addEventListener("click", () => results(offset + 50));
    previous.addEventListener("click", () => results(Math.max(0, offset - 50)));
    window.goitaOneMoveAdmin = {load};
  }
})();
