const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const vm = require("node:vm");

const root = path.resolve(__dirname, "..");
const html = fs.readFileSync(path.join(root, "frontend/index.html"), "utf8");
const memberScript = fs.readFileSync(path.join(root, "frontend/member.js"), "utf8");

function element() {
  return {
    children: [],
    attributes: {},
    replaceChildren() { this.children = []; },
    setAttribute(key, value) { this.attributes[key] = value; },
    appendChild(child) { this.children.push(child); },
    append(...children) { this.children.push(...children); },
    addEventListener() {},
  };
}

async function check(member, gid, roomCount, lobbyCount = 7, options = {}) {
  const pickers = { chatStampPicker: element(), lobbyChatStampPicker: element(), memberKifuParking: element(), researchKifuPanel: element(), researchKifuAutoSave: element() };
  const context = vm.createContext({
    document: {
      querySelectorAll: () => [],
      getElementById: id => pickers[id],
      createElement: element,
    },
    fetch: async () => ({ ok: true, json: async () => ({ member }) }),
    uiText: text => text,
    buildChatStampVisual: () => element(),
    resetMemberKifuLibrary() {},
    sendChatStamp() {},
    gid,
    PRIVATE_ROOM_IDS: new Set(["private"]),
    MAIN_ROOM_IDS: new Set(["main"]),
    DEBUG_GID: "debug",
    SEAT_ORDER: ["A", "B", "C", "D"],
    mySeat: options.seat || "A",
    latestState: { is_started: options.started !== false },
    seatIsAi: () => false,
  });
  context.window = context;
  vm.runInContext(html.slice(html.indexOf("const CHAT_STAMP_DEFINITIONS"), html.indexOf("const CHAT_STAMP_ASSET_VERSION")), context);
  vm.runInContext(html.slice(html.indexOf("function initializeChatStampPickers()"), html.indexOf("function sendChatStamp(kind")), context);
  vm.runInContext(memberScript, context);
  // Let the initial asynchronous session request render its result.
  await new Promise(resolve => setImmediate(resolve));
  const centerOption = pickers.chatStampPicker.children.find(child => child.className === "chat-stamp-center-option");
  assert.equal(!!centerOption, !!options.center);
  if(centerOption) assert.equal(centerOption.children[0].type, "checkbox");
  assert.equal(pickers.chatStampPicker.children.filter(child => child.attributes['data-stamp-id']).length, roomCount);
  assert.equal(pickers.lobbyChatStampPicker.children.length, lobbyCount);
  for(const picker of [pickers.chatStampPicker, pickers.lobbyChatStampPicker]) {
    assert(picker.children.some(button => button.attributes['data-stamp-id'] === 'next'));
  }
  return context;
}

function checkCenterAnimation() {
  const timers = new Map();
  let nextTimer = 0;
  const images = [];
  const effects = element();
  const roundBanner = { hidden: true };
  const ordinary = [];
  const pixelDraws = [];
  const context = vm.createContext({
    SEAT_ORDER: ["A", "B", "C", "D"], mySeat: "B", latestState: {},
    isSpectator: () => false,
    document: {
      body: { classList: { contains: () => false } },
      getElementById: id => id === "roundStartBanner" ? roundBanner : effects,
      querySelector: () => null,
      createElement() {
        const bubble = {...element(), dataset: {}};
        bubble.remove = () => { effects.children = effects.children.filter(child => child !== bubble); };
        return bubble;
      },
    },
    Image: class {
      constructor() { images.push(this); }
    },
    performance: { now: () => 0 },
    setTimeout(callback, duration) {
      timers.set(++nextTimer, { callback, duration });
      return nextTimer;
    },
    clearTimeout(id) { timers.delete(id); },
    activeBoardSlotEffects: () => effects,
    chatStampDefinition: id => ({ id }),
    chatStampImageSrc: definition => `${definition.id}.png`,
    showBoardStamp: (seat, definition) => ordinary.push([seat, definition.id]),
    renderBoardPixel: () => pixelDraws.push(effects.children.length),
  });
  context.window = context;
  vm.runInContext(html.slice(html.indexOf("function getPhysToSeat()"), html.indexOf("const PIECE_LABEL")), context);
  vm.runInContext(html.slice(html.indexOf("const liveBoardStampIds"), html.indexOf("const CHAT_STAMP_SCROLL_FOLLOW_MS")), context);
  vm.runInContext(html.slice(html.indexOf("function centerBoardStampIsAllowed()"), html.indexOf("function showSpecialAnimation(")), context);

  const first = { id: 1, seat: "A", stamp_id: "nice", centered: true };
  const second = { id: 2, seat: "C", stamp_id: "thanks", centered: true };
  context.syncLiveBoardStamps([first, second, first, { id: 3, seat: "A", stamp_id: "sorry" }]);
  assert.equal(images.length, 2);
  images[0].onload();
  assert.equal(effects.children.length, 0);
  images[1].onload();
  assert.equal(effects.children[0].className, "live-board-center-stamp");
  assert.equal(effects.children[0].children[0].src, "thanks.png");
  assert.equal(effects.children[0].dataset.stampPhys, "B"); // C appears on B's right.
  for(const [viewer, direction] of Object.entries({A: "C", B: "B", C: "A", D: "D"})) {
    context.mySeat = viewer;
    assert.equal(context.getSeatToPhys().C, direction);
  }
  assert.deepEqual(ordinary, [["A", "sorry"]]);
  const timer = timers.get(nextTimer);
  assert.equal(timer.duration, 2000);
  timer.callback();
  assert.equal(effects.children.length, 0);
  assert.deepEqual(pixelDraws, [1, 0]);

  context.syncLiveBoardStamps([{ ...first, id: 4 }]);
  context.resetLiveBoardFeedback();
  images[2].onload();
  assert.equal(effects.children.length, 0);
  roundBanner.hidden = false;
  context.syncLiveBoardStamps([{ ...second, id: 5 }]);
  assert.equal(images.length, 3);
}

async function checkNextStampAnimation() {
  const timers = [];
  const loaded = [];
  const drawn = [];
  const context = vm.createContext({
    window: {},
    Image: class {
      set src(url) {
        this.url = url;
        loaded.push(url);
        this.onload();
      }
      get src() { return this.url; }
    },
    setTimeout(callback, duration) {
      assert.equal(duration, 180);
      timers.push(callback);
    },
  });
  vm.runInContext(html.slice(html.indexOf("const CHAT_STAMP_DEFINITIONS"), html.indexOf("let desktopRoomChatHeightObserver")), context);
  vm.runInContext(html.slice(html.indexOf("function chatStampDefinition("), html.indexOf("function buildChatStampVisual(")), context);
  const definition = context.chatStampDefinition("next");

  let active = true;
  context.playChatStampAnimation(definition, frame => drawn.push(frame.src), () => active);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(loaded.length, 6);
  assert.equal(drawn.length, 1);
  for(let index = 1; index < 6; index++) {
    assert.equal(timers.length, 1);
    timers.shift()();
  }
  assert.equal(timers.length, 0);
  assert.deepEqual(drawn, loaded);
  for(const url of loaded) {
    assert(fs.existsSync(path.join(root, "frontend", url.split("?")[0].replace("/static/", ""))));
  }

  const replayed = [];
  context.playChatStampAnimation(definition, frame => replayed.push(frame.src), () => active);
  await new Promise(resolve => setImmediate(resolve));
  active = false;
  timers.shift()();
  assert.equal(timers.length, 0);
  assert.deepEqual(replayed, [loaded[0]]);
  assert.equal(loaded.length, 6);

  context.window.matchMedia = () => ({matches: true});
  context.playChatStampAnimation(definition, () => assert.fail("Reduced motion must keep the stamp still"), () => true);
  await new Promise(resolve => setImmediate(resolve));
}

async function checkCanvasStampBubble() {
  const moduleUrl = pathToFileURL(path.join(root, "frontend/scoreStamp.js"));
  const {drawScoreStampBubble} = await import(moduleUrl);
  const points = [];
  const draws = [];
  const context = {
    beginPath() {}, roundRect() {}, fill() {}, closePath() {},
    moveTo() {}, lineTo(...coords) { points.push(coords); },
    drawImage(_image, ...bounds) { draws.push(bounds); },
  };
  const stamp = {seat: "C", image: {naturalWidth: 100, naturalHeight: 50}};
  for(const [side, tip] of Object.entries({A: [60, 88], B: [116, 50], C: [60, 12], D: [4, 50]})) {
    points.length = 0;
    drawScoreStampBubble(context, stamp, {[side]: "C"}, 10, 18, 100, 64, 6);
    assert.deepEqual(points[0], tip);
  }
  assert(draws.every(bounds => bounds.join(",") === "13,26.5,94,47"));
}

(async () => {
  await check(null, "main", 7);
  const paid = { paid_active: true, must_change_password: false, paid_until: null };
  await check(paid, "main", 11, 11, { center: true });
  await check(paid, "main", 11, 11, { seat: "W" });
  await check(paid, "main", 11, 11, { started: false });
  await check({ ...paid, must_change_password: true }, "main", 7);
  await check({ ...paid, paid_active: false }, "main", 7);
  await check({ ...paid, paid_until: "2000-01-01" }, "main", 7);
  await check({ paid_active: false, is_operator: true, must_change_password: false }, "main", 12, 12);
  await check(null, "private", 11);
  await check(null, "debug", 11);
  const context = await check(paid, "main", 11, 11, { center: true });
  context.fetch = async () => ({ ok: true, json: async () => ({ member: null }) });
  await context.goitaMembers.refresh();
  assert.equal(context.document.getElementById("chatStampPicker").children.length, 7);
  assert.equal(context.document.getElementById("lobbyChatStampPicker").children.length, 7);
  checkCenterAnimation();
  await checkNextStampAnimation();
  await checkCanvasStampBubble();
  console.log("Member stamp UI and center animation scenarios passed");
})().catch(error => { console.error(error); process.exitCode = 1; });
