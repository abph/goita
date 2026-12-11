import * as THREE from "./three.module.min.js";

const SEATS = [
  ["A", 0, 1.35, 0], ["B", 1.52, 0, Math.PI / 2],
  ["C", 0, -1.35, Math.PI], ["D", -1.52, 0, -Math.PI / 2],
];
const ROOM_HALF_WIDTH = 6.15;
const BOARD_WIDTH = 1.62;
const AD_COLORS = {
  standard: "#fffaf0", blue: "#eef6ff", green: "#eef9f1", orange: "#fff3e5",
  pink: "#fff0f4", gray: "#f3f5f7",
};
const MOVEMENT_KEYS = new Set(["KeyW", "KeyA", "KeyS", "KeyD"]);
const ROWS_PER_COLUMN = 10;
const ROWS_PER_PAGE = ROWS_PER_COLUMN * 2;
// Shared canvas coordinates for painting titles and picking them with the reticle.
const BULLETIN = { x: 28, y: 126, width: 552, height: 62, step: 72, notesY: 562, lines: 4 };
const KIFU_SEAT_LABELS = [["A", 4, 5.5], ["B", 5.5, 4], ["C", 4, 2.5], ["D", 2.5, 4]];
const KIFU_SEAT_ROTATIONS = new Map(SEATS.map(([seat, , , rotation]) => [seat, -rotation]));

function signText(context, value, x, y, width) {
  let text = String(value ?? "");
  if (context.measureText(text).width > width) {
    const characters = Array.from(text);
    do { characters.pop(); }
    while (characters.length && context.measureText(characters.join("") + "…").width > width);
    text = characters.join("") + "…";
  }
  context.fillText(text, x, y);
}

function wrapSignLines(context, text, width) {
  const lines = [];
  for (const paragraph of text.split(/\r?\n/)) {
    let line = "";
    for (const ch of paragraph) {
      if (line && context.measureText(line + ch).width > width) {
        lines.push(line);
        line = "";
      }
      line += ch;
    }
    lines.push(line);
  }
  return lines;
}

export class HallScene {
  constructor(canvas, { onActivate, onAim, onLockChange, onLockError, onChat }) {
    this.canvas = canvas;
    this.onActivate = onActivate;
    this.onAim = onAim;
    this.onLockChange = onLockChange;
    this.onLockError = onLockError;
    this.onChat = onChat;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "low-power" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.camera = new THREE.PerspectiveCamera(58, 1, 0.08, 75);
    this.raycaster = new THREE.Raycaster();
    this.keys = new Set();
    this.yaw = Math.PI;
    this.pitch = -0.16;
    this.eyeHeight = 2.05;
    this.sitting = null;
    this.walkers = new Map();
    this.walkerRows = [];
    this.seatedDrag = null;
    this.locked = false;
    this.playerPage = 0;
    this.bulletinHover = -1;
    this.notePage = 0;
    this.frame = 0;
    this.lastTime = 0;
    this.reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.events = new AbortController();
    const options = { signal: this.events.signal };
    canvas.addEventListener("click", event => {
      if (this.sitting || event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey) return;
      if (this.locked) this.activateAim();
      else void this.lock();
    }, options);
    canvas.addEventListener("contextmenu", event => {
      if (this.sitting) event.preventDefault();
    }, options);
    canvas.addEventListener("pointerdown", event => this.startSeatedDrag(event), options);
    canvas.addEventListener("pointermove", event => this.moveSeatedDrag(event), options);
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
      canvas.addEventListener(type, event => {
        if (event.pointerId === this.seatedDrag?.id) this.endSeatedDrag();
      }, options);
    }
    document.addEventListener("pointerlockchange", () => this.syncLock(), options);
    document.addEventListener("pointerlockerror", () => this.onLockError(), options);
    document.addEventListener("mousemove", event => this.look(event), options);
    document.addEventListener("keydown", event => this.keyDown(event), options);
    document.addEventListener("keyup", event => this.keys.delete(event.code), options);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) this.unlock();
    }, options);
    window.addEventListener("blur", () => this.unlock(), options);
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
  }

  setRooms(rooms, panels, snapshots) {
    const roomKey = rooms.map(room => room.id).join("|");
    const layoutChanged = this.roomKey !== roomKey;
    if (layoutChanged) {
      this.disposeModels();
      this.roomKey = roomKey;
      this.build(rooms);
      this.walkers.clear();
      this.setWalkers(this.walkerRows);
    }
    this.panelData = panels;
    this.paintPanels();
    this.paintNameplate(this.avatarName, panels.localName);
    for (const room of rooms) {
      const table = this.tables.get(room.id);
      table.board.material = room.started ? this.materials.liveBoard : this.materials.board;
      this.paintSign(table.sign, room.title, [], "", true);
      for (const [seat] of SEATS) {
        const chair = table.seats.get(seat);
        const status = room.seats[seat];
        chair.cushion.material = status === "empty" ? this.materials.free : this.materials.occupied;
        chair.player.visible = status === "human";
        chair.robot.visible = status === "ai";
        this.paintNameplate(chair.nameplate, status === "human" ? room.avatarNames?.[seat] : "");
      }
    }
    this.setBoards(snapshots, false);
    if (layoutChanged) this.resize();
    else this.draw();
  }

  build(rooms) {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xdce5e2);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x637a77, 2.2));
    const light = new THREE.DirectionalLight(0xfff4de, 2);
    light.position.set(-5, 12, 9);
    this.scene.add(light);
    const palette = {
      floor: 0x85918e, seam: 0x788883, wall: 0xf0efea, frame: 0xc8ceca,
      ceiling: 0xe3e2d9, light: 0xfffaf1,
      glass: 0x99bdcb, blind: 0xe3d9c3, table: 0xcbd2cf, leg: 0x647273,
      free: 0xc6a467, occupied: 0x61787b, board: 0xbe8e56, liveBoard: 0xd6a059,
      boardCenter: 0xf4dcaa, panel: 0x3e6269, whiteboard: 0xf8f8eb, door: 0xb1a58c,
      mat: 0x72837f, suit: 0x205565, shoes: 0x3c3630, face: 0xf1c095, hair: 0x3a3128,
      playerSuit: 0x784c37, robotShell: 0x9aaeb8, robotTrim: 0x506785, robotEyes: 0x5cdeef,
      tile: 0xf1c688, tileBack: 0xe0b87b,
      tileCurrent: 0xffe195, turn: 0x31a398, seatedFace: 0xf1c095, seatedHair: 0x3a3128,
    };
    this.materials = Object.fromEntries(Object.entries(palette).map(
      ([name, color]) => [name, new THREE.MeshStandardMaterial({ color, roughness: 0.84 })],
    ));
    this.materials.ceiling.emissive.set(0x78756b);
    this.materials.light.emissive.set(0xa9a396);
    this.materials.robotEyes.emissive.set(0x237d8a);
    this.depth = Math.max(18.8, Math.ceil(rooms.length / 2) * 5.6 + 7.6);
    this.tables = new Map();
    this.targets = [];
    this.obstacles = [];
    this.panels = new Map();
    this.signs = [];
    this.tileFaces = new Map();
    this.pieceAnimations = new Map();
    this.tileGeometry = new THREE.BoxGeometry(0.158, 0.048, 0.168);
    this.faceGeometry = new THREE.PlaneGeometry(0.158, 0.168);
    this.turnGeometry = new THREE.RingGeometry(0.32, 0.39, 24);
    const back = -this.depth / 2;
    const width = ROOM_HALF_WIDTH * 2;
    this.box(this.scene, [width, 0.16, this.depth], [0, -0.081, 0], "floor");
    for (let x = -4; x <= 4; x += 2) {
      this.box(this.scene, [0.018, 0.008, this.depth], [x, 0.003, 0], "seam");
    }
    for (const z of [back, -back]) {
      this.box(this.scene, [width, 3.2, 0.22], [0, 1.6, z], "wall");
    }
    for (const x of [-ROOM_HALF_WIDTH, ROOM_HALF_WIDTH]) {
      this.box(this.scene, [0.18, 3.2, this.depth], [x, 1.6, 0], "wall");
    }
    this.box(this.scene, [width, 0.16, this.depth], [0, 3.26, 0], "ceiling");
    for (const x of [-3.6, 0, 3.6]) {
      this.box(this.scene, [0.21, 0.07, this.depth - 1.6], [x, 3.14, 0], "light");
    }
    const entrance = -back;
    this.box(this.scene, [1.71, 2.48, 0.14], [0, 1.24, entrance - 0.14], "leg");
    this.box(this.scene, [1.59, 2.39, 0.10], [0.01, 1.215, entrance - 0.24], "door");
    this.box(this.scene, [3.34, 0.12, 0.13], [0.80, 2.52, entrance - 0.22], "leg");
    this.box(this.scene, [1.70, 0.022, 0.22], [0, 0.013, entrance - 0.26], "frame");
    this.box(this.scene, [0.13, 0.29, 0.018], [-0.61, 1.11, entrance - 0.30], "frame");
    this.box(this.scene, [0.076, 0.22, 0.012], [-0.61, 1.11, entrance - 0.314], "leg");
    for (const x of [-4.02, 0, 4.02]) {
      this.box(this.scene, [3.75, 1.65, 0.12], [x, 2.19, back + 0.16], "frame");
      this.box(this.scene, [3.53, 1.42, 0.14], [x, 2.19, back + 0.23], "glass");
      for (let slat = 0; slat < 4; slat++) {
        this.box(this.scene, [3.52, 0.12, 0.18], [x, 2.86 - slat * 0.17, back + 0.31], "blind");
      }
    }
    const wallPanels = [
      ["players", [0, 1.57, back + 0.51], 0, [5.8, 2.65], [1660, 760]],
      ["bulletin", [-ROOM_HALF_WIDTH + 0.13, 1.60, back + 3.4], Math.PI / 2, [3.85, 2.42], [1280, 806]],
      ["discord", [-ROOM_HALF_WIDTH + 0.13, 1.60, back + 7.65], Math.PI / 2, [3.1, 2.18], [1024, 720]],
      ["ad", [ROOM_HALF_WIDTH - 0.13, 1.60, -back - 3.75], -Math.PI / 2, [3.45, 2.24]],
      ["recruitment", [ROOM_HALF_WIDTH - 0.13, 1.60, -back - 7.1], -Math.PI / 2, [2.65, 2.24]],
    ];
    for (const [kind, position, rotation, dimensions, resolution] of wallPanels) {
      const sign = this.sign(position, dimensions, false, resolution);
      sign.mesh.rotation.y = rotation;
      this.bind(sign.mesh, { kind });
      this.panels.set(kind, sign);
    }
    this.box(this.scene, [2.6, 0.028, 1.2], [0, 0.012, this.depth / 2 - 0.65], "mat");

    rooms.forEach((room, index) => this.table(room.id, index % 2 ? 3.02 : -3.02,
      back + 4.55 + 5.6 * Math.floor(index / 2)));
    this.avatar = new THREE.Group();
    this.box(this.avatar, [0.40, 0.45, 0.27], [0, 0.57, 0], "suit");
    this.box(this.avatar, [0.31, 0.32, 0.28], [0, 0.95, 0], "face");
    this.box(this.avatar, [0.34, 0.12, 0.31], [0, 1.13, 0], "hair");
    this.box(this.avatar, [0.10, 0.13, 0.06], [0, 0.96, 0.16], "face");
    this.legs = [-0.10, 0.10].map(x => this.box(this.avatar, [0.14, 0.35, 0.18], [x, 0.18, 0], "shoes"));
    // Share geometry across walkers, but keep the local fade effect separate.
    this.walkerTemplate = this.avatar.clone();
    for (const mesh of this.walkerTemplate.children) {
      const {suit, face, hair, playerSuit, seatedFace, seatedHair, leg} = this.materials;
      mesh.material = mesh.material === suit ? playerSuit : mesh.material === face ? seatedFace
        : mesh.material === hair ? seatedHair : leg;
    }
    this.avatarMaterials = [this.materials.suit, this.materials.face, this.materials.hair, this.materials.shoes];
    for (const material of this.avatarMaterials) material.transparent = true;
    this.avatar.position.set(0, 0, this.depth / 2 - 2.04);
    this.avatar.rotation.y = this.yaw;
    this.scene.add(this.avatar);
    this.avatarName = this.sign([0, 1.35, 0], [1.35, 0.21], true, [512, 80]);
    this.avatar.add(this.avatarName.mesh);
  }

  setWalkers(rows) {
    this.walkerRows = rows;
    const visible = new Set();
    for (const [id, name, x, z, yaw] of rows) {
      if (Math.abs(x) > ROOM_HALF_WIDTH || Math.abs(z) > this.depth / 2) continue;
      visible.add(id);
      let walker = this.walkers.get(id);
      if (!walker) {
        const body = this.walkerTemplate.clone();
        const legs = body.children.slice(-2);
        const label = this.sign([0, 1.35, 0], [1.35, 0.21], true, [512, 80]);
        body.add(label.mesh);
        this.paintNameplate(label, name);
        label.mesh.visible = Boolean(label.key);
        body.position.set(x, 0, z);
        body.rotation.y = yaw;
        this.scene.add(body);
        walker = {body, legs, label, x, z, yaw, start: null};
        this.walkers.set(id, walker);
      }
      if (walker.x === x && walker.z === z && walker.yaw === yaw) continue;
      const {position, rotation} = walker.body;
      const angle = yaw - rotation.y;
      walker.start = {
        time: performance.now(), x: position.x, z: position.z, yaw: rotation.y,
        turn: Math.atan2(Math.sin(angle), Math.cos(angle)),
      };
      Object.assign(walker, {x, z, yaw});
    }
    for (const [id, {body, label}] of this.walkers) {
      if (visible.has(id)) continue;
      this.scene.remove(body);
      this.walkers.delete(id);
      for (const sign of [label, body.chatBubble]) {
        if (!sign) continue;
        clearTimeout(sign.timer);
        this.signs.splice(this.signs.indexOf(sign), 1);
        sign.texture.dispose();
        sign.mesh.material.dispose();
      }
    }
    this.scheduleFrame();
  }

  animateWalkers(time) {
    for (const walker of this.walkers.values()) {
      const {body, legs, start, x, z, yaw} = walker;
      if (!start) continue;
      const progress = THREE.MathUtils.clamp((time - start.time) / 200, 0, 1);
      body.position.set(THREE.MathUtils.lerp(start.x, x, progress), 0, THREE.MathUtils.lerp(start.z, z, progress));
      body.rotation.y = progress === 1 ? yaw : start.yaw + start.turn * progress;
      const walking = progress < 1 && (start.x !== x || start.z !== z);
      legs.forEach((leg, i) => {
        leg.rotation.x = walking && !this.reduceMotion ? Math.sin(time / 77 + i * Math.PI) * 0.52 : 0;
      });
      if (progress === 1) walker.start = null;
      else this.scheduleFrame();
    }
  }

  box(parent, size, position, name) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), this.materials[name]);
    mesh.position.set(...position);
    parent.add(mesh);
    return mesh;
  }

  bind(mesh, target) {
    mesh.userData.target = target;
    this.targets.push(mesh);
  }

  table(id, x, z) {
    const tableTarget = { kind: "table", id };
    this.box(this.scene, [4.15, 0.019, 3.4], [x, 0.009, z], "mat");
    const top = this.box(this.scene, [2.43, 0.12, 1.76], [x, 0.89, z], "table");
    this.bind(top, tableTarget);
    for (const dx of [-1.03, 1.03]) for (const dz of [-0.69, 0.69]) {
      this.box(this.scene, [0.09, 0.84, 0.09], [x + dx, 0.42, z + dz], "leg");
    }
    const board = this.box(this.scene, [BOARD_WIDTH, 0.14, BOARD_WIDTH], [x, 1.02, z], "board");
    const center = this.box(this.scene, [0.54, 0.01, 0.54], [x, 1.096, z], "boardCenter");
    this.bind(board, tableTarget);
    this.bind(center, tableTarget);
    this.obstacles.push([x, z, 1.45, 1.12]);
    const sign = this.sign([x, 2.71, z], [1.85, 0.32], true);
    this.bind(sign.mesh, tableTarget);
    const score = this.sign([x, 2.37, z], [1.43, 0.25], true);
    const tiles = new THREE.Group();
    tiles.position.set(x, 1.105, z);
    this.scene.add(tiles);
    const seats = new Map();
    for (const [seat, dx, dz, rotation] of SEATS) {
      const chair = new THREE.Group();
      chair.position.set(x + dx, 0, z + dz);
      chair.rotation.y = rotation;
      this.scene.add(chair);
      const cushion = this.box(chair, [0.52, 0.14, 0.48], [0, 0.46, 0], "free");
      const back = this.box(chair, [0.52, 0.44, 0.1], [0, 0.73, 0.2], "leg");
      for (const cx of [-0.19, 0.19]) for (const cz of [-0.16, 0.16]) {
        this.box(chair, [0.055, 0.4, 0.055], [cx, 0.2, cz], "leg");
      }
      const target = { kind: "seat", id, seat };
      this.bind(cushion, target);
      this.bind(back, target);
      const player = new THREE.Group();
      this.box(player, [0.35, 0.47, 0.24], [0, 0.74, -0.04], "playerSuit");
      this.box(player, [0.26, 0.28, 0.24], [0, 1.11, -0.1], "seatedFace");
      this.box(player, [0.28, 0.10, 0.26], [0, 1.27, -0.1], "seatedHair");
      const robot = new THREE.Group();
      this.box(robot, [0.38, 0.42, 0.28], [0, 0.74, -0.04], "robotTrim");
      this.box(robot, [0.32, 0.257, 0.26], [0, 1.10, -0.1], "robotShell");
      this.box(robot, [0.27, 0.11, 0.023], [0, 1.12, -0.24], "robotTrim");
      for (const side of [-1, 1]) {
        this.box(robot, [0.044, 0.035, 0.018], [side * 0.066, 1.12, -0.256], "robotEyes");
        this.box(robot, [0.057, 0.126, 0.14], [side * 0.183, 1.10, -0.1], "robotTrim");
      }
      this.box(robot, [0.026, 0.10, 0.026], [0, 1.267, -0.11], "robotTrim");
      this.box(robot, [0.052, 0.047, 0.052], [0, 1.32, -0.11], "robotEyes");
      const turn = new THREE.Mesh(this.turnGeometry, this.materials.turn);
      turn.rotation.x = -Math.PI / 2;
      turn.position.y = 0.024;
      turn.visible = false;
      const nameplate = this.sign([0, 1.52, -0.10], [1.35, 0.21], true, [512, 80]);
      chair.add(player, robot, turn, nameplate.mesh);
      seats.set(seat, { cushion, player, robot, turn, nameplate });
      this.obstacles.push([x + dx, z + dz, 0.43, 0.43]);
    }
    const turnMarker = this.sign([x, 1.77, z], [0.26, 0.26], true, [96, 96]);
    const marker = turnMarker.canvas.getContext("2d");
    marker.beginPath();
    marker.moveTo(8, 20);
    marker.lineTo(88, 20);
    marker.lineTo(48, 80);
    marker.closePath();
    marker.fillStyle = "#ffd958";
    marker.strokeStyle = "#213839";
    marker.lineWidth = 8;
    marker.fill();
    marker.stroke();
    turnMarker.mesh.material.transparent = true;
    turnMarker.mesh.material.depthWrite = false;
    turnMarker.texture.needsUpdate = true;
    const pass = this.sign([x, 1.72, z], [0.70, 0.20], true);
    this.tables.set(id, { board, seats, sign, score, turnMarker, pass, tiles, pieces: new Map(), round: null });
  }

  tileFace(label, current) {
    const key = `${label}:${current}`;
    if (this.tileFaces.has(key)) return this.tileFaces.get(key);
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 128;
    const context = canvas.getContext("2d");
    context.fillStyle = current ? "#ffe195" : "#f1c688";
    context.fillRect(0, 0, 128, 128);
    if (current) {
      context.strokeStyle = "#8b441e";
      context.lineWidth = 10;
      context.strokeRect(5, 5, 118, 118);
    }
    context.fillStyle = "#2e2114";
    context.font = "700 91px serif";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(label, 64, 67);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const face = new THREE.MeshBasicMaterial({ map: texture, toneMapped: false });
    this.tileFaces.set(key, face);
    return face;
  }

  setBoards(snapshots, redraw = true) {
    const byId = new Map((snapshots || []).map(snapshot => [snapshot.roomId, snapshot]));
    for (const [id, table] of this.tables) {
      const snapshot = byId.get(id);
      const round = snapshot?.isStarted ? snapshot.round : null;
      const pieces = round === null ? [] : snapshot.pieces;
      const action = snapshot?.lastPublicAction;
      if (round !== table.round) {
        clearTimeout(table.pass.timer);
        table.passSeat = null;
        table.passAt = null;
      }
      if (round !== null && !snapshot.finished && action?.type === "pass"
          && action.atMs !== table.passAt && table.seats.has(action.player)) {
        table.passAt = action.atMs;
        const remaining = 3500 - Math.max(0, Date.now() - action.atMs);
        if (remaining > 0) {
          clearTimeout(table.pass.timer);
          table.passSeat = action.player;
          this.paintSign(table.pass, this.panelData.passLabel, [], "", true);
          table.pass.timer = setTimeout(() => {
            table.passSeat = null;
            this.scheduleFrame();
          }, remaining);
        }
      }
      const key = JSON.stringify([round, snapshot?.turn, snapshot?.finished, snapshot?.scores, pieces]);
      if (key === table.boardKey) continue;
      const hadBoard = table.boardKey !== undefined;
      table.boardKey = key;
      const wanted = new Set(pieces.map(piece => piece.key));
      for (const [id, model] of table.pieces) {
        if (round !== table.round || !wanted.has(id)) {
          table.tiles.remove(model.root);
          this.pieceAnimations.delete(model.root);
          table.pieces.delete(id);
        }
      }
      for (const piece of pieces) {
        let model = table.pieces.get(piece.key);
        if (!model) {
          const root = new THREE.Group();
          const step = BOARD_WIDTH / 8;
          root.position.set((piece.col - 4.5) * step, 0, (piece.row - 4.5) * step);
          root.rotation.y = SEATS.find(([seat]) => seat === piece.phys)?.[3] || 0;
          const tile = new THREE.Mesh(this.tileGeometry, this.materials.tile);
          tile.position.y = 0.024;
          root.add(tile);
          const face = new THREE.Mesh(this.faceGeometry, this.materials.tile);
          face.position.y = 0.049;
          face.rotation.x = -Math.PI / 2;
          root.add(face);
          model = { root, tile, face };
          table.tiles.add(root);
          table.pieces.set(piece.key, model);
          if (hadBoard && !this.reduceMotion) {
            root.position.y = 0.26;
            this.pieceAnimations.set(root, performance.now());
          }
        }
        const current = piece.current && !piece.hidden;
        model.tile.material = piece.hidden ? this.materials.tileBack
          : current ? this.materials.tileCurrent : this.materials.tile;
        model.face.visible = !piece.hidden;
        if (model.face.visible) model.face.material = this.tileFace(piece.label, current);
      }
      for (const [seat, chair] of table.seats) {
        chair.turn.visible = round !== null && !snapshot.finished && snapshot.turn === seat;
      }
      table.turnSeat = round !== null && !snapshot.finished ? snapshot.turn : null;
      if (snapshot?.finished) table.passSeat = null;
      table.round = round;
      table.score.mesh.visible = round !== null;
      if (table.score.mesh.visible) {
        this.paintSign(table.score, `AC ${snapshot.scores.AC}  /  BD ${snapshot.scores.BD}`, [], "", true);
      }
    }
    if (this.pieceAnimations.size) this.scheduleFrame();
    if (redraw) this.draw();
  }

  sign(position, [width, height], floating, resolution = floating ? [640, 112] : [1024, 664]) {
    const canvas = document.createElement("canvas");
    [canvas.width, canvas.height] = resolution;
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const mesh = floating
      ? new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, toneMapped: false }))
      : new THREE.Mesh(new THREE.PlaneGeometry(width, height), new THREE.MeshBasicMaterial({ map: texture, toneMapped: false }));
    if (floating) mesh.scale.set(width, height, 1);
    mesh.position.set(...position);
    this.scene.add(mesh);
    const sign = { canvas, texture, mesh, key: "" };
    this.signs.push(sign);
    return sign;
  }

  paintSign(sign, title, rows, footer = "", floating = false) {
    const key = JSON.stringify([title, rows, footer]);
    if (sign.key === key) return;
    sign.key = key;
    const context = sign.canvas.getContext("2d");
    const { width, height } = sign.canvas;
    context.fillStyle = floating ? "#183f46" : "#f5f5ed";
    context.fillRect(0, 0, width, height);
    context.fillStyle = "#183f46";
    if (!floating) context.fillRect(0, 0, width, 110);
    context.fillStyle = "#fff";
    context.font = "700 62px system-ui, sans-serif";
    context.textBaseline = "middle";
    context.textAlign = floating ? "center" : "left";
    signText(context, title, floating ? width / 2 : 32, 57, width - 64);
    rows.forEach(([name, location], i) => {
      const y = 111 + i * 70;
      context.fillStyle = i % 2 ? "#e2ebe6" : "#f5f5ed";
      context.fillRect(0, y, width, 70);
      context.fillStyle = "#183f46";
      context.font = "600 47px system-ui, sans-serif";
      signText(context, name, 29, y + 35, location ? 420 : width - 60);
      if (location) {
        context.font = "40px system-ui, sans-serif";
        signText(context, location, 474, y + 35, width - 506);
      }
    });
    if (footer) {
      context.fillStyle = "#183f46";
      context.font = "35px system-ui, sans-serif";
      signText(context, footer, 30, 631, width - 60);
    }
    sign.texture.needsUpdate = true;
  }

  paintNameplate(sign, value) {
    const name = String(value ?? "").trim();
    if (sign.key === name) return;
    sign.key = name;
    if (!name) return;
    const {width, height} = sign.canvas;
    const context = sign.canvas.getContext("2d");
    context.clearRect(0, 0, width, height);
    context.font = "700 46px system-ui, sans-serif";
    const labelWidth = Math.min(width, context.measureText(name).width + 42);
    context.fillStyle = "#183f46e8";
    context.fillRect((width - labelWidth) / 2, 4, labelWidth, height - 8);
    context.fillStyle = "#fff";
    context.textAlign = "center";
    context.textBaseline = "middle";
    signText(context, name, width / 2, height / 2, width - 36);
    sign.mesh.material.transparent = true;
    sign.mesh.material.depthWrite = false;
    sign.texture.needsUpdate = true;
  }

  showChatBubble(roomId, seat, message) {
    const chair = this.tables?.get(roomId)?.seats.get(seat);
    if (chair) this.showBubble(chair, chair.player.parent, message);
  }

  showWalkerBubble(id, message) {
    const body = id === null ? this.avatar : this.walkers.get(id)?.body;
    if (body) this.showBubble(body, body, message);
  }

  showBubble(owner, parent, message) {
    if (!message) return;
    if (!owner.chatBubble) {
      const local = parent === this.avatar;
      owner.chatBubble = this.sign([0, local ? 1.72 : 1.94, -0.10],
        local ? [1.30, 0.39] : [1.92, 0.58], true, [660, 200]);
      parent.add(owner.chatBubble.mesh);
      owner.chatBubble.mesh.material.transparent = true;
      owner.chatBubble.mesh.material.depthWrite = false;
    }
    const bubble = owner.chatBubble;
    const {width, height} = bubble.canvas;
    const context = bubble.canvas.getContext("2d");
    context.clearRect(0, 0, width, height);
    context.font = "600 29px system-ui, sans-serif";
    const lines = [];
    let line = "";
    for (const character of message) {
      if (line && context.measureText(line + character).width > width - 48) {
        lines.push(line);
        line = "";
      }
      line += character;
    }
    if (line) lines.push(line);
    const rows = lines.slice(0, 4);
    const bubbleWidth = Math.max(105, Math.min(width - 4, 44 + Math.max(...rows.map(row => context.measureText(row).width))));
    const left = (width - bubbleWidth) / 2;
    const top = height - 20 - (rows.length * 37 + 21);
    context.fillStyle = "#fffdf6";
    context.strokeStyle = "#36565a";
    context.lineWidth = 3;
    context.beginPath();
    context.roundRect(left, top, bubbleWidth, height - 20 - top, 17);
    context.fill();
    context.stroke();
    context.beginPath();
    context.moveTo(width / 2 - 14, height - 21);
    context.lineTo(width / 2, height - 4);
    context.lineTo(width / 2 + 14, height - 21);
    context.fill();
    context.stroke();
    context.fillStyle = "#183f46";
    context.textBaseline = "middle";
    rows.forEach((row, index) => {
      signText(context, index === 3 && lines.length > 4 ? row + "…" : row, left + 20, top + 27 + index * 37, bubbleWidth - 40);
    });
    bubble.active = true;
    bubble.mesh.visible = true;
    bubble.texture.needsUpdate = true;
    clearTimeout(bubble.timer);
    bubble.timer = setTimeout(() => {
      bubble.active = false;
      bubble.mesh.visible = false;
      this.scheduleFrame();
    }, 8000);
    this.scheduleFrame();
  }

  paintPanels() {
    const { players, label, bulletin, noPlayers, nextPage, read, ad, adLabel, adOpen, recruitment, contact } = this.panelData;
    this.playerPages = Math.max(1, Math.ceil(players.length / ROWS_PER_PAGE));
    this.playerPage = Math.min(this.playerPage, this.playerPages - 1);
    const first = this.playerPage * ROWS_PER_PAGE;
    this.paintPlayers(this.panels.get("players"), label.players,
      players.length ? players.slice(first, first + ROWS_PER_PAGE) : [[noPlayers, ""]],
      this.playerPages > 1 ? `${this.playerPage + 1}/${this.playerPages}   ${nextPage}` : "");
    this.paintBulletin(this.panels.get("bulletin"), bulletin, read);
    this.paintAd(this.panels.get("ad"), ad, adLabel, adOpen);
    this.paintAd(this.panels.get("recruitment"), recruitment, adLabel, contact);
    this.paintDiscord(this.panels.get("discord"), this.panelData.discord);
  }

  paintDiscord(sign, poster) {
    const key = JSON.stringify(poster);
    if (sign.key === key) return;
    sign.key = key;
    const c = sign.canvas.getContext("2d");
    const gradient = c.createLinearGradient(0, 0, 1024, 720);
    gradient.addColorStop(0, "#363b95");
    gradient.addColorStop(1, "#6754d7");
    c.fillStyle = gradient;
    c.fillRect(0, 0, 1024, 720);
    c.strokeStyle = "#ffffff66";
    c.lineWidth = 3;
    c.strokeRect(18, 18, 988, 684);
    // Two speech balloons, with a little waveform in the foreground.
    for (const [x, y, side, fill] of [[442, 56, 1, "#a9abff"], [365, 97, -1, "#fff"]]) {
      c.fillStyle = fill;
      c.beginPath();
      c.roundRect(x, y, 208, 103, 38);
      c.moveTo(x + 104 + side * 38, y + 97);
      c.lineTo(x + 104 + side * 77, y + 123);
      c.lineTo(x + 104 + side * 69, y + 87);
      c.fill();
    }
    c.fillStyle = "#514bc4";
    [25, 48, 68, 39, 21].forEach((height, i) => c.fillRect(421 + i * 21, 149 - height / 2, 11, height));
    c.textAlign = "center";
    c.textBaseline = "middle";
    const line = (text, y, size, color = "#fff") => {
      c.fillStyle = color;
      c.font = `bold ${size}px system-ui, sans-serif`;
      c.fillText(text, 512, y, 930);
    };
    line(poster.title, 280, 65);
    line(poster.lines[0], 370, 41);
    line(poster.lines[1], 427, 41);
    line(poster.welcome, poster.voice ? 505 : 530, 45, "#ffea91");
    if (poster.voice) line(poster.voice, 563, 35, "#b9ffe1");
    c.fillStyle = "#fff";
    c.beginPath();
    c.roundRect(126, 610, 772, 66, 33);
    c.fill();
    line(poster.action, 643, 34, "#353982");
    sign.texture.needsUpdate = true;
  }

  paintPlayers(sign, title, rows, footer) {
    const key = JSON.stringify([title, rows, footer]);
    if (sign.key === key) return;
    sign.key = key;
    const {width, height} = sign.canvas;
    const context = sign.canvas.getContext("2d");
    context.fillStyle = "#f5f5ed";
    context.fillRect(0, 0, width, height);
    context.fillStyle = "#183f46";
    context.fillRect(0, 0, width, 103);
    context.textAlign = "left";
    context.textBaseline = "middle";
    context.fillStyle = "#fff";
    context.font = "700 62px system-ui, sans-serif";
    signText(context, title, 32, 53, width - 64);
    const column = width / 2;
    rows.forEach(([name, location], index) => {
      const x = index < ROWS_PER_COLUMN ? 0 : column;
      const y = 103 + (index % ROWS_PER_COLUMN) * 59;
      context.fillStyle = index % 2 ? "#e2ebe6" : "#f5f5ed";
      context.fillRect(x + 5, y, column - 10, 58);
      context.fillStyle = "#183f46";
      context.font = "600 42px system-ui, sans-serif";
      signText(context, name, x + 26, y + 30, location ? 380 : column - 52);
      if (location) {
        context.font = "36px system-ui, sans-serif";
        signText(context, location, x + 425, y + 30, column - 451);
      }
    });
    if (footer) {
      context.fillStyle = "#183f46";
      context.font = "36px system-ui, sans-serif";
      signText(context, footer, 28, height - 32, width - 56);
    }
    sign.texture.needsUpdate = true;
  }

  paintBulletin(sign, {title, rows, current, board, status, author, id, description}, footer) {
    if (sign.postId !== id) {
      sign.postId = id;
      this.notePage = 0;
    }
    const key = JSON.stringify([id, title, rows, current, board, status, author, description, footer,
      this.bulletinHover, this.notePage, this.panelData.nextPage]);
    if (sign.key === key) return;
    sign.key = key;
    const {width, height} = sign.canvas;
    const context = sign.canvas.getContext("2d");
    context.fillStyle = "#f5f5ed";
    context.fillRect(0, 0, width, height);
    context.fillStyle = "#183f46";
    context.fillRect(0, 0, width, 106);
    context.fillStyle = "#fff";
    context.textBaseline = "middle";
    context.textAlign = "left";
    context.font = "700 62px system-ui, sans-serif";
    signText(context, title, 30, 54, 590);
    context.font = "36px system-ui, sans-serif";
    signText(context, author, 630, 54, width - 660);
    const box = BULLETIN;
    context.font = "600 36px system-ui, sans-serif";
    rows.forEach((name, index) => {
      const y = box.y + index * box.step;
      context.fillStyle = index === this.bulletinHover ? "#ffe4a4" : index === current ? "#c9dfd8" : "#e7ede6";
      context.fillRect(box.x, y, box.width, box.height);
      if (index === current) {
        context.fillStyle = "#197063";
        context.fillRect(box.x, y, 10, box.height);
      }
      context.fillStyle = "#183f46";
      signText(context, name, box.x + 20, y + box.height / 2, box.width - 38);
    });
    const name = rows[current] || "";
    const fullTitle = context.measureText(name).width > box.width - 38 ? name : "";
    if (board) this.paintKifuBoard(context, board, 630, 134);
    context.fillStyle = "#183f46";
    context.font = "30px system-ui, sans-serif";
    const lines = wrapSignLines(context, status || [fullTitle, description].filter(Boolean).join("\n"), box.width);
    this.notePages = Math.max(1, Math.ceil(lines.length / box.lines));
    this.notePage = Math.min(this.notePage, this.notePages - 1);
    const start = this.notePage * box.lines;
    lines.slice(start, start + box.lines).forEach((line, i) => {
      context.fillText(line, box.x, (rows.length ? box.notesY : box.y) + 20 + i * 37);
    });
    if (this.notePages > 1) {
      context.fillStyle = "#197063";
      signText(context, `${this.notePage + 1}/${this.notePages}  ${this.panelData.nextPage}`, box.x, 730, box.width);
    }
    context.fillStyle = "#183f46";
    if (rows.length) signText(context, footer, 30, height - 30, width - 60);
    sign.texture.needsUpdate = true;
  }

  paintKifuBoard(context, {pieces, winner, round, scores, seats, aiSeats}, x, y) {
    const cell = 75;
    context.save();
    context.translate(x, y);
    context.fillStyle = "#faf6eb";
    context.fillRect(0, 0, cell * 8, cell * 8);
    context.strokeStyle = "#c8b59d";
    context.lineWidth = 2;
    context.setLineDash([5, 4]);
    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        context.strokeRect(col * cell + 2, row * cell + 2, cell - 4, cell - 4);
      }
    }
    context.setLineDash([]);
    context.textAlign = "center";
    for (const [side, col, row] of KIFU_SEAT_LABELS) {
      const seat = seats[side];
      context.save();
      context.translate(col * cell, row * cell);
      context.rotate(KIFU_SEAT_ROTATIONS.get(side));
      context.fillStyle = "#f4efdf";
      context.fillRect(-71, -33, 142, 66);
      context.strokeStyle = seat === winner ? "#c24f16" : "#8b5a2b";
      context.lineWidth = seat === winner ? 5 : 3;
      context.strokeRect(-71, -33, 142, 66);
      context.fillStyle = "#a40000";
      context.font = "700 31px sans-serif";
      context.fillText(aiSeats.includes(seat) ? seat + ":AI" : seat, 0, 0);
      context.restore();
    }
    context.fillStyle = "#f4efdf";
    context.fillRect(cell * 3, cell * 3, cell * 2, cell * 2);
    context.strokeStyle = "#8b5a2b";
    context.setLineDash([8, 5]);
    context.strokeRect(cell * 3 + 4, cell * 3 + 4, cell * 2 - 8, cell * 2 - 8);
    context.setLineDash([]);
    context.fillStyle = "#2b2b2b";
    context.font = "700 26px sans-serif";
    [round, ...scores].forEach((text, index) => context.fillText(text, cell * 4, cell * 4 + (index - 1) * 34));
    for (const piece of pieces) {
      context.save();
      context.translate((piece.col - 0.5) * cell, (piece.row - 0.5) * cell);
      context.rotate(KIFU_SEAT_ROTATIONS.get(piece.side));
      if (piece.highlighted) {
        context.fillStyle = "#fff2ae";
        context.fillRect(-36, -36, 72, 72);
        context.strokeStyle = "#d8620e";
        context.lineWidth = 6;
        context.strokeRect(-34, -34, 68, 68);
      }
      context.globalAlpha = piece.unused || piece.faceDown ? 0.42 : 1;
      context.fillStyle = piece.finalAttack ? "#f1c94c" : piece.unused ? "#ece6d8" : "#f5dfa1";
      context.beginPath();
      context.moveTo(0, -33);
      context.lineTo(26, -23);
      context.lineTo(29, 33);
      context.lineTo(-29, 33);
      context.lineTo(-26, -23);
      context.closePath();
      context.fill();
      context.fillStyle = piece.seat === "A" || piece.seat === "C" ? "#1f2b9c" : "#b62020";
      context.font = "700 41px serif";
      context.fillText(piece.label, 0, 6);
      context.restore();
    }
    // Paint after all tiles so the number stays visible across their shared edge.
    for (const piece of pieces) {
      if (!piece.moveNumber) continue;
      context.save();
      context.translate((piece.col - 0.5) * cell, (piece.row - 0.5) * cell);
      context.rotate(KIFU_SEAT_ROTATIONS.get(piece.side));
      context.beginPath();
      context.arc(0, -cell / 2, 15, 0, 2 * Math.PI);
      context.fillStyle = "#fff";
      context.fill();
      context.strokeStyle = "#675d50";
      context.stroke();
      context.fillStyle = "#24211f";
      context.font = "700 19px sans-serif";
      context.fillText(piece.moveNumber, 0, -cell / 2);
      context.restore();
    }
    context.restore();
  }

  paintAd(sign, ad, label, open) {
    sign.mesh.visible = !!ad;
    if (!ad) return;
    const key = JSON.stringify([ad, label, open]);
    if (sign.key === key) return;
    sign.key = key;
    const context = sign.canvas.getContext("2d");
    const { width, height } = sign.canvas;
    context.fillStyle = AD_COLORS[ad.background_theme] || AD_COLORS.standard;
    context.fillRect(0, 0, width, height);
    context.textAlign = "left";
    context.textBaseline = "middle";
    context.fillStyle = "#574939";
    context.font = "600 33px system-ui, sans-serif";
    signText(context, label, 40, 55, width - 80);
    context.fillStyle = "#2e261c";
    context.font = "700 57px system-ui, sans-serif";
    signText(context, ad.title, 40, 130, width - 80);
    context.font = "38px system-ui, sans-serif";
    const lines = wrapSignLines(context, ad.message, width - 80);
    lines.slice(0, 9).forEach((line, i) => {
      signText(context, i === 8 && lines.length > 9 ? line + "…" : line, 40, 202 + i * 43, width - 80);
    });
    if (ad.url) {
      context.font = "700 38px system-ui, sans-serif";
      signText(context, open, 40, 602, width - 80);
    }
    sign.texture.needsUpdate = true;
  }

  resize() {
    if (!this.scene) return;
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (!width || !height) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    this.draw();
  }

  async lock() {
    if (this.sitting || this.locked || this.lockPending) return;
    this.lockPending = true;
    try {
      this.canvas.focus({ preventScroll: true });
      await this.canvas.requestPointerLock();
    } catch {
      this.onLockError();
    } finally {
      this.lockPending = false;
      // A pending request can finish after the modal has already closed.
      if (this.sitting || this.events.signal.aborted) this.unlock();
    }
  }

  unlock() {
    this.keys.clear();
    this.endSeatedDrag();
    if (document.pointerLockElement === this.canvas) document.exitPointerLock();
  }

  setEyeHeight(height) {
    this.eyeHeight = height;
    this.draw();
  }

  sit(roomId, seat) {
    if (roomId && !seat) return;
    if (roomId === this.sitting?.roomId && seat === this.sitting?.seat) return;
    this.unlock();
    if (!roomId && this.sitting) {
      const center = this.tables.get(this.sitting.roomId)?.board.position;
      const [, dx, dz] = SEATS.find(([id]) => id === this.sitting.seat);
      if (center) {
        const x = center.x + dx * 1.48, z = center.z + dz * 1.48;
        if (this.canMoveTo(x, z)) {
          this.avatar.position.set(x, 0, z);
          this.yaw = Math.atan2(-dx, -dz);
        }
      }
    }
    this.sitting = roomId ? {roomId, seat, yaw: 0, pitch: 0} : null;
    this.draw();
  }

  startSeatedDrag(event) {
    if (!this.sitting || event.button !== 2) return;
    event.preventDefault();
    this.canvas.setPointerCapture(event.pointerId);
    this.seatedDrag = {id: event.pointerId, x: event.clientX, y: event.clientY};
    this.canvas.classList.add("is-looking");
  }

  moveSeatedDrag(event) {
    const drag = this.seatedDrag;
    if (!drag || event.pointerId !== drag.id || !this.sitting) return;
    if (!(event.buttons & 2)) {
      this.endSeatedDrag();
      return;
    }
    this.sitting.yaw = (this.sitting.yaw - (event.clientX - drag.x) * 0.006) % (2 * Math.PI);
    this.sitting.pitch = THREE.MathUtils.clamp(this.sitting.pitch - (event.clientY - drag.y) * 0.006, -1.25, 1.75);
    drag.x = event.clientX;
    drag.y = event.clientY;
    this.scheduleFrame();
  }

  endSeatedDrag() {
    if (!this.seatedDrag) return;
    const {id} = this.seatedDrag;
    this.seatedDrag = null;
    if (this.canvas.hasPointerCapture(id)) this.canvas.releasePointerCapture(id);
    this.canvas.classList.remove("is-looking");
  }

  resetSeatedView() {
    if (!this.sitting) return;
    this.sitting.yaw = 0;
    this.sitting.pitch = 0;
    this.draw();
  }

  syncLock() {
    const locked = document.pointerLockElement === this.canvas;
    if (locked === this.locked) return;
    this.locked = locked;
    this.keys.clear();
    this.lastTime = 0;
    this.onLockChange(locked);
    this.scheduleFrame();
  }

  look(event) {
    if (!this.locked) return;
    this.yaw = (this.yaw - event.movementX * 0.0027) % (2 * Math.PI);
    this.pitch = THREE.MathUtils.clamp(this.pitch - event.movementY * 0.0025, -1.03, 0.72);
    this.scheduleFrame();
  }

  keyDown(event) {
    if (!this.locked || event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.code === "Escape") {
      event.preventDefault();
      this.unlock();
    } else if (MOVEMENT_KEYS.has(event.code)) {
      event.preventDefault();
      this.keys.add(event.code);
      this.scheduleFrame();
    } else if (event.code === "KeyY" && !event.repeat && !event.isComposing && !this.sitting) {
      event.preventDefault();
      this.onChat();
    } else if (event.code === "KeyE" && !event.repeat) {
      event.preventDefault();
      this.activateAim();
    }
  }

  activateAim() {
    const target = this.aimedTarget();
    if (!target || this.sitting) return;
    if (target.kind === "players" && this.playerPages > 1) {
      this.playerPage = (this.playerPage + 1) % this.playerPages;
    } else if (target.kind === "bulletin" && target.notes) {
      this.notePage = (this.notePage + 1) % this.notePages;
    } else {
      this.onActivate(target);
      return;
    }
    this.paintPanels();
    this.scheduleFrame();
  }

  canMoveTo(x, z) {
    return Math.abs(x) <= ROOM_HALF_WIDTH - 0.32 && Math.abs(z) <= this.depth / 2 - 0.34
      && !this.obstacles.some(([ox, oz, w, h]) => Math.abs(x - ox) < w && Math.abs(z - oz) < h);
  }

  scheduleFrame() {
    if (!this.frame && this.scene) this.frame = requestAnimationFrame(time => this.animate(time));
  }

  animate(time) {
    this.frame = 0;
    this.animateWalkers(time);
    const elapsed = this.lastTime ? Math.min((time - this.lastTime) / 1000, 0.05) : 0;
    this.lastTime = time;
    let moving = false;
    if (this.locked && this.keys.size) {
      const forward = Number(this.keys.has("KeyW")) - Number(this.keys.has("KeyS"));
      const right = Number(this.keys.has("KeyD")) - Number(this.keys.has("KeyA"));
      const distance = 3.3 * elapsed / Math.max(1, Math.hypot(forward, right));
      const sin = Math.sin(this.yaw), cos = Math.cos(this.yaw);
      const dx = (forward * sin - right * cos) * distance;
      const dz = (forward * cos + right * sin) * distance;
      const position = this.avatar.position;
      const startX = position.x, startZ = position.z;
      if (this.canMoveTo(position.x + dx, position.z)) position.x += dx;
      if (this.canMoveTo(position.x, position.z + dz)) position.z += dz;
      moving = startX !== position.x || startZ !== position.z;
      this.scheduleFrame();
    } else {
      this.lastTime = 0;
    }
    this.legs.forEach((leg, i) => {
      leg.rotation.x = moving && !this.reduceMotion ? Math.sin(time / 77 + i * Math.PI) * 0.52 : 0;
    });
    for (const [piece, started] of this.pieceAnimations) {
      const progress = THREE.MathUtils.clamp((time - started) / 210, 0, 1);
      piece.position.y = 0.26 * (1 - progress) ** 2;
      if (progress === 1) this.pieceAnimations.delete(piece);
    }
    if (this.pieceAnimations.size) this.scheduleFrame();
    this.draw();
  }

  aimedTarget() {
    // The reticle tests line of sight from the camera, but reach is measured
    // from the avatar, so the camera cannot interact through a distant aisle.
    this.raycaster.setFromCamera({ x: 0, y: 0 }, this.camera);
    const hit = this.raycaster.intersectObjects(this.targets, false).find(({ object }) => object.visible);
    const at = this.avatar.position;
    if (!hit || hit.distance > 4.7 || Math.hypot(hit.point.x - at.x, hit.point.z - at.z) > 2.35) return null;
    const target = hit.object.userData.target;
    if (target.kind !== "bulletin" || !hit.uv) return target;
    const {canvas} = this.panels.get("bulletin");
    const x = hit.uv.x * canvas.width;
    const y = (1 - hit.uv.y) * canvas.height;
    const box = BULLETIN;
    if (x < box.x || x >= box.x + box.width) return target;
    const row = Math.floor((y - box.y) / box.step);
    if (row >= 0 && row < this.panelData.bulletin.rows.length && (y - box.y) % box.step < box.height) {
      return {...target, row};
    }
    if (this.notePages > 1 && y >= box.notesY && y < 750) return {...target, notes: true};
    return target;
  }

  draw() {
    if (!this.scene) return;
    const table = this.tables.get(this.sitting?.roomId);
    this.avatar.visible = !table;
    this.avatarName.mesh.visible = Boolean(this.avatarName.key);
    for (const entry of this.tables.values()) {
      entry.sign.mesh.visible = entry !== table;
      entry.score.mesh.visible = entry !== table && entry.round !== null;
      for (const [seat, chair] of entry.seats) {
        const isOwnSeat = entry === table && seat === this.sitting.seat;
        chair.nameplate.mesh.visible = Boolean(chair.nameplate.key) && !isOwnSeat;
        if (chair.chatBubble) chair.chatBubble.mesh.visible = chair.chatBubble.active && chair.player.visible && !isOwnSeat;
      }
      for (const [badge, seat, height] of [[entry.turnMarker, entry.turnSeat, 1.79], [entry.pass, entry.passSeat, 1.74]]) {
        const chair = entry.seats.get(seat);
        badge.mesh.visible = Boolean(chair) && !(entry === table && seat === this.sitting.seat);
        if (badge.mesh.visible) {
          const {x, z} = chair.turn.parent.position;
          const top = chair.chatBubble?.mesh.visible ? height + 0.48 : height;
          badge.mesh.position.set(x, top, z);
        }
      }
    }
    if (table) {
      const [, x, z] = SEATS.find(([seat]) => seat === this.sitting.seat);
      const center = table.board.position;
      const camera = this.camera.position;
      camera.set(center.x + x * 1.23, this.eyeHeight, center.z + z * 1.23);
      const yaw = Math.atan2(-x, -z) + this.sitting.yaw;
      const level = Math.atan2(1.04 - this.eyeHeight, Math.hypot(x, z) * 1.23);
      const pitch = THREE.MathUtils.clamp(level + this.sitting.pitch, -1.45, 1.25);
      const flat = Math.cos(pitch);
      this.camera.lookAt(camera.x + Math.sin(yaw) * flat, camera.y + Math.sin(pitch), camera.z + Math.cos(yaw) * flat);
      this.renderer.render(this.scene, this.camera);
      return;
    }
    const position = this.avatar.position;
    const sin = Math.sin(this.yaw), cos = Math.cos(this.yaw);
    const { clamp } = THREE.MathUtils;
    // Keep the shoulder camera inside the side and rear walls at room edges.
    const camera = this.camera.position;
    const xLimit = ROOM_HALF_WIDTH - 0.23, zLimit = this.depth / 2 - 0.23;
    camera.set(clamp(position.x - sin * 1.83 - cos * 0.50, -xLimit, xLimit), this.eyeHeight,
      clamp(position.z - cos * 1.83 + sin * 0.50, -zLimit, zLimit));
    const flat = Math.cos(this.pitch);
    this.camera.lookAt(camera.x + sin * flat, camera.y + Math.sin(this.pitch), camera.z + cos * flat);
    this.camera.updateMatrixWorld();
    this.avatar.rotation.y = this.yaw;
    const target = this.aimedTarget();
    const reading = target?.kind === "players" || target?.kind === "bulletin" || target?.kind === "discord";
    if (reading) this.avatarName.mesh.visible = false;
    if (this.avatar.chatBubble) this.avatar.chatBubble.mesh.visible = !reading && this.avatar.chatBubble.active;
    const hover = this.locked && target?.kind === "bulletin" ? target.row ?? -1 : -1;
    if (hover !== this.bulletinHover) {
      this.bulletinHover = hover;
      this.paintBulletin(this.panels.get("bulletin"), this.panelData.bulletin, this.panelData.read);
    }
    for (const material of this.avatarMaterials) {
      material.opacity = reading ? 0.25 : 1;
      material.depthWrite = !reading;
    }
    this.renderer.render(this.scene, this.camera);
    this.onAim(this.locked ? target : null);
  }

  disposeModels() {
    // Sprites share their internal geometry; only the hall's meshes own theirs.
    const geometries = new Set([this.tileGeometry, this.faceGeometry, this.turnGeometry]);
    this.scene?.traverse(object => { if (object.isMesh) geometries.add(object.geometry); });
    geometries.delete(undefined);
    for (const geometry of geometries) geometry.dispose();
    for (const material of this.tileFaces?.values() || []) {
      material.map.dispose();
      material.dispose();
    }
    for (const sign of this.signs || []) {
      clearTimeout(sign.timer);
      sign.texture.dispose();
      sign.mesh.material.dispose();
    }
    Object.values(this.materials || {}).forEach(material => material.dispose());
  }

  destroy() {
    cancelAnimationFrame(this.frame);
    this.unlock();
    this.events.abort();
    this.observer.disconnect();
    this.disposeModels();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
  }
}
