import * as THREE from "./three.module.min.js";

const SEATS = [
  ["A", 0, 1.35, 0], ["B", 1.52, 0, Math.PI / 2],
  ["C", 0, -1.35, Math.PI], ["D", -1.52, 0, -Math.PI / 2],
];
const WALL_MARKERS = [["players", -4.7], ["bulletin", 0], ["chat", 4.7]];
const MOVEMENT_KEYS = new Set(["KeyW", "KeyA", "KeyS", "KeyD"]);
const ROWS_PER_PAGE = 7;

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

export class HallScene {
  constructor(canvas, { onActivate, onAim, onLockChange, onLockError }) {
    this.canvas = canvas;
    this.onActivate = onActivate;
    this.onAim = onAim;
    this.onLockChange = onLockChange;
    this.onLockError = onLockError;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "low-power" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.camera = new THREE.PerspectiveCamera(58, 1, 0.08, 75);
    this.raycaster = new THREE.Raycaster();
    this.keys = new Set();
    this.yaw = Math.PI;
    this.pitch = -0.12;
    this.locked = false;
    this.playerPage = 0;
    this.frame = 0;
    this.lastTime = 0;
    this.reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.events = new AbortController();
    const options = { signal: this.events.signal };
    canvas.addEventListener("click", () => this.lock(), options);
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

  setRooms(rooms, panels) {
    const roomKey = rooms.map(room => room.id).join("|");
    if (this.roomKey !== roomKey) {
      this.disposeModels();
      this.roomKey = roomKey;
      this.build(rooms);
    }
    this.panelData = panels;
    this.paintPanels();
    for (const room of rooms) {
      const table = this.tables.get(room.id);
      table.board.material = room.started ? this.materials.liveBoard : this.materials.board;
      this.paintSign(table.sign, room.title, [], "", true);
      for (const [seat] of SEATS) {
        table.seats.get(seat).material = room.seats[seat] === "empty"
          ? this.materials.free : this.materials.occupied;
      }
    }
    this.resize();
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
      boardCenter: 0xf4dcaa, panel: 0x3e6269, whiteboard: 0xf8f8eb,
      mat: 0x72837f, suit: 0x205565, shoes: 0x3c3630, face: 0xf1c095, hair: 0x3a3128,
    };
    this.materials = Object.fromEntries(Object.entries(palette).map(
      ([name, color]) => [name, new THREE.MeshStandardMaterial({ color, roughness: 0.84 })],
    ));
    this.materials.ceiling.emissive.set(0x78756b);
    this.materials.light.emissive.set(0xa9a396);
    this.depth = Math.max(13, Math.ceil(rooms.length / 2) * 4.5 + 3);
    this.tables = new Map();
    this.targets = [];
    this.obstacles = [];
    this.panels = new Map();
    this.signs = [];
    const back = -this.depth / 2;
    this.box(this.scene, [15.8, 0.16, this.depth], [0, -0.081, 0], "floor");
    for (let x = -6; x <= 6; x += 2) {
      this.box(this.scene, [0.018, 0.008, this.depth], [x, 0.003, 0], "seam");
    }
    this.box(this.scene, [15.8, 3.2, 0.22], [0, 1.6, back], "wall");
    for (const x of [-7.9, 7.9]) {
      this.box(this.scene, [0.18, 3.2, this.depth], [x, 1.6, 0], "wall");
    }
    this.box(this.scene, [15.8, 0.16, this.depth + 0.9], [0, 3.26, 0.45], "ceiling");
    for (const x of [-4, 0, 4]) {
      this.box(this.scene, [0.21, 0.07, this.depth - 1.6], [x, 3.14, 0], "light");
    }
    for (const x of [-5.2, 0, 5.2]) {
      this.box(this.scene, [4.6, 1.65, 0.12], [x, 2.19, back + 0.16], "frame");
      this.box(this.scene, [4.35, 1.42, 0.14], [x, 2.19, back + 0.23], "glass");
      for (let slat = 0; slat < 4; slat++) {
        this.box(this.scene, [4.34, 0.12, 0.18], [x, 2.86 - slat * 0.17, back + 0.31], "blind");
      }
    }
    for (const [kind, x] of WALL_MARKERS) {
      const board = this.box(this.scene, [3.58, 2.36, 0.14], [x, 1.55, back + 0.43],
        kind === "bulletin" ? "whiteboard" : "panel");
      this.bind(board, { kind });
      this.panels.set(kind, this.sign([x, 1.55, back + 0.51], [3.45, 2.24], false));
    }
    this.box(this.scene, [2.6, 0.028, 1.2], [0, 0.012, this.depth / 2 - 0.65], "mat");

    rooms.forEach((room, index) => this.table(room.id, index % 2 ? 3.55 : -3.55, back + 3.55 + 4.5 * Math.floor(index / 2)));
    this.avatar = new THREE.Group();
    this.box(this.avatar, [0.40, 0.45, 0.27], [0, 0.57, 0], "suit");
    this.box(this.avatar, [0.31, 0.32, 0.28], [0, 0.95, 0], "face");
    this.box(this.avatar, [0.34, 0.12, 0.31], [0, 1.13, 0], "hair");
    this.box(this.avatar, [0.10, 0.13, 0.06], [0, 0.96, 0.16], "face");
    this.legs = [-0.10, 0.10].map(x => this.box(this.avatar, [0.14, 0.35, 0.18], [x, 0.18, 0], "shoes"));
    this.avatarMaterials = [this.materials.suit, this.materials.face, this.materials.hair, this.materials.shoes];
    for (const material of this.avatarMaterials) material.transparent = true;
    this.avatar.position.set(0, 0, this.depth / 2 - 0.95);
    this.avatar.rotation.y = this.yaw;
    this.scene.add(this.avatar);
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
    const board = this.box(this.scene, [1.26, 0.14, 1.26], [x, 1.02, z], "board");
    const center = this.box(this.scene, [0.54, 0.01, 0.54], [x, 1.096, z], "boardCenter");
    this.bind(board, tableTarget);
    this.bind(center, tableTarget);
    this.obstacles.push([x, z, 1.45, 1.12]);
    const sign = this.sign([x, 1.48, z], [1.85, 0.32], true);
    this.bind(sign.mesh, tableTarget);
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
      seats.set(seat, cushion);
      this.obstacles.push([x + dx, z + dz, 0.43, 0.43]);
    }
    this.tables.set(id, { board, seats, sign });
  }

  sign(position, [width, height], floating) {
    const canvas = document.createElement("canvas");
    canvas.width = floating ? 640 : 1024;
    canvas.height = floating ? 112 : 664;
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

  paintPanels() {
    const { players, bulletin, chat, label, event, noPlayers, nextPage, read } = this.panelData;
    this.playerPages = Math.max(1, Math.ceil(players.length / ROWS_PER_PAGE));
    this.playerPage = Math.min(this.playerPage, this.playerPages - 1);
    const first = this.playerPage * ROWS_PER_PAGE;
    this.paintSign(this.panels.get("players"), label.players,
      players.length ? players.slice(first, first + ROWS_PER_PAGE) : [[noPlayers, ""]],
      this.playerPages > 1 ? `${this.playerPage + 1}/${this.playerPages}   ${nextPage}` : "");
    this.paintSign(this.panels.get("bulletin"), label.bulletin, event.map(text => [text, ""]), read);
    this.paintSign(this.panels.get("chat"), label.chat, chat, read);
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
    if (this.locked || this.lockPending) return;
    this.lockPending = true;
    try {
      this.canvas.focus({ preventScroll: true });
      await this.canvas.requestPointerLock();
    } catch {
      this.onLockError();
    } finally {
      this.lockPending = false;
      // A pending request can finish after the modal has already closed.
      if (this.events.signal.aborted) this.unlock();
    }
  }

  unlock() {
    this.keys.clear();
    if (document.pointerLockElement === this.canvas) document.exitPointerLock();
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
    } else if (event.code === "KeyE" && !event.repeat) {
      event.preventDefault();
      const target = this.aimedTarget();
      if (target?.kind === "players" && this.playerPages > 1) {
        this.playerPage = (this.playerPage + 1) % this.playerPages;
        this.paintPanels();
        this.scheduleFrame();
      } else if (target) {
        this.onActivate(target);
      }
    }
  }

  canMoveTo(x, z) {
    return Math.abs(x) <= 7.55 && Math.abs(z) <= this.depth / 2 - 0.34
      && !this.obstacles.some(([ox, oz, w, h]) => Math.abs(x - ox) < w && Math.abs(z - oz) < h);
  }

  scheduleFrame() {
    if (!this.frame && this.scene) this.frame = requestAnimationFrame(time => this.animate(time));
  }

  animate(time) {
    this.frame = 0;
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
    this.draw();
  }

  aimedTarget() {
    // The reticle tests line of sight from the camera, but reach is measured
    // from the avatar, so the camera cannot interact through a distant aisle.
    this.raycaster.setFromCamera({ x: 0, y: 0 }, this.camera);
    const hit = this.raycaster.intersectObjects(this.targets, false)[0];
    const at = this.avatar.position;
    if (!hit || hit.distance > 4.7 || Math.hypot(hit.point.x - at.x, hit.point.z - at.z) > 2.35) return null;
    return hit.object.userData.target;
  }

  draw() {
    if (!this.scene) return;
    const position = this.avatar.position;
    const sin = Math.sin(this.yaw), cos = Math.cos(this.yaw);
    const { clamp } = THREE.MathUtils;
    // Keep the shoulder camera inside the side and rear walls at room edges.
    const camera = this.camera.position;
    camera.set(clamp(position.x - sin * 1.83 - cos * 0.50, -7.68, 7.68), 1.70,
      clamp(position.z - cos * 1.83 + sin * 0.50, -this.depth / 2 + 0.23, this.depth / 2 + 0.8));
    const flat = Math.cos(this.pitch);
    this.camera.lookAt(camera.x + sin * flat, camera.y + Math.sin(this.pitch), camera.z + cos * flat);
    this.camera.updateMatrixWorld();
    this.avatar.rotation.y = this.yaw;
    const target = this.aimedTarget();
    const reading = target?.kind === "players";
    for (const material of this.avatarMaterials) {
      material.opacity = reading ? 0.25 : 1;
      material.depthWrite = !reading;
    }
    this.renderer.render(this.scene, this.camera);
    this.onAim(this.locked ? target : null);
  }

  disposeModels() {
    // Sprites share their internal geometry; only the hall's meshes own theirs.
    this.scene?.traverse(object => { if (object.isMesh) object.geometry.dispose(); });
    for (const sign of this.signs || []) {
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
