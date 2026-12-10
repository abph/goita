import * as THREE from "./three.module.min.js";

const SEATS = [
  ["A", 0, 1.35, 0], ["B", 1.52, 0, Math.PI / 2],
  ["C", 0, -1.35, Math.PI], ["D", -1.52, 0, -Math.PI / 2],
];
const WALL_MARKERS = [["players", -4.7], ["bulletin", 0], ["chat", 4.7]];
const STEP = 0.42;

export class HallScene {
  constructor(canvas, onActivate) {
    this.canvas = canvas;
    this.onActivate = onActivate;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "low-power" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 90);
    this.raycaster = new THREE.Raycaster();
    this.floor = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    this.markers = [];
    this.path = [];
    this.frame = 0;
    this.lastTime = 0;
    this.reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.events = new AbortController();
    const options = { signal: this.events.signal };
    canvas.addEventListener("click", event => this.click(event), options);
    canvas.addEventListener("keydown", event => this.key(event), options);
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
  }

  setRooms(rooms, labels) {
    const roomKey = rooms.map(room => room.id).join("|");
    this.markers = labels;
    if (this.roomKey !== roomKey) {
      this.disposeModels();
      this.roomKey = roomKey;
      this.build(rooms);
    }
    for (const room of rooms) {
      const table = this.tables.get(room.id);
      table.board.material = room.started ? this.materials.liveBoard : this.materials.board;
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
      glass: 0x99bdcb, blind: 0xe3d9c3, table: 0xcbd2cf, leg: 0x647273,
      free: 0xc6a467, occupied: 0x61787b, board: 0xbe8e56, liveBoard: 0xd6a059,
      boardCenter: 0xf4dcaa, panel: 0x3e6269, whiteboard: 0xf8f8eb,
      mat: 0x72837f, suit: 0x205565, shoes: 0x3c3630, face: 0xf1c095, hair: 0x3a3128,
    };
    this.materials = Object.fromEntries(Object.entries(palette).map(
      ([name, color]) => [name, new THREE.MeshStandardMaterial({ color, roughness: 0.84 })],
    ));
    this.depth = Math.max(13, Math.ceil(rooms.length / 2) * 4.5 + 3);
    this.tables = new Map();
    this.targets = [];
    this.obstacles = [];
    this.anchors = new Map();
    this.path = [];
    this.arrived = null;
    const back = -this.depth / 2;
    this.box(this.scene, [15.8, 0.16, this.depth], [0, -0.081, 0], "floor");
    for (let x = -6; x <= 6; x += 2) {
      this.box(this.scene, [0.018, 0.008, this.depth], [x, 0.003, 0], "seam");
    }
    this.box(this.scene, [15.8, 3.2, 0.22], [0, 1.6, back], "wall");
    this.box(this.scene, [0.18, 0.76, this.depth], [-7.9, 0.38, 0], "wall");
    this.box(this.scene, [0.18, 0.48, this.depth], [7.9, 0.24, 0], "wall");
    for (const x of [-5.2, 0, 5.2]) {
      this.box(this.scene, [4.6, 1.65, 0.12], [x, 2.19, back + 0.16], "frame");
      this.box(this.scene, [4.35, 1.42, 0.14], [x, 2.19, back + 0.23], "glass");
      for (let slat = 0; slat < 4; slat++) {
        this.box(this.scene, [4.34, 0.12, 0.18], [x, 2.86 - slat * 0.17, back + 0.31], "blind");
      }
    }
    for (const [kind, x] of WALL_MARKERS) {
      const board = this.box(this.scene, [2.5, 1.12, 0.19], [x, 1.22, back + 0.42],
        kind === "bulletin" ? "whiteboard" : "panel");
      this.bind(board, { kind });
      this.anchors.set(kind, { label: [x, 1.95, back + 0.58], walk: [x, back + 1.25] });
    }
    this.box(this.scene, [2.6, 0.028, 1.2], [0, 0.012, this.depth / 2 - 0.65], "mat");

    rooms.forEach((room, index) => this.table(room.id, index % 2 ? 3.55 : -3.55, back + 3.55 + 4.5 * Math.floor(index / 2)));
    this.avatar = new THREE.Group();
    this.box(this.avatar, [0.40, 0.45, 0.27], [0, 0.57, 0], "suit");
    this.box(this.avatar, [0.31, 0.32, 0.28], [0, 0.95, 0], "face");
    this.box(this.avatar, [0.34, 0.12, 0.31], [0, 1.13, 0], "hair");
    this.box(this.avatar, [0.10, 0.13, 0.06], [0, 0.96, 0.16], "face");
    this.legs = [-0.10, 0.10].map(x => this.box(this.avatar, [0.14, 0.35, 0.18], [x, 0.18, 0], "shoes"));
    this.avatar.position.set(0, 0, this.depth / 2 - 0.95);
    this.avatar.rotation.y = Math.PI;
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
    this.anchors.set(id, { label: [x, 1.43, z], walk: [x + 1.01, z + 1.84] });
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
      this.anchors.set(id + seat, { walk: [x + dx * 1.43, z + dz * 1.43] });
      this.obstacles.push([x + dx, z + dz, 0.43, 0.43]);
    }
    this.tables.set(id, { board, seats });
  }

  resize() {
    if (!this.scene) return;
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (!width || !height) return;
    const aspect = width / height;
    const half = Math.max((this.depth * 0.88 + 3.8) / 2, 9.3 / aspect);
    Object.assign(this.camera, { left: -half * aspect, right: half * aspect, top: half, bottom: -half });
    this.camera.position.set(3.2, 23, 22);
    this.camera.lookAt(0, 0, 0);
    this.camera.updateMatrixWorld();
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    for (const [key, element] of this.markers) {
      const label = this.anchors.get(key)?.label;
      if (!label) continue;
      const point = new THREE.Vector3(...label).project(this.camera);
      element.style.left = (point.x + 1) * 50 + "%";
      element.style.top = (1 - point.y) * 50 + "%";
    }
    this.draw();
  }

  click(event) {
    const bounds = this.canvas.getBoundingClientRect();
    this.raycaster.setFromCamera(new THREE.Vector2(
      ((event.clientX - bounds.left) / bounds.width) * 2 - 1,
      1 - ((event.clientY - bounds.top) / bounds.height) * 2,
    ), this.camera);
    const hit = this.raycaster.intersectObjects(this.targets, false)[0];
    if (hit) {
      this.onActivate(hit.object.userData.target);
      return;
    }
    const point = this.raycaster.ray.intersectPlane(this.floor, new THREE.Vector3());
    if (point && Math.abs(point.x) <= 7.9 && Math.abs(point.z) <= this.depth / 2) {
      this.walk(point.x, point.z);
    }
  }

  key(event) {
    const step = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[event.key];
    if (!step || !this.avatar) return;
    event.preventDefault();
    this.walk(this.avatar.position.x + step[0], this.avatar.position.z + step[1]);
  }

  approach(key, arrived) {
    const point = this.anchors.get(key)?.walk;
    if (point) this.walk(...point, arrived);
    else arrived?.();
  }

  stopWalking() {
    this.path = [];
    this.arrived = null;
  }

  walk(x, z, arrived) {
    const start = this.avatar.position;
    this.path = this.pathTo(start.x, start.z, x, z);
    this.arrived = arrived;
    if (this.reduceMotion) {
      const target = this.path.at(-1);
      if (target) this.avatar.position.set(target[0], 0, target[1]);
      this.path = [];
    }
    if (!this.frame) {
      this.lastTime = 0;
      this.frame = requestAnimationFrame(time => this.animate(time));
    }
  }

  pathTo(x, z, targetX, targetZ) {
    // Breadth-first search over the floor grid. Keeping the grid separate from
    // the meshes lets a tap just inside a chair resolve to the nearest aisle.
    const column = Math.floor(7.35 / STEP);
    const row = Math.floor((this.depth / 2 - 0.56) / STEP);
    const snap = (point, bound) => Math.max(-bound, Math.min(bound, Math.round(point / STEP)));
    const start = [snap(x, column), snap(z, row)];
    const gridKey = (cx, cz) => (cx + column) + (cz + row) * (2 * column + 1);
    const queue = [{ x: start[0], z: start[1], previous: null }];
    const visited = new Set([gridKey(...start)]);
    let nearest = queue[0];
    let best = Infinity;
    for (let cursor = 0; cursor < queue.length; cursor++) {
      const point = queue[cursor];
      const distance = (point.x * STEP - targetX) ** 2 + (point.z * STEP - targetZ) ** 2;
      if (distance < best) { best = distance; nearest = point; }
      if (distance <= (STEP * 0.5) ** 2) break;
      for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const cx = point.x + dx, cz = point.z + dz, key = gridKey(cx, cz);
        if (Math.abs(cx) > column || Math.abs(cz) > row || visited.has(key)) continue;
        if (this.obstacles.some(([ox, oz, w, h]) => Math.abs(cx * STEP - ox) < w && Math.abs(cz * STEP - oz) < h)) continue;
        visited.add(key);
        queue.push({ x: cx, z: cz, previous: point });
      }
    }
    const path = [];
    for (let step = nearest; step; step = step.previous) path.push([step.x * STEP, step.z * STEP]);
    return path.reverse();
  }

  animate(time) {
    this.frame = 0;
    const elapsed = this.lastTime ? Math.min((time - this.lastTime) / 1000, 0.06) : 0;
    this.lastTime = time;
    let remaining = elapsed * 5.2;
    while (this.path.length) {
      const [x, z] = this.path[0];
      const dx = x - this.avatar.position.x, dz = z - this.avatar.position.z;
      const distance = Math.hypot(dx, dz);
      if (distance > 0.01) this.avatar.rotation.y = Math.atan2(dx, dz);
      if (remaining >= distance) {
        this.avatar.position.set(x, 0, z);
        this.path.shift();
        remaining -= distance;
      } else {
        this.avatar.position.x += dx * remaining / distance;
        this.avatar.position.z += dz * remaining / distance;
        break;
      }
    }
    this.legs.forEach((leg, i) => { leg.rotation.x = this.path.length ? Math.sin(time / 75 + i * Math.PI) * 0.55 : 0; });
    this.draw();
    if (this.path.length) this.frame = requestAnimationFrame(next => this.animate(next));
    else {
      const callback = this.arrived;
      this.arrived = null;
      callback?.();
    }
  }

  draw() { if (this.scene) this.renderer.render(this.scene, this.camera); }

  disposeModels() {
    this.scene?.traverse(object => { object.geometry?.dispose(); });
    Object.values(this.materials || {}).forEach(material => material.dispose());
  }

  destroy() {
    cancelAnimationFrame(this.frame);
    this.events.abort();
    this.observer.disconnect();
    this.disposeModels();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
  }
}
