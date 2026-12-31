"""More realistic 2D simulator for the RL obstacle-avoidance policy.

Compared with the original NavEnv in rl_nav.py (perfect 24-beam LiDAR, round obstacles,
robot that never rotates, perfect motion), this simulator adds what the real robot has:

  Scene        rooms of random size (5 to 8 m), round obstacles AND straight walls,
               boxes, L- and U-shaped (Pi-shaped) obstacles, often placed on the path
  LiDAR        72 beams reduced to 24 sectors exactly like on the robot (closest return
               per 15-degree sector, shared code in rl_policy.py), Gaussian noise
               (1 cm + 1 % of the distance), 3 % of beams lost, mounting error +/- 3 deg
  Motion       commands in the ROBOT frame, 0 to 2 steps of delay (0 to 200 ms),
               first-order wheel response (time constant 50 to 200 ms), per-axis gain
               error (-15 % to +10 %), velocity noise, slow heading drift
  Localisation goal position seen with 2 cm noise; measured velocity with noise

Everything is vectorised with numpy: n robots are simulated in parallel.
Each "domain randomisation" parameter is drawn again at every episode, so the policy
cannot rely on one exact value and must be robust to the whole range.

Version 2 (v2=True, January 2027), from the real-robot runs of 14 Dec 2026:
  Actions      action_mode "vxwz": the policy commands forward speed and rotation
               (vx, wz) instead of forward and lateral speed (vx, vy)
  Wheels       commands go through the mecanum wheels: per-wheel rpm, saturation at
               130 rpm, DEAD ZONE (|rpm| below 25-40 rpm -> wheel does not turn)
  Execution    per-axis gain forward 0.6-0.9, lateral 0-0.3, rotation 0.5-0.9,
               rotation induced by lateral motion, delay 1-5 steps (0.1-0.5 s)
  Scenes       narrow passages (gap 0.45-0.7 m) and goals close to the room walls
  min_rpm      optional dead-zone compensation (a wheel that must turn gets at least
               min_rpm), the same rule as the min_rpm parameter of the robot node
v2=False keeps the original behaviour, so earlier results can be reproduced.
"""
import importlib.util
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# rl_policy.py lives in the robot's ROS package so that the robot and the training use
# the very same code. We load it by path (the package folder also contains a serial.py
# that would shadow pyserial if it were put on sys.path).
_spec = importlib.util.spec_from_file_location(
    "rl_policy", os.path.join(HERE, "..", "robot_ws", "src", "robot", "robot", "rl_policy.py"))
rl_policy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl_policy)

N_SECTORS = rl_policy.N_SECTORS
RAYS_PER_SECTOR = 3

# v2 wheel model (values of robot_config.py on the robot)
WMAX = rl_policy.WMAX                        # rad/s, rotation command when |action| = 1 ("vxwz")
WHEEL_RADIUS, L_SUM, MAX_RPM = 0.0325, 0.20, 130.0   # L_SUM = LX + LY
RPM_PER_MPS = 60.0 / (2.0 * math.pi * WHEEL_RADIUS)  # about 294 rpm for 1 m/s
MAX_DELAY = 5                                # steps


class RealNavEnv:
    """n simulated robots in parallel. Interface: reset(idx, difficulty), observe(), step(action)."""

    def __init__(self, n, seed=0, realistic=True, radius=0.17, goal_tol=0.2, dt=0.1, max_steps=300,
                 n_circles=4, n_walls=12, v2=False, action_mode="vxvy", min_rpm=0.0,
                 reverse_cost=0.0, arrival=0.0, gap_range=(0.45, 0.7), near_wall=0.2,
                 near_wall_range=(0.45, 0.8), goal_clear=0.25, turn_jerk=0.0, warehouse=0.0,
                 rays_per_sector=RAYS_PER_SECTOR):
        assert action_mode in ("vxvy", "vxwz")
        self.n, self.dt, self.radius, self.goal_tol, self.max_steps = n, dt, radius, goal_tol, max_steps
        self.realistic = realistic
        self.v2, self.action_mode = v2, action_mode
        self.min_rpm = min_rpm          # dead-zone compensation, same as the min_rpm parameter of the node
        self.reverse_cost = reverse_cost  # reward cost for driving backwards ("vxwz" only)
        # v2 only: fraction of "arrival" episodes, which start close to the goal (0.3-1 m) with the
        # goal 30-120 degrees to the side and the robot already moving, to learn to reach the goal
        # without circling around it
        self.arrival = arrival
        # v2 scene settings (the defaults give exactly the scenes used until 30 Dec 2026)
        self.gap_range = gap_range              # free width of the narrow passages (m)
        self.near_wall = near_wall              # fraction of goals close to a room wall
        self.near_wall_range = near_wall_range  # distance of those goals from the wall (m)
        self.goal_clear = goal_clear            # start and goal at least radius + this from obstacles
        self.turn_jerk = turn_jerk              # extra reward cost on changes of the rotation command
        self.warehouse = warehouse              # fraction of "warehouse" scenes (see _warehouse_scene)
        self.vmax = rl_policy.VMAX
        self.obs_dim = rl_policy.OBS_DIM
        self.rng = np.random.default_rng(seed)
        if v2 and warehouse > 0:
            n_walls = max(n_walls, 18)                      # warehouse: 3 shelf rows x 2 + 3 pallets x 4
        self.K, self.S = n_circles, 4 + n_walls            # 4 room walls + interior segments
        # LiDAR beams: rays_per_sector evenly spaced beams in each 15-degree sector (robot frame).
        # 3 (one every 5 degrees, used until 30 Dec 2026) misses the end of thin walls seen at a
        # slant; the real RPLidar C1 gives about one point every 0.7 degrees.
        self.rps = int(rays_per_sector)
        R = N_SECTORS * self.rps
        w = rl_policy.SECTOR_WIDTH
        off = (np.arange(self.rps) - (self.rps - 1) / 2) * w / self.rps
        self.ray_ang = np.repeat(np.arange(N_SECTORS) * w, self.rps) + np.tile(off, N_SECTORS)
        self.R = R
        z = lambda *s: np.zeros((n,) + s)
        self.pos, self.theta, self.goal = z(2), z(), z(2)
        self.v_act, self.prev_a = z(3), z(2)                 # v_act: executed (vx, vy, wz)
        self.cen, self.rad = np.full((n, self.K, 2), 100.0), z(self.K)
        self.seg = np.full((n, self.S, 4), 100.0)
        self.t = np.zeros(n, dtype=int)
        self.prev_d = z()
        # per-episode randomised parameters
        self.delay = np.zeros(n, dtype=int)
        self.queue = np.zeros((n, MAX_DELAY + 1, 3))          # last commands (vx, vy, wz)
        self.tau, self.gain = np.full(n, 1e-6), np.ones((n, 3))
        self.drift, self.mount = z(), z()
        self.deadzone, self.couple = z(), z()                 # v2: wheel dead zone (rpm), vy -> wz
        self.half = np.full(n, 3.0)

    # ------------------------------------------------------------------ scenes

    def _box(self, c, hx, hy, ang):
        """4 segments of a rectangle centred on c (m,2), half sizes hx, hy, rotated by ang."""
        ca, sa = np.cos(ang), np.sin(ang)
        corners = []
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            px, py = sx * hx, sy * hy
            corners.append(np.stack([c[:, 0] + px * ca - py * sa, c[:, 1] + px * sa + py * ca], axis=1))
        return [np.concatenate([corners[i], corners[(i + 1) % 4]], axis=1) for i in range(4)]

    def _shape_segments(self, center, along, kind, size, ang):
        """Segments of an interior obstacle. kind: 0 wall, 1 box, 2 L shape, 3 U (Pi) shape,
        4 narrow passage (v2 only).
        U shapes open AWAY from `along` (the start->goal direction), i.e. they are traps."""
        m = len(center)
        ca, sa = np.cos(ang), np.sin(ang)
        d = np.stack([ca, sa], axis=1)                       # main direction of the shape
        nrm = np.stack([-sa, ca], axis=1)
        L = size[:, None]
        segs = [np.full((m, 4), 100.0) for _ in range(4)]
        wall = np.concatenate([center - d * L / 2, center + d * L / 2], axis=1)
        box = self._box(center, size * 0.35, size * 0.25, ang)
        lsh = [np.concatenate([center - d * L / 2, center + d * L / 2], axis=1),
               np.concatenate([center - d * L / 2, center - d * L / 2 + nrm * L * 0.6], axis=1)]
        # U: base perpendicular to the path, arms pointing back towards the start
        b_dir = np.stack([-along[:, 1], along[:, 0]], axis=1)
        ush = [np.concatenate([center - b_dir * L / 2, center + b_dir * L / 2], axis=1),
               np.concatenate([center - b_dir * L / 2, center - b_dir * L / 2 - along * L * 0.6], axis=1),
               np.concatenate([center + b_dir * L / 2, center + b_dir * L / 2 - along * L * 0.6], axis=1)]
        # passage (v2): two walls across the path, leaving a gap near the path (default 0.45-0.7 m)
        pas = segs[:2]
        if self.v2:                                   # (no extra random draws when v2 is off)
            gap = self.rng.uniform(*self.gap_range, m)[:, None]
            off = self.rng.normal(0.0, 0.1, m)[:, None] * b_dir
            pas = [np.concatenate([center + off + b_dir * gap / 2, center + off + b_dir * (gap / 2 + L)], 1),
                   np.concatenate([center + off - b_dir * gap / 2, center + off - b_dir * (gap / 2 + L)], 1)]
        for i in range(4):
            out = segs[i]
            if i == 0:
                out = np.where((kind == 0)[:, None], wall, out)
            if i < 2:
                out = np.where((kind == 4)[:, None], pas[i], out)
            out = np.where((kind == 1)[:, None], box[i], out)
            if i < 2:
                out = np.where((kind == 2)[:, None], lsh[i], out)
            if i < 3:
                out = np.where((kind == 3)[:, None], ush[i], out)
            segs[i] = out
        return segs

    def _warehouse_scene(self, h, difficulty):
        """One random piece of a warehouse inside the square room of half size h: 2-3 parallel shelf
        rows (2-5 m long, aisles 0.8-1.5 m wide, some with an opening of 0.75-1.2 m), pallets
        against the shelves, pillars. Start and goal are in the same or a neighbouring aisle, at
        1.5-4 m from each other (the long way round is the global planner's job, not the policy's),
        and 60 % of the goals are 0.40-0.7 m from a shelf, like a picking position.
        Returns start (2,), goal (2,), circles (K,2), radii (K,), segments (S,4)."""
        rng, R = self.rng, self.radius + self.goal_clear
        for _ in range(200):
            cen, rad = np.full((self.K, 2), 100.0), np.zeros(self.K)
            seg = np.full((self.S, 4), 100.0)
            corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
            for i in range(4):
                seg[i] = (*corners[i], *corners[(i + 1) % 4])
            # layout in a local frame (rows along x), rotated by 0/90/180/270 degrees at the end
            n_rows = int(rng.integers(2, 4))
            w = rng.uniform(0.8, 1.5)
            ys = (np.arange(n_rows) - (n_rows - 1) / 2) * w + rng.uniform(-0.3, 0.3)
            if np.abs(ys).max() > h - 0.4:
                continue
            k, rows = 4, []
            for y in ys:
                L = rng.uniform(2.0, min(5.0, 2 * h - 0.6))
                xc = rng.uniform(-(h - 0.3 - L / 2), h - 0.3 - L / 2)
                x0, x1 = xc - L / 2, xc + L / 2
                if rng.random() < 0.6:                      # opening (cross aisle) in this row
                    ow = rng.uniform(0.75, 1.2)
                    xo = rng.uniform(x0 + 0.3, x1 - 0.3 - ow)
                    seg[k] = (x0, y, xo, y); seg[k + 1] = (xo + ow, y, x1, y)
                else:
                    seg[k] = (x0, y, x1, y)
                rows.append((y, x0, x1)); k += 2
            k = 4 + 6
            for _p in range(int(rng.integers(0, int(round(3 * difficulty)) + 1))):   # pallets
                y, x0, x1 = rows[rng.integers(len(rows))]
                hx, hy = rng.uniform(0.15, 0.5), rng.uniform(0.15, 0.35)
                side = rng.choice([-1.0, 1.0])
                c = np.array([[rng.uniform(x0 + hx, x1 - hx), y + side * (hy + rng.uniform(0.0, 0.05))]])
                for i, sg in enumerate(self._box(c, hx, hy, 0.0)):
                    seg[k + i] = sg[0]
                k += 4
            for j in range(int(rng.integers(0, int(round(3 * difficulty)) + 1))):     # pillars
                cen[j] = rng.uniform(-(h - 0.5), h - 0.5, 2)
                rad[j] = rng.uniform(0.08, 0.2)
            # start in an aisle, goal in the same one or the next, 1.5-4 m away
            n_a = n_rows - 1
            a_s = int(rng.integers(n_a)); a_g = int(np.clip(a_s + rng.choice([0, 0, 0, -1, 1]), 0, n_a - 1))
            def in_aisle(a, near_shelf):
                if near_shelf:
                    lat = rng.choice([-1.0, 1.0]) * (w / 2 - rng.uniform(0.40, min(0.7, w / 2)))
                else:
                    lat = rng.uniform(-1, 1) * max(w / 2 - R, 0.0)
                return np.array([rng.uniform(-(h - 0.5), h - 0.5), (ys[a] + ys[a + 1]) / 2 + lat])
            st, go = in_aisle(a_s, False), in_aisle(a_g, rng.random() < 0.6)
            ang = rng.integers(4) * np.pi / 2
            ca, sa = np.cos(ang), np.sin(ang)
            rot = lambda p: np.stack([p[..., 0] * ca - p[..., 1] * sa, p[..., 0] * sa + p[..., 1] * ca], -1)
            st, go, cen_r = rot(st), rot(go), np.where(rad[:, None] > 0, rot(cen), 100.0)
            seg_r = seg.copy()
            real = seg[:, 0] < 50
            seg_r[real, :2], seg_r[real, 2:] = rot(seg[real, :2]), rot(seg[real, 2:])
            d = np.linalg.norm(go - st)
            if not (1.5 < d < 4.0 and np.abs(st).max() < h - 0.3 and np.abs(go).max() < h - 0.3):
                continue
            ok = self._clearance(np.stack([st, go]), np.stack([cen_r] * 2), np.stack([rad] * 2),
                                 np.stack([seg_r] * 2))
            if (ok > R).all():
                return st, go, cen_r, rad, seg_r
        return st, go, cen_r, rad, seg_r              # rare: keep the last try

    def reset(self, idx, difficulty=1.0):
        """New random scene for the robots idx. difficulty in [0, 1] scales the obstacle count."""
        idx = np.asarray(idx)
        m = len(idx)
        if m == 0:
            return
        rng = self.rng
        half = rng.uniform(2.5, 4.0, m) if self.realistic else np.full(m, 3.0)
        s, g = np.zeros((m, 2)), np.zeros((m, 2))
        cen, rad = np.full((m, self.K, 2), 100.0), np.zeros((m, self.K))
        seg = np.full((m, self.S, 4), 100.0)
        th_arr = np.zeros(m)
        arr_all = np.zeros(m, dtype=bool)
        if self.v2 and self.arrival > 0:
            arr_all = rng.random(m) < self.arrival       # decided once, kept through the retries
        todo = np.arange(m)
        for _ in range(100):
            k = len(todo)
            h = half[todo][:, None]
            st = rng.uniform(-1, 1, (k, 2)) * (h - 0.5)
            go = rng.uniform(-1, 1, (k, 2)) * (h - 0.5)
            if self.v2:
                # some goals close to a room wall (default: 20 %, 0.45-0.8 m from it)
                near = rng.random(k) < self.near_wall
                ax_ = rng.integers(0, 2, k)
                side = rng.choice([-1.0, 1.0], k)
                wall_c = side * (h[:, 0] - rng.uniform(*self.near_wall_range, k))
                go[near, ax_[near]] = wall_c[near]
            arr = arr_all[todo]
            if arr.any():
                dist = rng.uniform(0.3, 1.0, k)
                phi = rng.uniform(-np.pi, np.pi, k)                   # direction start -> goal
                beta = rng.choice([-1.0, 1.0], k) * np.radians(rng.uniform(30.0, 120.0, k))
                st = np.where(arr[:, None], go - dist[:, None] * np.stack([np.cos(phi), np.sin(phi)], 1), st)
                th_arr[todo] = phi - beta                             # goal at angle beta from the heading
            vec = go - st
            L = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
            u = vec / L
            nrm = np.stack([-u[:, 1], u[:, 0]], axis=1)
            # room walls
            sg = np.full((k, self.S, 4), 100.0)
            hh = h[:, 0]
            corners = np.stack([np.stack([-hh, -hh], 1), np.stack([hh, -hh], 1),
                                np.stack([hh, hh], 1), np.stack([-hh, hh], 1)], axis=1)
            for i in range(4):
                sg[:, i] = np.concatenate([corners[:, i], corners[:, (i + 1) % 4]], axis=1)

            def on_path_point(spread):
                frac = rng.uniform(0.25, 0.75, k)
                lat = rng.normal(0.0, spread, k)
                p = st + frac[:, None] * vec + lat[:, None] * nrm
                anywhere = rng.uniform(-1, 1, (k, 2)) * (h - 0.6)
                return np.where((rng.random(k) < 0.65)[:, None], p, anywhere)

            # round obstacles
            n_c = rng.integers(0, int(round(difficulty * self.K)) + 1, k)
            ce = np.full((k, self.K, 2), 100.0); ra = np.zeros((k, self.K))
            for j in range(self.K):
                act = j < n_c
                ce[:, j] = np.where(act[:, None], on_path_point(0.3), 100.0)
                ra[:, j] = np.where(act, rng.uniform(0.08, 0.45, k), 0.0)
            # interior shapes (up to 3, each up to 4 segments)
            n_sh = rng.integers(0, int(round(difficulty * 3)) + 1, k) if self.realistic else np.zeros(k, int)
            for j in range(3):
                act = j < n_sh
                if self.v2:
                    kind = rng.choice(5, size=k, p=[0.25, 0.2, 0.15, 0.2, 0.2])
                else:
                    kind = rng.choice(4, size=k, p=[0.35, 0.25, 0.2, 0.2])
                size = rng.uniform(0.6, 1.6, k)
                ang = rng.uniform(0, np.pi, k)
                parts = self._shape_segments(on_path_point(0.2), u, kind, size, ang)
                for i, p in enumerate(parts):
                    sg[:, 4 + 4 * j + i] = np.where(act[:, None], p, 100.0)
            ok = (self._clearance(st, ce, ra, sg) > self.radius + self.goal_clear) \
                & (self._clearance(go, ce, ra, sg) > self.radius + self.goal_clear) \
                & ((L[:, 0] > 1.5) | (arr & (np.abs(st).max(axis=1) < h[:, 0] - 0.3)))
            s[todo], g[todo], cen[todo], rad[todo], seg[todo] = st, go, ce, ra, sg
            todo = todo[~ok]
            if len(todo) == 0:
                break
        if self.v2 and self.warehouse > 0:
            wh = rng.random(m) < self.warehouse
            for j in np.flatnonzero(wh):
                s[j], g[j], cen[j], rad[j], seg[j] = self._warehouse_scene(half[j], difficulty)
            arr_all = arr_all & ~wh                 # no "arrival" start in warehouse scenes
        self.half[idx] = half
        self.pos[idx], self.goal[idx] = s, g
        self.cen[idx], self.rad[idx], self.seg[idx] = cen, rad, seg
        self.theta[idx] = rng.uniform(-np.pi, np.pi, m)
        self.v_act[idx] = 0.0
        self.prev_a[idx] = 0.0
        self.queue[idx] = 0.0
        if self.v2 and self.arrival > 0 and arr_all.any():
            a_idx = idx[arr_all]
            self.theta[a_idx] = np.arctan2(np.sin(th_arr[arr_all]), np.cos(th_arr[arr_all]))
            vf = rng.uniform(0.2, 1.0, len(a_idx)) * self.vmax           # already driving forward
            self.v_act[a_idx, 0] = vf
            self.queue[a_idx, :, 0] = vf[:, None]
            self.prev_a[a_idx, 0] = vf / self.vmax
        self.t[idx] = 0
        self.prev_d[idx] = np.linalg.norm(g - s, axis=1)
        if self.realistic and self.v2:
            # ranges from the analysis of the real-robot CSV logs of 14 Dec 2026
            self.delay[idx] = rng.integers(1, MAX_DELAY + 1, m)                 # 0.1-0.5 s
            self.tau[idx] = rng.uniform(0.05, 0.2, m)
            self.gain[idx] = np.stack([rng.uniform(0.6, 0.9, m),               # forward
                                       rng.uniform(0.0, 0.3, m),               # lateral
                                       rng.uniform(0.5, 0.9, m)], axis=1)      # rotation
            self.deadzone[idx] = rng.uniform(25.0, 40.0, m)                    # rpm
            self.couple[idx] = rng.uniform(-0.2, 0.2, m)                       # rad/s per m/s of vy
            self.drift[idx] = rng.uniform(-0.05, 0.05, m)
            self.mount[idx] = np.radians(rng.uniform(-3.0, 3.0, m))
        elif self.realistic:
            self.delay[idx] = rng.integers(0, 3, m)
            self.tau[idx] = rng.uniform(0.05, 0.2, m)
            self.gain[idx, :2] = rng.uniform(0.85, 1.1, (m, 2))
            self.gain[idx, 2] = 1.0
            self.deadzone[idx] = 0.0; self.couple[idx] = 0.0
            self.drift[idx] = rng.uniform(-0.05, 0.05, m)
            self.mount[idx] = np.radians(rng.uniform(-3.0, 3.0, m))
        else:
            self.delay[idx] = 0; self.tau[idx] = 1e-6; self.gain[idx] = 1.0
            self.deadzone[idx] = 0.0; self.couple[idx] = 0.0
            self.drift[idx] = 0.0; self.mount[idx] = 0.0

    def set_scene(self, start, goal, circles=(), segments=(), theta=0.0, half=3.0):
        """Fixed scene for robot 0: circles = [(x, y, r)], segments = [(x1, y1, x2, y2)]."""
        self.reset(np.array([0]), 0.0)
        self.cen[0] = 100.0; self.rad[0] = 0.0; self.seg[0] = 100.0
        h = half
        corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
        for i in range(4):
            self.seg[0, i] = (*corners[i], *corners[(i + 1) % 4])
        for k, c in enumerate(circles):
            self.cen[0, k], self.rad[0, k] = c[:2], c[2]
        for k, sgm in enumerate(segments):
            self.seg[0, 4 + k] = sgm
        self.half[0] = half
        self.pos[0], self.goal[0], self.theta[0] = start, goal, theta
        self.prev_d[0] = np.linalg.norm(np.array(goal) - np.array(start))

    # ------------------------------------------------------------------ geometry

    @staticmethod
    def _seg_dist(p, seg):
        """Distance from points p (m,2) to segments seg (m,S,4) -> (m,S)."""
        a, b = seg[..., :2], seg[..., 2:]
        ab = b - a
        t = ((p[:, None, :] - a) * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12)
        t = np.clip(t, 0.0, 1.0)
        q = a + t[..., None] * ab
        return np.linalg.norm(p[:, None, :] - q, axis=-1)

    def _clearance(self, p, cen, rad, seg):
        dc = (np.linalg.norm(p[:, None, :] - cen, axis=2) - rad).min(axis=1)
        ds = self._seg_dist(p, seg).min(axis=1)
        return np.minimum(dc, ds)

    def clearance(self):
        return self._clearance(self.pos, self.cen, self.rad, self.seg)

    def true_ranges(self):
        """Exact ranges of all beams (n, R), in the robot frame."""
        ang = self.theta[:, None] + self.mount[:, None] + self.ray_ang[None, :]      # world angles (n,R)
        u = np.stack([np.cos(ang), np.sin(ang)], axis=-1)                           # (n,R,2)
        p = self.pos
        # circles
        oc = p[:, None, :] - self.cen                                                # (n,K,2)
        bq = np.einsum("nkd,nrd->nkr", oc, u)
        cq = (oc ** 2).sum(-1)[:, :, None] - self.rad[:, :, None] ** 2
        disc = bq * bq - cq
        tc = -bq - np.sqrt(np.maximum(disc, 0.0))
        tc = np.where((disc >= 0) & (tc > 0) & (self.rad[:, :, None] > 0), tc, np.inf).min(axis=1)  # (n,R)
        # segments: p + t u = a + s (b - a)
        a, e = self.seg[..., :2], self.seg[..., 2:] - self.seg[..., :2]             # (n,S,2)
        ap = a - p[:, None, :]                                                       # (n,S,2)
        den = u[:, :, None, 0] * e[:, None, :, 1] - u[:, :, None, 1] * e[:, None, :, 0]   # (n,R,S)
        tn = ap[:, None, :, 0] * e[:, None, :, 1] - ap[:, None, :, 1] * e[:, None, :, 0]
        sn = ap[:, None, :, 0] * u[:, :, None, 1] - ap[:, None, :, 1] * u[:, :, None, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            ts, ss = tn / den, sn / den
        ts = np.where((np.abs(den) > 1e-12) & (ts > 0) & (ss >= 0) & (ss <= 1), ts, np.inf).min(axis=2)
        return np.minimum(tc, ts)

    def sectors(self):
        """What the robot's LiDAR pipeline gives: noisy beams reduced to N_SECTORS (n, N_SECTORS)."""
        r = self.true_ranges()
        if self.realistic:
            r = r + self.rng.normal(0.0, 1.0, r.shape) * (0.01 + 0.01 * np.minimum(r, 10.0))
            r = np.where(self.rng.random(r.shape) < 0.03, np.inf, r)               # lost beams
        r = np.where(np.isfinite(r), np.clip(r, 0.06, rl_policy.OBS_RANGE), rl_policy.OBS_RANGE)
        return r.reshape(self.n, N_SECTORS, self.rps).min(axis=2)

    # ------------------------------------------------------------------ RL interface

    def observe(self, sectors=None):
        sectors = self.sectors() if sectors is None else sectors
        self.last_sectors = sectors          # what the safety filter sees at the next step
        gv = self.goal - self.pos
        c, s = np.cos(self.theta), np.sin(self.theta)
        g_rob = np.stack([gv[:, 0] * c + gv[:, 1] * s, -gv[:, 0] * s + gv[:, 1] * c], axis=1)
        if self.action_mode == "vxwz":     # (vx, wz) with wz scaled like a speed: same obs size
            v_meas = np.stack([self.v_act[:, 0], self.v_act[:, 2] * self.vmax / WMAX], axis=1)
        else:
            v_meas = self.v_act[:, :2]
        if self.realistic:
            g_rob = g_rob + self.rng.normal(0.0, 0.02, g_rob.shape)
            v_meas = v_meas + self.rng.normal(0.0, 0.02, v_meas.shape)
        return rl_policy.build_obs(sectors, g_rob, v_meas)

    def collided(self):
        return self.clearance() < self.radius

    def wheels(self, v):
        """v2 wheel model: body command (n,3) -> 4 wheel rpm (same formula as the robot),
        proportional saturation at MAX_RPM, dead zone, then back to the body velocity."""
        vx, vy, wz = v[:, 0], v[:, 1], v[:, 2]
        rpm = np.stack([vx - vy - L_SUM * wz, vx + vy + L_SUM * wz,        # FL, FR
                        vx - vy + L_SUM * wz, vx + vy - L_SUM * wz], 1) * RPM_PER_MPS   # BR, BL
        peak = np.abs(rpm).max(axis=1, keepdims=True)
        rpm = rpm * np.minimum(1.0, MAX_RPM / np.maximum(peak, 1e-9))
        if self.min_rpm > 0:            # exactly what rl_controller.py does before sending the rpm
            rpm = np.where(np.abs(rpm) < 1.0, 0.0, np.sign(rpm) * np.maximum(np.abs(rpm), self.min_rpm))
        rpm = np.where(np.abs(rpm) < self.deadzone[:, None], 0.0, rpm)   # wheel does not turn
        fl, fr, br, bl = rpm.T / RPM_PER_MPS
        return np.stack([(fl + fr + br + bl) / 4, (-fl + fr - br + bl) / 4,
                         (-fl + fr + br - bl) / (4 * L_SUM)], axis=1)

    def apply_velocity(self, v_cmd):
        """Advance the physics with a body-frame command (n,3) = (vx, vy, wz), no reward.
        A (n,2) command (vx, vy) is accepted too (wz = 0, as before)."""
        if v_cmd.shape[1] == 2:
            v_cmd = np.concatenate([v_cmd, np.zeros((self.n, 1))], axis=1)
        self.queue = np.roll(self.queue, 1, axis=1)
        self.queue[:, 0] = v_cmd
        v_del = self.queue[np.arange(self.n), self.delay]
        if self.v2:
            v_del = self.wheels(v_del)
        alpha = 1.0 - np.exp(-self.dt / self.tau)
        self.v_act += alpha[:, None] * (v_del - self.v_act)
        v_real = self.v_act * self.gain
        if self.v2:
            v_real[:, 2] += self.couple * self.v_act[:, 1]          # lateral motion makes it turn
        if self.realistic:
            v_real[:, :2] = v_real[:, :2] + self.rng.normal(0.0, 0.02, (self.n, 2))
        c, s = np.cos(self.theta), np.sin(self.theta)
        self.pos += np.stack([v_real[:, 0] * c - v_real[:, 1] * s, v_real[:, 0] * s + v_real[:, 1] * c], 1) * self.dt
        self.theta += v_real[:, 2] * self.dt
        if self.realistic:
            self.theta += (self.drift + self.rng.normal(0.0, 0.02, self.n)) * self.dt
        self.t += 1

    def command(self, a):
        """Policy action in [-1, 1] (n,2) -> body command (n,3) in m/s and rad/s."""
        z = np.zeros(self.n)
        if self.action_mode == "vxwz":
            return np.stack([a[:, 0] * self.vmax, z, a[:, 1] * WMAX], axis=1)
        return np.stack([a[:, 0] * self.vmax, a[:, 1] * self.vmax, z], axis=1)

    def step(self, action, safety=None):
        """action: (n, 2) in [-1, 1], body frame. safety: optional callable (n,3) body command
        (vx, vy, wz) -> filtered command (see make_safety in rl_nav_real.py).
        Returns (reward, terminal, truncated, reached, collided)."""
        a = np.clip(action, -1.0, 1.0)
        v_cmd = self.command(a)
        if safety is not None:
            v_cmd = safety(v_cmd)
        self.apply_velocity(v_cmd)
        d = np.linalg.norm(self.goal - self.pos, axis=1)
        clear = self.clearance()
        reached = d < self.goal_tol
        crash = clear < self.radius
        jerk = ((a - self.prev_a) ** 2).sum(axis=1)
        turn_jerk = (a[:, 1] - self.prev_a[:, 1]) ** 2
        self.prev_a = a
        r = (2.0 * (self.prev_d - d) - 0.01 - 0.1 * np.maximum(0.0, 0.3 - (clear - self.radius)) / 0.3
             - 0.02 * jerk - self.turn_jerk * turn_jerk)
        if self.action_mode == "vxwz":                 # small cost for turning: no useless spinning
            r = r - 0.01 * a[:, 1] ** 2 - self.reverse_cost * np.maximum(0.0, -a[:, 0])
        r = np.where(reached, r + 10.0, r)
        r = np.where(crash, -10.0, r)
        self.prev_d = d
        terminal = reached | crash
        truncated = (self.t >= self.max_steps) & ~terminal
        return r, terminal, truncated, reached, crash
