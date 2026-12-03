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


class RealNavEnv:
    """n simulated robots in parallel. Interface: reset(idx, difficulty), observe(), step(action)."""

    def __init__(self, n, seed=0, realistic=True, radius=0.17, goal_tol=0.2, dt=0.1, max_steps=300,
                 n_circles=4, n_walls=12):
        self.n, self.dt, self.radius, self.goal_tol, self.max_steps = n, dt, radius, goal_tol, max_steps
        self.realistic = realistic
        self.vmax = rl_policy.VMAX
        self.obs_dim = rl_policy.OBS_DIM
        self.rng = np.random.default_rng(seed)
        self.K, self.S = n_circles, 4 + n_walls            # 4 room walls + interior segments
        R = N_SECTORS * RAYS_PER_SECTOR
        w = rl_policy.SECTOR_WIDTH
        # beams at -5, 0, +5 degrees around each sector centre (robot frame)
        self.ray_ang = (np.repeat(np.arange(N_SECTORS) * w, RAYS_PER_SECTOR)
                        + np.tile(np.array([-1.0, 0.0, 1.0]) * w / 3.0, N_SECTORS))
        self.R = R
        z = lambda *s: np.zeros((n,) + s)
        self.pos, self.theta, self.goal = z(2), z(), z(2)
        self.v_act, self.prev_a = z(2), z(2)
        self.cen, self.rad = np.full((n, self.K, 2), 100.0), z(self.K)
        self.seg = np.full((n, self.S, 4), 100.0)
        self.t = np.zeros(n, dtype=int)
        self.prev_d = z()
        # per-episode randomised parameters
        self.delay = np.zeros(n, dtype=int)
        self.queue = np.zeros((n, 3, 2))                      # last 3 commands (delay up to 2 steps)
        self.tau, self.gain = np.full(n, 1e-6), np.ones((n, 2))
        self.drift, self.mount = z(), z()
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
        """Segments of an interior obstacle. kind: 0 wall, 1 box, 2 L shape, 3 U (Pi) shape.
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
        for i in range(4):
            out = segs[i]
            if i == 0:
                out = np.where((kind == 0)[:, None], wall, out)
            out = np.where((kind == 1)[:, None], box[i], out)
            if i < 2:
                out = np.where((kind == 2)[:, None], lsh[i], out)
            if i < 3:
                out = np.where((kind == 3)[:, None], ush[i], out)
            segs[i] = out
        return segs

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
        todo = np.arange(m)
        for _ in range(100):
            k = len(todo)
            h = half[todo][:, None]
            st = rng.uniform(-1, 1, (k, 2)) * (h - 0.5)
            go = rng.uniform(-1, 1, (k, 2)) * (h - 0.5)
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
                kind = rng.choice(4, size=k, p=[0.35, 0.25, 0.2, 0.2])
                size = rng.uniform(0.6, 1.6, k)
                ang = rng.uniform(0, np.pi, k)
                parts = self._shape_segments(on_path_point(0.2), u, kind, size, ang)
                for i, p in enumerate(parts):
                    sg[:, 4 + 4 * j + i] = np.where(act[:, None], p, 100.0)
            ok = (self._clearance(st, ce, ra, sg) > self.radius + 0.25) \
                & (self._clearance(go, ce, ra, sg) > self.radius + 0.25) & (L[:, 0] > 1.5)
            s[todo], g[todo], cen[todo], rad[todo], seg[todo] = st, go, ce, ra, sg
            todo = todo[~ok]
            if len(todo) == 0:
                break
        self.half[idx] = half
        self.pos[idx], self.goal[idx] = s, g
        self.cen[idx], self.rad[idx], self.seg[idx] = cen, rad, seg
        self.theta[idx] = rng.uniform(-np.pi, np.pi, m)
        self.v_act[idx] = 0.0
        self.prev_a[idx] = 0.0
        self.queue[idx] = 0.0
        self.t[idx] = 0
        self.prev_d[idx] = np.linalg.norm(g - s, axis=1)
        if self.realistic:
            self.delay[idx] = rng.integers(0, 3, m)
            self.tau[idx] = rng.uniform(0.05, 0.2, m)
            self.gain[idx] = rng.uniform(0.85, 1.1, (m, 2))
            self.drift[idx] = rng.uniform(-0.05, 0.05, m)
            self.mount[idx] = np.radians(rng.uniform(-3.0, 3.0, m))
        else:
            self.delay[idx] = 0; self.tau[idx] = 1e-6; self.gain[idx] = 1.0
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
        return r.reshape(self.n, N_SECTORS, RAYS_PER_SECTOR).min(axis=2)

    # ------------------------------------------------------------------ RL interface

    def observe(self, sectors=None):
        sectors = self.sectors() if sectors is None else sectors
        self.last_sectors = sectors          # what the safety filter sees at the next step
        gv = self.goal - self.pos
        c, s = np.cos(self.theta), np.sin(self.theta)
        g_rob = np.stack([gv[:, 0] * c + gv[:, 1] * s, -gv[:, 0] * s + gv[:, 1] * c], axis=1)
        v_meas = self.v_act
        if self.realistic:
            g_rob = g_rob + self.rng.normal(0.0, 0.02, g_rob.shape)
            v_meas = v_meas + self.rng.normal(0.0, 0.02, v_meas.shape)
        return rl_policy.build_obs(sectors, g_rob, v_meas)

    def collided(self):
        return self.clearance() < self.radius

    def apply_velocity(self, v_cmd):
        """Advance the physics with a body-frame velocity command (m/s), no reward."""
        self.queue = np.roll(self.queue, 1, axis=1)
        self.queue[:, 0] = v_cmd
        v_del = self.queue[np.arange(self.n), self.delay]
        alpha = 1.0 - np.exp(-self.dt / self.tau)
        self.v_act += alpha[:, None] * (v_del - self.v_act)
        v_real = self.v_act * self.gain
        if self.realistic:
            v_real = v_real + self.rng.normal(0.0, 0.02, v_real.shape)
        c, s = np.cos(self.theta), np.sin(self.theta)
        self.pos += np.stack([v_real[:, 0] * c - v_real[:, 1] * s, v_real[:, 0] * s + v_real[:, 1] * c], 1) * self.dt
        if self.realistic:
            self.theta += (self.drift + self.rng.normal(0.0, 0.02, self.n)) * self.dt
        self.t += 1

    def step(self, action, safety=None):
        """action: (n, 2) in [-1, 1], body frame. safety: optional callable v -> filtered v (m/s).
        Returns (reward, terminal, truncated, reached, collided)."""
        a = np.clip(action, -1.0, 1.0)
        v_cmd = a * self.vmax
        if safety is not None:
            v_cmd = safety(v_cmd)
        self.apply_velocity(v_cmd)
        d = np.linalg.norm(self.goal - self.pos, axis=1)
        clear = self.clearance()
        reached = d < self.goal_tol
        crash = clear < self.radius
        jerk = ((a - self.prev_a) ** 2).sum(axis=1)
        self.prev_a = a
        r = (2.0 * (self.prev_d - d) - 0.01 - 0.1 * np.maximum(0.0, 0.3 - (clear - self.radius)) / 0.3
             - 0.02 * jerk)
        r = np.where(reached, r + 10.0, r)
        r = np.where(crash, -10.0, r)
        self.prev_d = d
        terminal = reached | crash
        truncated = (self.t >= self.max_steps) & ~terminal
        return r, terminal, truncated, reached, crash
