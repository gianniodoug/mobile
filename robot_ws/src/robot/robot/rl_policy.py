"""Shared, ROS-free building blocks of the RL obstacle-avoidance controller.

This module is the single source of truth for everything that must be IDENTICAL in
training (rl-nav/rl_nav_real.py, simulation) and on the robot (rl_controller.py, ROS 2):

  - how a LiDAR scan is reduced to N_SECTORS distances,
  - how the observation vector given to the policy is built,
  - how the policy network is evaluated (numpy only, no PyTorch),
  - the safety filter applied to the policy's velocity command,
  - the mecanum inverse kinematics (body velocity -> wheel RPM).

Conventions (same as the rest of the robot code):
  - robot frame: x forward, y to the left, angles counter-clockwise, radians;
  - sector k is centred on angle k * 360/N_SECTORS (sector 0 = straight ahead) and
    covers +/- half a sector around it; its value is the closest return inside it.
"""
import math

import numpy as np

# -- Observation layout (must not change once a policy is trained) --------------
N_SECTORS = 24          # LiDAR reduced to 24 sectors of 15 degrees
OBS_RANGE = 3.0         # m, distances are clipped to this range, then divided by it
GOAL_SCALE = 4.0        # m, goal vector and goal distance are divided by this
VMAX = 0.4              # m/s, policy output in [-1, 1] is multiplied by this
WMAX = 1.0              # rad/s, rotation at |output| = 1 for the (vx, wz) policies (January 2027)
OBS_DIM = N_SECTORS + 5  # sectors + goal (x, y) + goal distance + velocity (x, y)

SECTOR_WIDTH = 2.0 * math.pi / N_SECTORS
SECTOR_DIRS = np.stack([np.cos(np.arange(N_SECTORS) * SECTOR_WIDTH),
                        np.sin(np.arange(N_SECTORS) * SECTOR_WIDTH)], axis=1)  # (N_SECTORS, 2)


# ----------------------------------------------------------------- perception

def scan_to_sectors(angles, distances, angle_offset=0.0, angle_sign=1.0,
                    min_range=0.05, max_range=OBS_RANGE):
    """Reduce one LiDAR scan to N_SECTORS distances in the robot frame.

    angles, distances: 1-D arrays of the same length (rad, m) as published by the
        lidar node. Non-finite values and returns outside ]min_range, inf[ are ignored.
    angle_offset, angle_sign: calibration of the LiDAR mounting. The robot-frame angle
        of a beam is  angle_sign * angle + angle_offset. On a correctly mounted and
        published LiDAR both are (0, 1). Calibrate them on the robot by placing an
        object in front of it: it must appear in sector 0.
    Returns an array of N_SECTORS distances, each in [min_range, max_range]; a sector
    without any return is set to max_range (free as far as we know).
    """
    a = np.asarray(angles, dtype=np.float64).ravel()
    d = np.asarray(distances, dtype=np.float64).ravel()
    n = min(a.size, d.size)
    a, d = a[:n], d[:n]
    ok = np.isfinite(a) & np.isfinite(d) & (d > min_range)
    out = np.full(N_SECTORS, float(max_range))
    if not ok.any():
        return out
    a = angle_sign * a[ok] + angle_offset
    d = np.minimum(d[ok], max_range)
    k = np.floor((a + 0.5 * SECTOR_WIDTH) / SECTOR_WIDTH).astype(np.int64) % N_SECTORS
    np.minimum.at(out, k, d)
    return out


def build_obs(sectors, goal_xy, vel_xy):
    """Observation vector(s) given to the policy.

    sectors: (..., N_SECTORS) distances in m (robot frame);
    goal_xy: (..., 2) goal position relative to the robot, in the robot frame (m);
    vel_xy:  (..., 2) current body velocity in the robot frame (m/s).
    Works on a single robot (1-D inputs) or a batch (2-D inputs).
    """
    sectors = np.asarray(sectors, dtype=np.float64)
    goal_xy = np.asarray(goal_xy, dtype=np.float64)
    vel_xy = np.asarray(vel_xy, dtype=np.float64)
    dist = np.linalg.norm(goal_xy, axis=-1, keepdims=True)
    return np.concatenate([np.minimum(sectors, OBS_RANGE) / OBS_RANGE,
                           goal_xy / GOAL_SCALE, dist / GOAL_SCALE, vel_xy / VMAX], axis=-1)


# ----------------------------------------------------------------- policy

class Policy:
    """Deterministic policy (mean action) of a trained actor-critic, numpy only.

    Loads the actor weights pi_W0, pi_b0, pi_W1, ... from a .npz file written by the
    training script. Hidden layers use tanh, the output is clipped to [-1, 1].
    """

    def __init__(self, path):
        z = np.load(path)
        self.W, self.b = [], []
        i = 0
        while f"pi_W{i}" in z:
            self.W.append(np.array(z[f"pi_W{i}"], dtype=np.float64))
            self.b.append(np.array(z[f"pi_b{i}"], dtype=np.float64))
            i += 1
        if not self.W:
            raise ValueError(f"{path}: no actor weights (pi_W0...) found")
        if self.W[0].shape[0] != OBS_DIM:
            raise ValueError(f"{path}: policy expects {self.W[0].shape[0]} inputs, this code builds {OBS_DIM}")

    def __call__(self, obs):
        """obs (OBS_DIM,) or (N, OBS_DIM) -> action in [-1, 1], shape (2,) or (N, 2)."""
        x = np.asarray(obs, dtype=np.float64)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
        return np.clip(x, -1.0, 1.0)


# ----------------------------------------------------------------- safety

def safety_filter(vel, sectors, robot_radius=0.15, stop_margin=0.05, slow_dist=0.45, vmax=VMAX):
    """Limit the velocity component pointing towards close obstacles.

    For every sector whose distance d is below robot_radius + slow_dist, the speed
    towards that sector is capped:
        v . u_k  <=  vmax * clip((d - stop) / (slow_dist), 0, 1),   stop = robot_radius + stop_margin
    so the robot slows down when it approaches an obstacle and cannot move towards an
    obstacle closer than `stop`. Motion away from or along obstacles is not affected.

    vel: (2,) or (N, 2) body velocity command (m/s); sectors: (N_SECTORS,) or (N, N_SECTORS).
    Returns (filtered velocity, bool or bool array: True where the command was changed).
    """
    v = np.array(vel, dtype=np.float64, copy=True)
    s = np.asarray(sectors, dtype=np.float64)
    single = v.ndim == 1
    if single:
        v, s = v[None, :], s[None, :]
    stop = robot_radius + stop_margin
    limit = vmax * np.clip((s - stop) / slow_dist, 0.0, 1.0)          # (N, S)
    changed = np.zeros(len(v), dtype=bool)
    # Sectors are processed from the closest to the farthest so the most critical
    # constraint is enforced first; a second pass catches the rare interactions.
    order = np.argsort(s, axis=1)
    rows = np.arange(len(v))
    for _ in range(2):
        for j in range(s.shape[1]):
            k = order[:, j]
            active = s[rows, k] < stop + slow_dist
            if not active.any():
                break
            u = SECTOR_DIRS[k]                                            # (N, 2)
            along = (v * u).sum(axis=1)
            excess = along - limit[rows, k]
            hit = active & (excess > 1e-9)
            if hit.any():
                v[hit] -= excess[hit, None] * u[hit]
                changed |= hit
    if single:
        return v[0], bool(changed[0])
    return v, changed


def safety_filter_arc(vel, wz, sectors, horizon=0.6, n_samples=4, robot_radius=0.15, stop_margin=0.05,
                      slow_dist=0.45, vmax=VMAX):
    """Safety filter that also looks where the robot is turning (January 2027).

    When the robot moves AND turns, its direction of motion rotates: after t seconds the
    body velocity, seen in the current robot frame, is turned by wz * t. The plain filter
    only checks the current direction, so a robot reversing or driving forward while turning
    could curve into an obstacle at its side. Here the direction of motion is checked at
    n_samples + 1 instants over `horizon` seconds (0.6 s covers the delays of the robot).
    The translation is SCALED (its direction is kept) by the largest factor in [0, 1] that
    respects, for every one of these directions, the same limits as safety_filter:
        speed towards sector k  <=  vmax * clip((d_k - stop) / slow_dist, 0, 1)
    The rotation itself is never limited: turning on the spot does not bring a round robot
    closer to anything (and is how it gets out of a dead end).

    vel: (2,) or (N, 2) translation (m/s); wz: scalar or (N,) rotation (rad/s);
    sectors: (N_SECTORS,) or (N, N_SECTORS). Returns (filtered translation, changed flag(s)).
    """
    v = np.array(vel, dtype=np.float64, copy=True)
    single = v.ndim == 1
    s = np.asarray(sectors, dtype=np.float64)
    w = np.atleast_1d(np.asarray(wz, dtype=np.float64))
    if single:
        v, s = v[None, :], s[None, :]
    stop = robot_radius + stop_margin
    limit = vmax * np.clip((s - stop) / slow_dist, 0.0, 1.0)          # (N, S)
    active = s < stop + slow_dist
    scale = np.ones(len(v))
    for i in range(n_samples + 1):
        phi = w * horizon * i / n_samples
        c, sn = np.cos(phi), np.sin(phi)
        vi = np.stack([c * v[:, 0] - sn * v[:, 1], sn * v[:, 0] + c * v[:, 1]], axis=1)
        along = vi @ SECTOR_DIRS.T                                        # (N, S) speed towards each sector
        ratio = np.where(active & (along > 1e-9), limit / np.maximum(along, 1e-9), np.inf)
        scale = np.minimum(scale, np.clip(ratio.min(axis=1), 0.0, 1.0))
    out = v * scale[:, None]
    changed = scale < 1.0 - 1e-9
    if single:
        return out[0], bool(changed[0])
    return out, changed


# ----------------------------------------------------------------- kinematics

def mecanum_ik(vx, vy, wz, wheel_radius, lx, ly, max_rpm=None):
    """Body velocity (m/s, m/s, rad/s) -> wheel speeds (rpm) in the order FL, FR, BR, BL.

    Same model as the localization node (forward kinematics) and the ROS simulation:
        w_FL = (vx - vy - (lx+ly) wz) / r      w_FR = (vx + vy + (lx+ly) wz) / r
        w_BR = (vx - vy + (lx+ly) wz) / r      w_BL = (vx + vy - (lx+ly) wz) / r
    If max_rpm is given and a wheel would exceed it, all four are scaled down together,
    which keeps the direction of motion and only reduces the speed.
    """
    k = lx + ly
    to_rpm = 60.0 / (2.0 * math.pi * wheel_radius)
    rpm = np.array([vx - vy - k * wz, vx + vy + k * wz,
                    vx - vy + k * wz, vx + vy - k * wz]) * to_rpm
    if max_rpm is not None:
        m = float(np.abs(rpm).max())
        if m > max_rpm:
            rpm *= max_rpm / m
    return rpm


def rotate_to_robot(dx, dy, theta):
    """World-frame vector (dx, dy) -> robot frame, the robot having heading theta."""
    c, s = math.cos(theta), math.sin(theta)
    return dx * c + dy * s, -dx * s + dy * c
