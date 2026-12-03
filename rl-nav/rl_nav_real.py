"""Training and evaluation of the RL policy in the more realistic simulator (sim_real.py).

Same method as rl_nav.py (actor-critic, TD(lambda) / GAE targets, numpy only), but:
  - the simulator has walls, U-shaped traps, sensor noise, delays and motion errors;
  - observations, actions and the safety filter come from rl_policy.py, the exact code
    that runs on the robot (ROS node rl_controller.py);
  - results are reported over several random seeds (mean +/- standard deviation).

Commands (from the rl-nav folder):
    python rl_nav_real.py train --updates 4000 --seed 0 --policy policy_real.npz
    python rl_nav_real.py eval  --policy policy_real.npz              # realistic sim, with and without safety
    python rl_nav_real.py eval  --policy policy.npz                   # the old policy, same test
    python rl_nav_real.py compare --updates 2000 --seeds 0 1 2        # TD(0) / TD(lambda) / Monte Carlo
    python rl_nav_real.py run --policy policy_real.npz --scene u --png u_trap.png
    python rl_nav_real.py selftest

Results of each command are also written as JSON in results/ (used by plot_results.py).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rl_nav import Agent  # noqa: E402  (same network and optimiser as the original prototype)
from sim_real import RealNavEnv, rl_policy  # noqa: E402

RESULTS = os.path.join(HERE, "results")


def make_safety(env):
    """Safety filter as used on the robot, fed with the sectors the policy just saw."""
    return lambda v: rl_policy.safety_filter(v, env.last_sectors, robot_radius=env.radius)[0]


# ------------------------------------------------------------------ training

def train(updates=4000, n_envs=64, horizon=32, lam=0.9, gamma=0.99, seed=0, out=None, verbose=True,
          realistic=True, init=None):
    env = RealNavEnv(n_envs, seed=seed, realistic=realistic)
    agent = Agent(env.obs_dim, seed=seed)
    if init:                                    # optional warm start from an existing policy
        src = Agent.load(init, env.obs_dim)
        agent.pi, agent.vf, agent.log_std[...] = src.pi, src.vf, src.log_std
        agent.opt_pi.__init__(agent.pi.params() + [agent.log_std], 5e-4)
        agent.opt_vf.__init__(agent.vf.params(), 1e-3)
    rng = np.random.default_rng(seed + 1)
    env.reset(np.arange(n_envs), 0.0)
    obs = env.observe()
    ep_ret = np.zeros(n_envs)
    recent, curve = [], []
    t0 = time.time()
    for it in range(updates):
        diff = min(1.0, it / (0.4 * updates))          # curriculum: more obstacles over time
        O = np.zeros((horizon, n_envs, env.obs_dim)); A = np.zeros((horizon, n_envs, 2))
        R = np.zeros((horizon, n_envs)); V = np.zeros((horizon, n_envs)); NV = np.zeros((horizon, n_envs))
        DONE = np.zeros((horizon, n_envs), dtype=bool)
        for t in range(horizon):
            v = agent.value(obs)
            a = agent.act(obs, rng)
            r, term, trunc, reached, crash = env.step(a)
            ep_ret += r
            done = term | trunc
            nobs = env.observe()
            nv = np.zeros(n_envs)
            if trunc.any():                               # time limit: bootstrap with V(s')
                nv[trunc] = agent.value(nobs[trunc])
            O[t], A[t], R[t], V[t], DONE[t], NV[t] = obs, a, r, v, done, nv
            for i in np.flatnonzero(done):
                recent.append((ep_ret[i], bool(reached[i]), bool(crash[i])))
                ep_ret[i] = 0.0
            if done.any():
                env.reset(np.flatnonzero(done), diff)
                nobs = env.observe()
            obs = nobs
        last_v = agent.value(obs)
        adv = np.zeros((horizon, n_envs)); gae = np.zeros(n_envs)
        for t in reversed(range(horizon)):
            nxt = last_v if t == horizon - 1 else V[t + 1]
            nxt = np.where(DONE[t], NV[t], nxt)
            delta = R[t] + gamma * nxt - V[t]                 # temporal-difference error
            gae = delta + gamma * lam * np.where(DONE[t], 0.0, 1.0) * gae
            adv[t] = gae
        ret = adv + V
        o, a_, ad, rt = O.reshape(-1, env.obs_dim), A.reshape(-1, 2), adv.ravel(), ret.ravel()
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        _, _, g_pi, g_vf = agent.losses_and_grads(o, a_, ad, rt)
        agent.opt_pi.step(g_pi)
        agent.opt_vf.step(g_vf)
        if (it + 1) % 50 == 0 and recent:
            w = recent[-300:]
            row = dict(update=it + 1, difficulty=diff, ret=float(np.mean([x[0] for x in w])),
                       success=float(np.mean([x[1] for x in w])), collision=float(np.mean([x[2] for x in w])))
            curve.append(row)
            if verbose:
                print(f"update {it + 1:5d}/{updates}  difficulty={diff:.2f}  return={row['ret']:7.2f}  "
                      f"success={row['success'] * 100:5.1f}%  collision={row['collision'] * 100:5.1f}%  "
                      f"({time.time() - t0:.0f}s)", flush=True)
    if out:
        agent.save(out)
        if verbose:
            print("policy saved:", out)
    return agent, curve


# ------------------------------------------------------------------ evaluation

def evaluate(policy, episodes=500, seed=123, difficulty=1.0, realistic=True, safety=False):
    """policy: callable obs (N, OBS_DIM) -> action (N, 2). Returns a dict of metrics."""
    env = RealNavEnv(episodes, seed=seed, realistic=realistic)
    env.reset(np.arange(episodes), difficulty)
    ok = np.zeros(episodes, dtype=bool); crash = np.zeros(episodes, dtype=bool)
    alive = np.ones(episodes, dtype=bool); steps = np.zeros(episodes)
    d0 = env.prev_d.copy(); path = np.zeros(episodes); min_clear = np.full(episodes, np.inf)
    sf = make_safety(env) if safety else None
    for _ in range(env.max_steps):
        obs = env.observe()
        before = env.pos.copy()
        _, term, trunc, reached, c = env.step(policy(obs), safety=sf)
        path += np.where(alive, np.linalg.norm(env.pos - before, axis=1), 0.0)
        min_clear = np.where(alive, np.minimum(min_clear, env.clearance() - env.radius), min_clear)
        steps += alive
        ok |= alive & reached; crash |= alive & c
        alive &= ~(term | trunc)
        if not alive.any():
            break
    eff = np.where(ok, d0 / np.maximum(path, 1e-6), np.nan)
    return dict(success=float(ok.mean()), collision=float(crash.mean()), timeout=float(1 - ok.mean() - crash.mean()),
                time_s=float(steps[ok].mean() * env.dt) if ok.any() else float("nan"),
                efficiency=float(np.nanmean(eff)) if ok.any() else float("nan"),
                min_clearance_m=float(np.median(min_clear)))


def deterministic(agent):
    return lambda obs: agent.act(obs, None, deterministic=True)


def save_json(name, data):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(data, f, indent=1)


def fmt(r):
    return (f"success {r['success'] * 100:5.1f}%  collision {r['collision'] * 100:5.1f}%  timeout {r['timeout'] * 100:5.1f}%  "
            f"time {r['time_s']:4.1f}s  efficiency {r['efficiency']:.2f}")


# ------------------------------------------------------------------ demo scenes

SCENES = {
    # name: (start, goal, circles [(x, y, r)], segments [(x1, y1, x2, y2)])
    "circles": ((-2.2, -2.2), (2.2, 2.2), [(0, 0, 0.5), (1.1, -0.9, 0.4), (-0.9, 1.1, 0.4)], []),
    "wall": ((-2.2, 0.0), (2.2, 0.0), [], [(0.0, -1.4, 0.0, 1.4)]),
    "u": ((-2.2, 0.0), (2.2, 0.0), [], [(0.3, -0.8, 0.3, 0.8), (0.3, -0.8, -0.6, -0.8), (0.3, 0.8, -0.6, 0.8)]),
    "corridor": ((-2.2, -2.0), (2.2, 2.0), [(0.9, 0.9, 0.25)],
                 [(-3.0, -0.6, 0.6, -0.6), (-0.6, 0.6, 3.0, 0.6)]),
}


def rollout(policy, scene, realistic=False, safety=True, seed=0):
    start, goal, circles, segments = SCENES[scene]
    env = RealNavEnv(1, seed=seed, realistic=realistic, max_steps=400)
    env.set_scene(start, goal, circles, segments, theta=0.0, half=3.0)
    traj, result = [env.pos[0].copy()], "timeout"
    sf = make_safety(env) if safety else None
    for _ in range(env.max_steps):
        obs = env.observe()
        _, term, trunc, reached, crash = env.step(policy(obs), safety=sf)
        traj.append(env.pos[0].copy())
        if reached[0]:
            result = "REACHED"; break
        if crash[0]:
            result = "COLLISION"; break
    return env, np.array(traj), result


def draw(ax, env, traj, title):
    import matplotlib.patches as mp
    h = env.half[0]
    ax.set_xlim(-h - 0.1, h + 0.1); ax.set_ylim(-h - 0.1, h + 0.1); ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    for c, r in zip(env.cen[0], env.rad[0]):
        if r > 0:
            ax.add_patch(mp.Circle(c, r, color="0.35"))
    for s in env.seg[0]:
        if s[0] < 50:
            ax.plot([s[0], s[2]], [s[1], s[3]], color="0.2", lw=3)
    ax.plot(traj[:, 0], traj[:, 1], "-", color="#2a6fdb", lw=1.8)
    ax.plot(*traj[0], "o", color="#2e9b4f", ms=8)
    ax.plot(*env.goal[0], "*", color="#d6453d", ms=14)
    ax.set_title(title, fontsize=10)


# ------------------------------------------------------------------ self test

def selftest():
    ok = True
    env = RealNavEnv(1, realistic=False)
    env.set_scene((0, 0), (2, 2), circles=[(0, -1, 0.3)], segments=[(1, -0.5, 1, 0.5)], theta=0.0)
    r = env.true_ranges()[0]
    c1 = abs(r[1] - 1.0) < 1e-9 and abs(r[18 * 3 + 1] - 0.7) < 1e-9
    env.theta[0] = np.pi / 2
    r = env.true_ranges()[0]
    c2 = abs(r[18 * 3 + 1] - 1.0) < 1e-9 and abs(r[12 * 3 + 1] - 0.7) < 1e-9
    s1 = rl_policy.scan_to_sectors(env.ray_ang, r, max_range=rl_policy.OBS_RANGE)
    c3 = np.allclose(s1, np.minimum(r, rl_policy.OBS_RANGE).reshape(-1, 3).min(1))
    print("LiDAR ray casting (wall ahead, circle to the right):", "OK" if c1 and c2 else "ERROR")
    print("sector reduction identical to the robot code:", "OK" if c3 else "ERROR")
    # safety filter: obstacle 0.3 m ahead, command full speed ahead -> forward speed must be reduced
    sect = np.full(rl_policy.N_SECTORS, 3.0); sect[0] = 0.3
    v, changed = rl_policy.safety_filter(np.array([0.4, 0.0]), sect)
    c4 = changed and v[0] < 0.4 * (0.3 - 0.2) / 0.45 + 1e-9
    v2, ch2 = rl_policy.safety_filter(np.array([-0.4, 0.0]), sect)      # moving away: unchanged
    c5 = (not ch2) and np.allclose(v2, [-0.4, 0.0])
    print("safety filter (slows towards obstacle, ignores motion away):", "OK" if c4 and c5 else "ERROR")
    # inverse kinematics: pure forward motion -> 4 equal wheel speeds
    rpm = rl_policy.mecanum_ik(0.2, 0.0, 0.0, 0.0325, 0.10, 0.10)
    c6 = np.allclose(rpm, rpm[0]) and abs(rpm[0] - 0.2 / 0.0325 * 60 / (2 * np.pi)) < 1e-9
    print("mecanum inverse kinematics:", "OK" if c6 else "ERROR")
    ok = c1 and c2 and c3 and c4 and c5 and c6
    return ok


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "compare", "run", "selftest"])
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--lam", type=float, default=0.9)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.5, 0.9, 1.0])
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--policy", default="policy_real.npz")
    ap.add_argument("--init", default="", help="warm start from this policy file")
    ap.add_argument("--ideal", action="store_true", help="train/evaluate without noise, delays and walls")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--scene", default="u", choices=sorted(SCENES))
    ap.add_argument("--no-safety", action="store_true")
    ap.add_argument("--png", default="")
    a = ap.parse_args()
    realistic = not a.ideal

    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)

    if a.cmd == "train":
        ag, curve = train(a.updates, a.envs, lam=a.lam, gamma=a.gamma, seed=a.seed, out=a.policy,
                          realistic=realistic, init=a.init or None)
        res = {"no_safety": evaluate(deterministic(ag), a.episodes, realistic=realistic),
               "safety": evaluate(deterministic(ag), a.episodes, realistic=realistic, safety=True)}
        print("evaluation without safety filter:", fmt(res["no_safety"]))
        print("evaluation with    safety filter:", fmt(res["safety"]))
        save_json(f"train_{os.path.splitext(os.path.basename(a.policy))[0]}.json",
                  dict(lam=a.lam, seed=a.seed, updates=a.updates, realistic=realistic, curve=curve, eval=res))

    elif a.cmd == "eval":
        ag = Agent.load(a.policy, rl_policy.OBS_DIM)
        out = {}
        for name, real in (("ideal_sim", False), ("realistic_sim", True)):
            for sname, sf in (("no_safety", False), ("safety", True)):
                r = evaluate(deterministic(ag), a.episodes, realistic=real, safety=sf)
                out[f"{name}/{sname}"] = r
                print(f"{name:14s} {sname:9s} {fmt(r)}", flush=True)
        save_json(f"eval_{os.path.splitext(os.path.basename(a.policy))[0]}.json", out)

    elif a.cmd == "compare":
        rows = []
        for lam in a.lams:
            for seed in a.seeds:
                ag, curve = train(a.updates, a.envs, lam=lam, gamma=a.gamma, seed=seed, verbose=False,
                                  realistic=realistic)
                r = evaluate(deterministic(ag), a.episodes, realistic=realistic)
                rows.append(dict(lam=lam, seed=seed, curve=curve, **r))
                print(f"lambda={lam:.1f} seed={seed}  {fmt(r)}", flush=True)
                save_json(f"compare_{a.updates}_lam{'-'.join(str(x) for x in a.lams)}.json", rows)
        print("\nlambda | success (mean +/- std) | collisions (mean +/- std)")
        for lam in a.lams:
            s = [x["success"] for x in rows if x["lam"] == lam]; c = [x["collision"] for x in rows if x["lam"] == lam]
            print(f"  {lam:.1f}  |   {np.mean(s) * 100:5.1f} +/- {np.std(s) * 100:4.1f} %   |   "
                  f"{np.mean(c) * 100:5.1f} +/- {np.std(c) * 100:4.1f} %")

    elif a.cmd == "run":
        import matplotlib
        matplotlib.use("Agg" if a.png else matplotlib.get_backend())
        import matplotlib.pyplot as plt
        ag = Agent.load(a.policy, rl_policy.OBS_DIM)
        env, traj, result = rollout(deterministic(ag), a.scene, realistic=realistic, safety=not a.no_safety)
        length = float(np.linalg.norm(np.diff(traj, axis=0), axis=1).sum())
        print(f"{a.scene}: {result} in {(len(traj) - 1) * env.dt:.1f} s, path {length:.2f} m")
        fig, ax = plt.subplots(figsize=(6, 6))
        draw(ax, env, traj, f"{a.scene}: {result}, {(len(traj) - 1) * env.dt:.1f} s")
        if a.png:
            fig.savefig(a.png, dpi=110, bbox_inches="tight")
            print("image:", a.png)
        else:
            plt.show()


if __name__ == "__main__":
    main()
