"""Figures for the report, from the JSON files written in results/ by rl_nav_real.py.

    python plot_results.py            # writes results/fig_*.png

  fig_outcomes.png        success / timeout / collision of the policy trained in the ideal simulator and the two new ones
                          in the realistic simulator, with and without safety filter
  fig_lambda.png          TD(0) / TD(lambda) / Monte Carlo: mean +/- std over seeds
  fig_learning.png        learning curves (success rate during training) per lambda
  fig_scenes.png          trajectories of policy_mio (with safety filter) on 4 test scenes
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, INK, INK2 = "#b8b8b8", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cfcfcf", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True})


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


POLICIES = (("Trained in ideal sim", "policy"), ("Fine-tuning 4000", "policy_mio"),
            ("From scratch 8000", "policy_zero8000"))


def fig_outcomes():
    """Outcomes of each policy in the realistic simulator, without and with the safety filter.
    Needs results/eval_<policy>.json, written by:  python rl_nav_real.py eval --policy <policy>.npz"""
    rows = []
    for label, name in POLICIES:
        fname = f"eval_{name}.json"
        if not os.path.exists(os.path.join(RES, fname)):
            print("missing", fname, "-> run: python rl_nav_real.py eval --policy", name + ".npz")
            continue
        d = load(fname)
        rows.append((f"{label}, no filter", d["realistic_sim/no_safety"]))
        rows.append((f"{label}, safety filter", d["realistic_sim/safety"]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1].astype(float)
    left = np.zeros(len(rows))
    for key, color, name in (("success", BLUE, "reached goal"), ("timeout", GRAY, "timeout (30 s)"),
                             ("collision", ORANGE, "collision")):
        vals = np.array([r[1][key] for r in rows]) * 100
        ax.barh(y, vals, left=left, color=color, height=0.62, label=name, edgecolor="white", linewidth=2)
        for yi, l, v in zip(y, left, vals):
            if v >= 6:
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if color != GRAY else INK)
        left += vals
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 100); ax.set_xlabel("share of the same 500 random scenes, realistic simulator (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_outcomes.png"), dpi=150)
    plt.close(fig)


def compare_rows():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "compare_*.json"))):
        rows += load(os.path.basename(f))
    return rows


def fig_lambda():
    rows = compare_rows()
    if not rows:
        return
    lams = sorted({r["lam"] for r in rows})
    names = {0.0: "TD(0)\nlambda=0", 1.0: "~Monte Carlo\nlambda=1"}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(lams)); w = 0.36
    for off, key, color, name in ((-w / 2, "success", BLUE, "reached goal"), (w / 2, "collision", ORANGE, "collision")):
        m = [np.mean([r[key] for r in rows if r["lam"] == l]) * 100 for l in lams]
        s = [np.std([r[key] for r in rows if r["lam"] == l]) * 100 for l in lams]
        ax.bar(x + off, m, w * 0.92, color=color, label=name, yerr=s, capsize=3,
               error_kw=dict(ecolor=INK2, lw=1))
        for xi, mi in zip(x + off, m):
            ax.text(xi, 1.5, f"{mi:.0f}", ha="center", va="bottom", fontsize=8, color="white")
    n_seeds = len({r["seed"] for r in rows})
    ax.set_xticks(x, [names.get(l, f"TD(lambda)\nlambda={l}") for l in lams])
    ax.set_ylabel("% of test episodes"); ax.set_ylim(0, 100)
    ax.set_title(f"Same training budget ({rows[0]['curve'][-1]['update']} updates), mean +/- std over {n_seeds} seeds",
                 fontsize=10, color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_lambda.png"), dpi=150)
    plt.close(fig)


def fig_learning():
    rows = compare_rows()
    if not rows:
        return
    lams = sorted({r["lam"] for r in rows})
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for lam, color in zip(lams, (BLUE, ORANGE, AQUA, YELLOW)):
        curves = [r["curve"] for r in rows if r["lam"] == lam]
        n = min(len(c) for c in curves)
        u = [c["update"] for c in curves[0][:n]]
        sm = np.array([[c[i]["success"] for i in range(n)] for c in curves]) * 100
        ax.plot(u, sm.mean(0), color=color, lw=2, label=f"lambda={lam}")
        ax.fill_between(u, sm.min(0), sm.max(0), color=color, alpha=0.12, lw=0)
    ax.set_xlabel("training update"); ax.set_ylabel("success during training (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=4, loc="upper left")
    ax.set_title("Mean over seeds (band = min to max); obstacles increase until 40 % of training",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_learning.png"), dpi=150)
    plt.close(fig)


def fig_scenes(policy="policy_mio.npz"):
    sys.path.insert(0, HERE)
    from rl_nav import Agent
    from rl_nav_real import SCENES, deterministic, draw, rl_policy, rollout
    path = os.path.join(HERE, policy)
    if not os.path.exists(path):
        return
    ag = Agent.load(path, rl_policy.OBS_DIM)
    fig, axs = plt.subplots(1, len(SCENES), figsize=(3.4 * len(SCENES), 3.6))
    for ax, name in zip(axs, ["circles", "wall", "corridor", "u"]):
        env, traj, result = rollout(deterministic(ag), name, realistic=True, safety=True, seed=1)
        draw(ax, env, traj, f"{name}: {result.lower()}, {(len(traj) - 1) * env.dt:.1f} s")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_scenes.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_outcomes(); fig_lambda(); fig_learning(); fig_scenes()
    print("figures written in", RES)
