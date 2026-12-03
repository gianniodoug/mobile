"""
Analyse des essais au sol en ligne droite (comparaison pid / state / lq / lqi).

Lit des enregistrements `ros2 bag record` et produit, pour la soutenance :
    - une figure par essai : écart latéral et cap en fonction de la distance, vitesses des roues, PWM ;
    - des figures de comparaison entre modes : écart latéral, cap, correction ICP, synthèse en barres ;
    - synthese.csv (une ligne par essai), synthese_par_mode.csv (moyenne et écart-type par mode)
      et tableau.tex (tableau LaTeX prêt à copier dans le rapport ou les diapositives).

Fonctionne sans ROS (bibliothèque rosbags) : on peut l'exécuter sur le Mac après avoir copié les bags.

Enregistrement d'un essai (sur la Raspberry, robot parallèle à un mur) : ros2 run robot essai_ligne lqi
(voir essai_ligne.py ; le bag s'appelle essai_<mode>_<n> et contient /robot/lidar).
Le nom du bag doit contenir le mode : pid, state, lq ou lqi (essai_lq_2, essai_state_3...).

Trois estimations de la trajectoire sont comparées :
    - localisation (/robot/pos, odométrie + ICP) : ce que croit le robot, et ce que le correcteur ramène à 0 ;
    - odométrie seule, recalculée depuis les encodeurs ;
    - lidar/mur (RÉFÉRENCE) : distance et angle par rapport au mur, mesurés sur chaque scan (lidar_mur.py),
      sans encodeurs ni ICP. Nécessite /robot/lidar dans le bag et un mur droit le long du trajet.

Mesures au mètre ruban (FACULTATIVES, option --mesures) : un CSV
    essai,distance_m,ecart_m
    essai_lqi_1,2,0.01
    essai_lqi_1,4,0.02
avec ecart_m > 0 si le robot est à GAUCHE de la ligne (même convention que y).

Usage :
    python3 analyse_essais.py essai_state_1 essai_lq_1 essai_lqi_1 --mesures mesures.csv
    python3 analyse_essais.py essais/*  --sortie resultats  --seuil 0.05
Dépendances : pip install rosbags matplotlib numpy
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

if __package__ in (None, ""):
    # Exécuté directement (python3 analyse_essais.py) : rend le paquet robot importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot.robot_config import (WHEEL_RADIUS, LX, LY, ENCODER_NOISE_THRESHOLD,  # noqa: E402
                                LIDAR_ANGLE_SENS, LIDAR_ANGLE_OFFSET)
from robot.lidar_mur import WallTracker, choose_wall, find_walls, scan_to_xy  # noqa: E402
from robot.state_feedback import T  # noqa: E402

WHEELS = ("FL", "FR", "BR", "BL")
MODES_ORDER = ("pid", "state", "lq", "lqi")
DISTANCES = (2.0, 4.0, 6.0, 8.0)  # distances (m) auxquelles on relève l'écart latéral
STEADY_DELAY = 2.0                 # s : début du régime établi après la consigne
MIN_RUN_DURATION = 3.0             # s : segments plus courts ignorés
ICP_JUMP_ANGLE = math.radians(0.05)  # saut de (pose - odométrie) compté comme une correction ICP
ICP_JUMP_DIST = 0.002

# Couleurs (palette catégorielle de référence, ordre fixe ; une couleur suit toujours le même mode / la même roue)
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MODE_COLOR = {m: PALETTE[i] for i, m in enumerate(MODES_ORDER)}
MODE_COLOR["inconnu"] = "#7a7974"
WHEEL_COLOR = dict(zip(WHEELS, PALETTE[:4]))
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODE_LABEL = {"pid": "PID par roue", "state": "Retour d'état (pôles)", "lq": "LQ", "lqi": "LQI", "inconnu": "?"}

# Définitions des messages du paquet msgs (copiées de robot_ws/src/msgs/msgs)
MSG_DEFS = {
    "msgs/msg/RPMs": "float32 front_left_rpm\nfloat32 front_right_rpm\nfloat32 back_right_rpm\nfloat32 back_left_rpm\n",
    "msgs/msg/WheelSpeeds": ("int16 front_left_wheel_speed\nint16 front_right_wheel_speed\n"
                             "int16 back_right_wheel_speed\nint16 back_left_wheel_speed\n"),
    "msgs/msg/AsservParamChange": "string wheel_id\nstring param_id\nfloat32 new_value\n",
    "msgs/msg/Lidar": "float32[] angles\nfloat32[] distances\n",
}
SOURCE_LABEL = {"mur": "lidar/mur", "mesure": "mesure au mètre", "pose": "localisation"}

C_V = 2.0 / WHEEL_RADIUS * 30.0 / math.pi                 # RPM.s/m   (pdf, section « La matrice T »)
C_THETA = 2.0 * (LX + LY) / WHEEL_RADIUS * 30.0 / math.pi  # RPM.s/rad


def wrap(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


# ----------------------------------------------------------------------------------------------------------------------
# Lecture des bags
# ----------------------------------------------------------------------------------------------------------------------

@dataclass
class BagData:
    name: str
    enc_t: np.ndarray = field(default_factory=lambda: np.zeros(0))      # s
    enc: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))   # RPM, ordre FL FR BR BL
    pwm_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pwm: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    cmd_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cmd: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    pos_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))   # x, y, theta
    lidar_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    lidar: list = field(default_factory=list)                           # [(angles, distances)]


def read_bag(path: str) -> BagData:
    try:
        from rosbags.rosbag2 import Reader
        from rosbags.typesys import Stores, get_typestore, get_types_from_msg
    except ImportError:
        sys.exit("Il manque la bibliothèque rosbags : pip install rosbags matplotlib numpy")

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    types = {}
    for name, text in MSG_DEFS.items():
        types.update(get_types_from_msg(text, name))
    typestore.register(types)

    data = BagData(name=os.path.basename(os.path.normpath(path)))
    rows = {"/robot/encoders": [], "/robot/wheels": [], "/robot/command": [], "/robot/pos": [], "/robot/lidar": []}
    with Reader(path) as reader:
        conns = [c for c in reader.connections if c.topic in rows]
        missing = set(rows) - {c.topic for c in conns}
        if missing:
            print(f"  [{data.name}] topics absents du bag : {', '.join(sorted(missing))}")
        for conn, stamp, raw in reader.messages(connections=conns):
            msg = typestore.deserialize_cdr(raw, conn.msgtype)
            t = stamp * 1e-9
            if conn.topic == "/robot/lidar":
                rows[conn.topic].append((t, np.asarray(msg.angles, float), np.asarray(msg.distances, float)))
            elif conn.topic == "/robot/pos":
                rows[conn.topic].append((t, msg.x, msg.y, msg.theta))
            elif conn.topic == "/robot/wheels":
                rows[conn.topic].append((t, msg.front_left_wheel_speed, msg.front_right_wheel_speed,
                                         msg.back_right_wheel_speed, msg.back_left_wheel_speed))
            else:
                rows[conn.topic].append((t, msg.front_left_rpm, msg.front_right_rpm,
                                         msg.back_right_rpm, msg.back_left_rpm))

    def split(r, ncol):
        a = np.array(r, dtype=float).reshape(-1, ncol + 1)
        return a[:, 0], a[:, 1:]

    data.enc_t, data.enc = split(rows["/robot/encoders"], 4)
    data.pwm_t, data.pwm = split(rows["/robot/wheels"], 4)
    data.cmd_t, data.cmd = split(rows["/robot/command"], 4)
    data.pos_t, data.pos = split(rows["/robot/pos"], 3)
    data.lidar_t = np.array([r[0] for r in rows["/robot/lidar"]])
    data.lidar = [(r[1], r[2]) for r in rows["/robot/lidar"]]
    return data


def mode_from_name(name: str) -> str:
    for m in ("lqi", "lq", "state", "pid"):  # lqi avant lq
        if re.search(rf"(^|[_\-.]){m}($|[_\-.\d])", name.lower()):
            return m
    return "inconnu"


def read_measurements(path: str | None) -> dict[str, np.ndarray]:
    """{nom d'essai : tableau (distance_m, ecart_m)}, le point (0, 0) est ajouté."""
    out: dict[str, list] = {}
    if not path:
        return {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                out.setdefault(row["essai"].strip(), []).append((float(row["distance_m"]), float(row["ecart_m"])))
            except (KeyError, ValueError):
                print(f"  ligne ignorée dans {path} : {row}")
    return {k: np.array(sorted([(0.0, 0.0)] + v)) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------------------------------
# Analyse d'un essai
# ----------------------------------------------------------------------------------------------------------------------

@dataclass
class Run:
    name: str
    mode: str
    t0: float
    t1: float
    rpm_c: float                      # consigne moyenne (RPM), nan si inconnue
    # séries temporelles relatives à t0
    enc_t: np.ndarray
    enc: np.ndarray
    cmd_c: np.ndarray                 # consigne par roue
    pwm_t: np.ndarray
    pwm: np.ndarray
    # trajectoires dans le repère de la ligne (s : le long de la ligne, d : écart latéral, h : cap - cap initial)
    pose_t: np.ndarray
    pose_s: np.ndarray
    pose_d: np.ndarray
    pose_h: np.ndarray
    odo_t: np.ndarray
    odo_s: np.ndarray
    odo_d: np.ndarray
    odo_h: np.ndarray
    corr_d: np.ndarray                # correction ICP cumulée (pose - odométrie) aux instants de pose_t
    corr_h: np.ndarray
    meas: np.ndarray | None           # mesures au mètre (distance, écart)
    mur_s: np.ndarray = field(default_factory=lambda: np.zeros(0))   # référence lidar/mur
    mur_d: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mur_h: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mur_info: str = ""
    mur_wall_y: float = float("nan")   # position du mur (m, > 0 à gauche) dans le repère de la ligne
    mur_vu_pct: float = float("nan")
    metrics: dict = field(default_factory=dict)


def find_runs(b: BagData) -> list[tuple[float, float, np.ndarray | None]]:
    """Segments (début, fin, consigne) pendant lesquels une consigne non nulle est active."""
    end = max([a[-1] for a in (b.enc_t, b.pos_t, b.pwm_t, b.cmd_t) if len(a)], default=0.0)
    runs = []
    if len(b.cmd_t):
        active = np.any(b.cmd != 0, axis=1)
        start = None
        for t, a, c in zip(b.cmd_t, active, b.cmd):
            if a and start is None:
                start, cmd = t, c
            elif not a and start is not None:
                runs.append((start, t, cmd))
                start = None
        if start is not None:
            runs.append((start, end, cmd))
    elif len(b.enc_t):
        # Pas de /robot/command (enregistrement lancé après setrpm) : on se base sur les encodeurs
        moving = np.mean(np.abs(b.enc), axis=1) > 5.0
        idx = np.flatnonzero(moving)
        if len(idx):
            runs.append((b.enc_t[idx[0]], b.enc_t[idx[-1]], None))
    return [r for r in runs if r[1] - r[0] >= MIN_RUN_DURATION]


def odometry(enc_t, enc, x0, y0, th0):
    """Même intégration que localization.py (sans ICP)."""
    w = enc * 2.0 * math.pi / 60.0
    fl, fr, br, bl = w.T
    vx = WHEEL_RADIUS / 4.0 * (fl + fr + bl + br)
    vy = WHEEL_RADIUS / 4.0 * (-fl + fr + bl - br)
    wz = WHEEL_RADIUS / (4.0 * (LX + LY)) * (-fl + fr - bl + br)
    x, y, th = [x0], [y0], [th0]
    for k in range(1, len(enc_t)):
        dt = min(max(enc_t[k] - enc_t[k - 1], 1e-4), 1.0)
        if max(abs(fl[k]), abs(fr[k]), abs(bl[k]), abs(br[k])) < ENCODER_NOISE_THRESHOLD:
            x.append(x[-1]); y.append(y[-1]); th.append(th[-1])
            continue
        c, s = math.cos(th[-1]), math.sin(th[-1])
        x.append(x[-1] + (vx[k] * c - vy[k] * s) * dt)
        y.append(y[-1] + (vx[k] * s + vy[k] * c) * dt)
        th.append(float(wrap(th[-1] + wz[k] * dt)))
    return np.array(x), np.array(y), np.array(th)


def line_frame(x, y, th, x0, y0, th0):
    dx, dy = x - x0, y - y0
    s = math.cos(th0) * dx + math.sin(th0) * dy
    d = -math.sin(th0) * dx + math.cos(th0) * dy
    return s, d, wrap(th - th0)


def at_distance(s, v, dist):
    """Valeur de v quand le robot a parcouru dist le long de la ligne (nan si jamais atteint)."""
    if len(s) == 0 or np.nanmax(s) < dist:
        return float("nan")
    k = int(np.argmax(s >= dist))
    if k == 0:
        return float(v[0])
    return float(np.interp(dist, [s[k - 1], s[k]], [v[k - 1], v[k]]))


def first_exceed(s, d, threshold):
    """Distance parcourue quand |d| dépasse le seuil pour la première fois (nan si jamais)."""
    idx = np.flatnonzero(np.abs(d) > threshold)
    return float(s[idx[0]]) if len(idx) else float("nan")


run_wall_y: dict[str, float] = {}


def wall_reference(b: BagData, t0: float, t1: float, enc_t, odo_s, side: str, label: str):
    """Écart latéral et cap mesurés par rapport au mur sur chaque scan (lidar_mur.py)."""
    empty = np.zeros(0)
    if not len(b.lidar_t):
        return empty, empty, empty, "", float("nan")
    idx = np.flatnonzero((b.lidar_t >= t0) & (b.lidar_t <= t1))
    before = np.flatnonzero(b.lidar_t <= t0)
    start = before[-1] if len(before) else (idx[0] if len(idx) else None)
    if start is None:
        return empty, empty, empty, "", float("nan")
    wall = choose_wall(find_walls(scan_to_xy(*b.lidar[start], LIDAR_ANGLE_SENS, LIDAR_ANGLE_OFFSET)), side)
    if wall is None:
        print(f"  [{label}] aucun mur droit parallèle au départ : pas de référence lidar/mur")
        return empty, empty, empty, "", float("nan")
    tracker = WallTracker(wall)
    t, d, h = [], [], []
    for k in idx:
        res = tracker.update(scan_to_xy(*b.lidar[k], LIDAR_ANGLE_SENS, LIDAR_ANGLE_OFFSET))
        if res is not None:
            t.append(b.lidar_t[k]); d.append(res[0]); h.append(res[1])
    seen = 100.0 * len(t) / max(len(idx), 1)
    info = f"mur à {wall.side_name}, {wall.rho:.2f} m"
    run_wall_y[label] = wall.side * wall.rho
    if len(t) < 2 or len(enc_t) < 2:
        return empty, empty, empty, info, seen
    s = np.interp(np.array(t), enc_t, odo_s)  # distance parcourue : odométrie (erreur de quelques %)
    return s, np.array(d), np.array(h), info, seen


def analyse_run(b: BagData, t0: float, t1: float, cmd, meas, label: str, threshold: float,
                wall_side: str = "auto") -> Run | None:
    sel_pos = (b.pos_t >= t0) & (b.pos_t <= t1)
    if not np.any(sel_pos):
        print(f"  [{label}] pas de /robot/pos pendant l'essai : ignoré")
        return None
    before = np.flatnonzero(b.pos_t <= t0)
    i0 = before[-1] if len(before) else np.flatnonzero(sel_pos)[0]
    x0, y0, th0 = b.pos[i0]

    sel_enc = (b.enc_t >= t0) & (b.enc_t <= t1)
    enc_t, enc = b.enc_t[sel_enc], b.enc[sel_enc]
    ox, oy, oth = odometry(enc_t, enc, x0, y0, th0) if len(enc_t) else (np.zeros(0),) * 3

    pose_t = b.pos_t[sel_pos]
    px, py, pth = b.pos[sel_pos].T
    pose_s, pose_d, pose_h = line_frame(px, py, pth, x0, y0, th0)
    odo_s, odo_d, odo_h = line_frame(ox, oy, oth, x0, y0, th0)

    # Correction ICP cumulée = pose publiée - odométrie seule (odométrie interpolée aux instants de pose)
    if len(enc_t) > 1:
        corr_d = pose_d - np.interp(pose_t, enc_t, odo_d)
        corr_h = wrap(pose_h - np.interp(pose_t, enc_t, np.unwrap(odo_h)))
    else:
        corr_d = corr_h = np.full(len(pose_t), np.nan)

    sel_pwm = (b.pwm_t >= t0) & (b.pwm_t <= t1)
    cmd_c = np.asarray(cmd, dtype=float) if cmd is not None else np.full(4, np.nan)
    run = Run(
        name=label, mode=mode_from_name(b.name), t0=t0, t1=t1, rpm_c=float(np.mean(cmd_c)),
        enc_t=enc_t - t0, enc=enc, cmd_c=cmd_c, pwm_t=b.pwm_t[sel_pwm] - t0, pwm=b.pwm[sel_pwm],
        pose_t=pose_t - t0, pose_s=pose_s, pose_d=pose_d, pose_h=pose_h,
        odo_t=enc_t - t0, odo_s=odo_s, odo_d=odo_d, odo_h=odo_h,
        corr_d=corr_d, corr_h=corr_h, meas=meas,
    )
    run.mur_s, run.mur_d, run.mur_h, run.mur_info, run.mur_vu_pct = wall_reference(
        b, t0, t1, enc_t, odo_s, wall_side, label)
    run.mur_wall_y = run_wall_y.get(label, float("nan"))
    run.metrics = metrics(run, threshold)
    return run


def metrics(r: Run, threshold: float) -> dict:
    m: dict[str, float | str] = {"essai": r.name, "mode": r.mode}
    duration = r.t1 - r.t0
    m["duree_s"] = duration
    m["consigne_rpm"] = r.rpm_c
    m["distance_m"] = float(np.nanmax(r.pose_s)) if len(r.pose_s) else float("nan")
    m["vitesse_m_s"] = m["distance_m"] / duration if duration > 0 else float("nan")

    # Écart latéral et cap à 2, 4, 6, 8 m : localisation (pose), odométrie seule, mesure au mètre
    for dist in DISTANCES:
        k = f"{dist:g}m"
        m[f"ecart_pose_{k}_cm"] = 100 * at_distance(r.pose_s, r.pose_d, dist)
        m[f"ecart_odo_{k}_cm"] = 100 * at_distance(r.odo_s, r.odo_d, dist)
        m[f"cap_pose_{k}_deg"] = math.degrees(at_distance(r.pose_s, r.pose_h, dist))
        m[f"ecart_mesure_{k}_cm"] = (100 * float(np.interp(dist, r.meas[:, 0], r.meas[:, 1], right=np.nan))
                                     if r.meas is not None and r.meas[-1, 0] >= dist else float("nan"))
        m[f"ecart_mur_{k}_cm"] = 100 * at_distance(r.mur_s, r.mur_d, dist)
        m[f"cap_mur_{k}_deg"] = math.degrees(at_distance(r.mur_s, r.mur_h, dist))
    m["ecart_pose_max_cm"] = 100 * float(np.max(np.abs(r.pose_d)))
    m["ecart_pose_fin_cm"] = 100 * float(r.pose_d[-1])
    m["ecart_odo_fin_cm"] = 100 * float(r.odo_d[-1]) if len(r.odo_d) else float("nan")
    m["cap_pose_fin_deg"] = math.degrees(float(r.pose_h[-1]))
    m["cap_odo_fin_deg"] = math.degrees(float(r.odo_h[-1])) if len(r.odo_h) else float("nan")
    m["decrochage_pose_m"] = first_exceed(r.pose_s, r.pose_d, threshold)
    m["decrochage_odo_m"] = first_exceed(r.odo_s, r.odo_d, threshold)
    has_mur = len(r.mur_d) > 0
    m["mur"] = r.mur_info
    m["mur_vu_pct"] = r.mur_vu_pct
    m["ecart_mur_fin_cm"] = 100 * float(r.mur_d[-1]) if has_mur else float("nan")
    m["ecart_mur_max_cm"] = 100 * float(np.max(np.abs(r.mur_d))) if has_mur else float("nan")
    m["cap_mur_fin_deg"] = math.degrees(float(r.mur_h[-1])) if has_mur else float("nan")
    m["decrochage_mur_m"] = first_exceed(r.mur_s, r.mur_d, threshold) if has_mur else float("nan")
    if r.meas is not None:
        fine = np.linspace(0, r.meas[-1, 0], 400)
        m["decrochage_mesure_m"] = first_exceed(fine, np.interp(fine, r.meas[:, 0], r.meas[:, 1]), threshold)
    else:
        m["decrochage_mesure_m"] = float("nan")

    # Localisation : corrections ICP et trous dans /robot/pos
    jumps = np.flatnonzero((np.abs(np.diff(r.corr_h)) > ICP_JUMP_ANGLE) | (np.abs(np.diff(r.corr_d)) > ICP_JUMP_DIST))
    m["icp_corrections"] = int(len(jumps))
    m["icp_derniere_m"] = float(r.pose_s[jumps[-1] + 1]) if len(jumps) else float("nan")
    m["icp_correction_cap_fin_deg"] = math.degrees(float(r.corr_h[-1]))
    m["icp_correction_ecart_fin_cm"] = 100 * float(r.corr_d[-1])
    m["pose_trou_max_s"] = float(np.max(np.diff(r.pose_t))) if len(r.pose_t) > 1 else float("nan")

    # Roues : démarrage, erreur en régime établi, saturation
    if len(r.enc_t):
        z = r.enc @ T.T  # modes x, y, theta, t
        z_c = T @ r.cmd_c
        start = r.enc_t <= 3.0
        if z_c[0] and np.any(start):
            m["depassement_pct"] = 100 * (float(np.max(z[start, 0])) / z_c[0] - 1.0)
            outside = np.flatnonzero(np.abs(z[:, 0] - z_c[0]) > 0.05 * abs(z_c[0]))
            m["etablissement_5pct_s"] = float(r.enc_t[outside[-1]]) if len(outside) else 0.0
        else:
            m["depassement_pct"] = m["etablissement_5pct_s"] = float("nan")
        steady = r.enc_t >= STEADY_DELAY
        if np.any(steady):
            err = r.enc[steady] - r.cmd_c
            for i, w in enumerate(WHEELS):
                m[f"biais_{w}_rpm"] = float(np.mean(err[:, i]))
                m[f"rms_{w}_rpm"] = float(np.sqrt(np.mean(err[:, i] ** 2)))
            # Vitesse de rotation moyenne vue par les encodeurs, convertie en degrés par mètre parcouru
            omega = float(np.mean(z[steady, 2])) / C_THETA
            v = float(np.mean(z[steady, 0])) / C_V
            m["derive_cap_encodeurs_deg_par_m"] = math.degrees(omega / v) if v else float("nan")
    if len(r.pwm):
        sat = np.abs(r.pwm) >= 255
        for i, w in enumerate(WHEELS):
            m[f"saturation_{w}_pct"] = 100 * float(np.mean(sat[:, i]))
            m[f"pwm_moy_{w}"] = float(np.mean(np.abs(r.pwm[:, i])))
    return m


# ----------------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------------

def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 1.8, "legend.frameon": False, "legend.fontsize": 9,
    })
    return plt


def save(fig, folder, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"))


def mark_threshold(ax, threshold):
    for sgn in (1, -1):
        ax.axhline(sgn * 100 * threshold, color=INK_2, lw=0.8, ls=":", zorder=1)


def plot_run(plt, r: Run, folder: str, threshold: float):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), constrained_layout=True)
    title = f"{r.name} — {MODE_LABEL.get(r.mode, r.mode)}"
    if not math.isnan(r.rpm_c):
        title += f", consigne {r.rpm_c:g} RPM"
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")

    ax = axes[0, 0]
    ax.plot(r.pose_s, 100 * r.pose_d, color=PALETTE[0], label="localisation (/robot/pos)")
    if len(r.odo_s):
        ax.plot(r.odo_s, 100 * r.odo_d, color=PALETTE[1], ls="--", label="odométrie seule (encodeurs)")
    if len(r.mur_s):
        ax.plot(r.mur_s, 100 * r.mur_d, color=INK, lw=2.2, label=f"lidar/mur, référence ({r.mur_info})")
    if r.meas is not None:
        ax.plot(r.meas[:, 0], 100 * r.meas[:, 1], "o", color=INK, mfc="white", ms=7, mew=1.5, label="mesure au mètre")
    mark_threshold(ax, threshold)
    ax.set(title="Écart latéral à la ligne", xlabel="distance parcourue (m)", ylabel="écart (cm), > 0 = à gauche")
    ax.legend(loc="best")

    ax = axes[0, 1]
    ax.plot(r.pose_s, np.degrees(r.pose_h), color=PALETTE[0], label="localisation")
    if len(r.odo_s):
        ax.plot(r.odo_s, np.degrees(r.odo_h), color=PALETTE[1], ls="--", label="odométrie seule")
    if len(r.mur_s):
        ax.plot(r.mur_s, np.degrees(r.mur_h), color=INK, lw=2.2, label="lidar/mur (référence)")
    ax.set(title="Cap par rapport au cap initial", xlabel="distance parcourue (m)", ylabel="cap (°), > 0 = à gauche")
    ax.legend(loc="best")

    ax = axes[1, 0]
    for i, w in enumerate(WHEELS):
        if len(r.enc_t):
            ax.plot(r.enc_t, r.enc[:, i], color=WHEEL_COLOR[w], lw=1.4, label=w)
    if not math.isnan(r.rpm_c):
        ax.axhline(r.rpm_c, color=INK, lw=1, ls="--", label="consigne")
    ax.set(title="Vitesse des roues (encodeurs)", xlabel="temps (s)", ylabel="RPM")
    ax.legend(loc="lower right", ncol=5)

    ax = axes[1, 1]
    for i, w in enumerate(WHEELS):
        if len(r.pwm_t):
            ax.plot(r.pwm_t, r.pwm[:, i], color=WHEEL_COLOR[w], lw=1.4, label=w)
    for lim in (255, -255):
        ax.axhline(lim, color=INK_2, lw=0.8, ls=":")
    ax.set(title="PWM envoyée (saturation à ±255)", xlabel="temps (s)", ylabel="PWM")
    ax.legend(loc="lower right", ncol=4)
    save(fig, folder, r.name if r.name.startswith("essai") else f"essai_{r.name}")
    plt.close(fig)


def mode_legend(ax, runs):
    from matplotlib.lines import Line2D
    present = [m for m in (*MODES_ORDER, "inconnu") if any(r.mode == m for r in runs)]
    ax.legend([Line2D([], [], color=MODE_COLOR[m], lw=2.5) for m in present],
              [MODE_LABEL[m] for m in present], loc="best")


def plot_comparison(plt, runs: list[Run], folder: str, threshold: float):
    has_meas = any(r.meas is not None for r in runs)
    has_mur = any(len(r.mur_s) for r in runs)
    panels = [("localisation (/robot/pos)", "pose"), ("odométrie seule (encodeurs)", "odo")]
    if has_mur:
        panels.append(("lidar/mur (référence)", "mur"))
    if has_meas:
        panels.append(("mesure au mètre (référence)", "meas"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.4), sharey=True, constrained_layout=True)
    fig.suptitle("Écart latéral à la ligne selon le mode de commande", x=0.01, ha="left", fontweight="bold")
    for ax, (title, src) in zip(np.atleast_1d(axes), panels):
        for r in runs:
            c = MODE_COLOR.get(r.mode, MODE_COLOR["inconnu"])
            if src == "pose":
                ax.plot(r.pose_s, 100 * r.pose_d, color=c, alpha=0.9)
            elif src == "odo" and len(r.odo_s):
                ax.plot(r.odo_s, 100 * r.odo_d, color=c, alpha=0.9)
            elif src == "mur" and len(r.mur_s):
                ax.plot(r.mur_s, 100 * r.mur_d, color=c, alpha=0.9)
            elif src == "meas" and r.meas is not None:
                ax.plot(r.meas[:, 0], 100 * r.meas[:, 1], "o-", color=c, ms=6)
        mark_threshold(ax, threshold)
        ax.set(title=title, xlabel="distance parcourue (m)")
    np.atleast_1d(axes)[0].set_ylabel("écart latéral (cm), > 0 = à gauche")
    mode_legend(np.atleast_1d(axes)[0], runs)
    save(fig, folder, "comparaison_ecart")
    plt.close(fig)

    ncap = 3 if has_mur else 2
    fig, axes = plt.subplots(1, ncap, figsize=(5.2 * ncap, 4.2), sharey=True, constrained_layout=True)
    fig.suptitle("Cap par rapport au cap initial", x=0.01, ha="left", fontweight="bold")
    for r in runs:
        c = MODE_COLOR.get(r.mode, MODE_COLOR["inconnu"])
        axes[0].plot(r.pose_s, np.degrees(r.pose_h), color=c)
        if len(r.odo_s):
            axes[1].plot(r.odo_s, np.degrees(r.odo_h), color=c)
        if has_mur and len(r.mur_s):
            axes[2].plot(r.mur_s, np.degrees(r.mur_h), color=c)
    axes[0].set(title="localisation (/robot/pos)", xlabel="distance parcourue (m)", ylabel="cap (°), > 0 = à gauche")
    axes[1].set(title="odométrie seule (encodeurs)", xlabel="distance parcourue (m)")
    if has_mur:
        axes[2].set(title="lidar/mur (référence)", xlabel="distance parcourue (m)")
    mode_legend(axes[0], runs)
    save(fig, folder, "comparaison_cap")
    plt.close(fig)

    # Correction apportée par l'ICP : si elle reste plate au-delà de ~6 m, l'ICP ne recale plus
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), constrained_layout=True)
    fig.suptitle("Correction ICP cumulée (localisation − odométrie seule)", x=0.01, ha="left", fontweight="bold")
    for r in runs:
        c = MODE_COLOR.get(r.mode, MODE_COLOR["inconnu"])
        axes[0].plot(r.pose_s, 100 * r.corr_d, color=c)
        axes[1].plot(r.pose_s, np.degrees(r.corr_h), color=c)
    axes[0].set(title="sur l'écart latéral", xlabel="distance parcourue (m)", ylabel="cm")
    axes[1].set(title="sur le cap", xlabel="distance parcourue (m)", ylabel="°")
    mode_legend(axes[0], runs)
    save(fig, folder, "comparaison_icp")
    plt.close(fig)


def plot_top_view(plt, runs: list[Run], folder: str, side: float | None):
    """Vue de dessus dans un carré side x side (m), à l'échelle : départ en (0, 0), cap initial selon +x."""
    if side is None:
        side = max(2.0, math.ceil(max(float(np.nanmax(r.pose_s)) for r in runs) + 0.5))
    panels = [("selon la localisation (/robot/pos)", "pose"), ("selon l'odométrie seule (encodeurs)", "odo")]
    if any(len(r.mur_s) for r in runs):
        panels.append(("selon le lidar/mur (référence)", "mur"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 5.6), constrained_layout=True)
    fig.suptitle(f"Vue de dessus des trajectoires (carré de {side:g} m × {side:g} m, à l'échelle)",
                 x=0.01, y=1.04, ha="left", fontweight="bold")
    for ax, (title, src) in zip(axes, panels):
        ax.axhline(0, color=INK_2, lw=0.8, ls=":")  # ligne idéale
        for r in runs:
            c = MODE_COLOR.get(r.mode, MODE_COLOR["inconnu"])
            s_, d_ = {"pose": (r.pose_s, r.pose_d), "odo": (r.odo_s, r.odo_d), "mur": (r.mur_s, r.mur_d)}[src]
            if len(s_):
                ax.plot(s_, d_, color=c)
                ax.plot(s_[-1], d_[-1], "o", color=c, ms=7, mec="white", mew=1.5)
            if r.meas is not None:
                ax.plot(r.meas[:, 0], r.meas[:, 1], "x", color=c, ms=7, mew=2)
        if src == "mur":
            for wy in sorted({round(r.mur_wall_y, 2) for r in runs if not math.isnan(r.mur_wall_y)}):
                ax.axhline(wy, color=INK_2, lw=3, alpha=0.5)
                ax.annotate("mur", (side - 0.6, wy), xytext=(0, 4 if wy > 0 else -12), textcoords="offset points",
                            ha="right", color=INK_2, fontsize=9)
        ax.plot(0, 0, "s", color=INK, ms=7)
        ax.set_xlim(-0.5, side - 0.5)
        ax.set_ylim(-side / 2, side / 2)
        ax.set_aspect("equal")
        ax.set(title=title, xlabel="x le long de la ligne (m)", ylabel="y (m), > 0 = à gauche")
    mode_legend(axes[0], runs)
    save(fig, folder, "vue_de_dessus")
    plt.close(fig)


def reference_source(runs: list[Run]) -> str:
    """Source de référence des écarts : lidar/mur, sinon mesures au mètre, sinon localisation."""
    if any(len(r.mur_s) for r in runs):
        return "mur"
    if any(r.meas is not None for r in runs):
        return "mesure"
    return "pose"


def plot_summary(plt, runs: list[Run], folder: str):
    """Écart latéral à 6 m et 8 m par mode : barre = moyenne, points = essais."""
    src = reference_source(runs)
    modes = [m for m in (*MODES_ORDER, "inconnu") if any(r.mode == m for r in runs)]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True, constrained_layout=True)
    src_txt = "selon " + SOURCE_LABEL[src]
    fig.suptitle(f"|Écart latéral| par mode ({src_txt}) — barre : moyenne, points : essais",
                 x=0.01, ha="left", fontweight="bold")
    rng = np.random.default_rng(0)
    for ax, dist in zip(axes, (6.0, 8.0)):
        key = f"ecart_{src}_{dist:g}m_cm"
        for i, m in enumerate(modes):
            vals = np.array([abs(r.metrics[key]) for r in runs if r.mode == m])
            vals = vals[~np.isnan(vals)]
            if len(vals):
                ax.bar(i, vals.mean(), width=0.6, color=MODE_COLOR[m], alpha=0.85, edgecolor="white", linewidth=2)
                ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=36, color=INK, zorder=3,
                           edgecolors="white", linewidths=1)
                ax.annotate(f"{vals.mean():.1f}", (i, vals.mean()), xytext=(0, 4), textcoords="offset points",
                            ha="center", va="bottom", color=INK, fontsize=9)
            else:
                ax.annotate("non atteint", (i, 0), xytext=(0, 4), textcoords="offset points",
                            ha="center", color=INK_2, fontsize=8)
        ax.set_xticks(range(len(modes)), [MODE_LABEL[m] for m in modes])
        ax.set_title(f"à {dist:g} m")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("|écart latéral| (cm)")
    save(fig, folder, "synthese_barres")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# Tableaux
# ----------------------------------------------------------------------------------------------------------------------

def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})


def per_mode(runs: list[Run]) -> list[dict]:
    out = []
    numeric = [k for k, v in runs[0].metrics.items() if isinstance(v, (int, float))]
    for m in (*MODES_ORDER, "inconnu"):
        group = [r.metrics for r in runs if r.mode == m]
        if not group:
            continue
        row = {"mode": m, "essais": len(group)}
        for k in numeric:
            vals = np.array([g.get(k, np.nan) for g in group], dtype=float)
            vals = vals[~np.isnan(vals)]
            row[f"{k}_moy"] = float(vals.mean()) if len(vals) else float("nan")
            row[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        out.append(row)
    return out


def fmt(v, nd=1):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}".replace(".", "{,}")


def write_latex(path, summary: list[dict], src: str):
    def cell(row, key, nd=1):
        mean, std = row.get(f"{key}_moy"), row.get(f"{key}_std")
        if mean is None or math.isnan(mean):
            return "--"
        return fmt(mean, nd) + ("" if std is None or math.isnan(std) else rf"\,$\pm$\,{fmt(std, nd)}")

    lines = [
        r"% Généré par analyse_essais.py -- moyenne $\pm$ écart-type sur les essais de chaque mode",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Mode & Essais & Écart à 6\,m & Écart à 8\,m & Cap final & Décrochage & Dépassement & Saturation BL\\",
        r" & & (cm) & (cm) & (°) & (m) & (\%) & (\%)\\",
        r"\midrule",
    ]
    for row in summary:
        lines.append(" & ".join([
            MODE_LABEL.get(row["mode"], row["mode"]), str(row["essais"]),
            cell(row, f"ecart_{src}_6m_cm"), cell(row, f"ecart_{src}_8m_cm"),
            cell(row, "cap_mur_fin_deg" if src == "mur" else "cap_pose_fin_deg"), cell(row, f"decrochage_{src}_m"),
            cell(row, "depassement_pct", 0), cell(row, "saturation_BL_pct", 0),
        ]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", f"% Écarts, cap et décrochage : {SOURCE_LABEL[src]}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def print_report(runs: list[Run], threshold: float):
    def f(v, unit, nd=1, width=7):
        txt = "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}{unit}"
        return f"{txt:>{width}}"

    print()
    head = (f"{'essai':<22}{'mode':<7}{'dist':>7}{'mur@6m':>8}{'mur@8m':>8}{'loc@8m':>8}{'cap mur':>8}"
            f"{'décroch.':>9}{'mur vu':>7}{'ICP der.':>9}{'dépas.':>7}{'satBL':>7}")
    print(head)
    print("-" * len(head))
    for r in runs:
        m = r.metrics
        print(f"{r.name:<22}{r.mode:<7}{f(m['distance_m'], 'm')}{f(m['ecart_mur_6m_cm'], 'cm', width=8)}"
              f"{f(m['ecart_mur_8m_cm'], 'cm', width=8)}{f(m['ecart_pose_8m_cm'], 'cm', width=8)}"
              f"{f(m['cap_mur_fin_deg'], '°', width=8)}{f(m['decrochage_mur_m'], 'm', width=9)}"
              f"{f(m['mur_vu_pct'], '%', 0)}{f(m['icp_derniere_m'], 'm', width=9)}"
              f"{f(m.get('depassement_pct', float('nan')), '%', 0)}{f(m.get('saturation_BL_pct', float('nan')), '%', 0)}")
    print(f"mur@ : écart latéral mesuré par le lidar sur le mur (référence) ; loc@ : selon la localisation ; "
          f"décroch. : |écart au mur| > {100 * threshold:g} cm ; mur vu : % des scans où le mur est suivi ; "
          "ICP der. : distance de la dernière correction ICP ; – : non atteint ou non mesuré")


# ----------------------------------------------------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description="Analyse des essais en ligne droite (bags ROS 2).")
    p.add_argument("bags", nargs="+", help="dossiers des bags (le nom doit contenir pid, state, lq ou lqi)")
    p.add_argument("--mesures", help="CSV des mesures au mètre : essai,distance_m,ecart_m")
    p.add_argument("--sortie", default=f"resultats_essais_{datetime.now():%Y%m%d_%H%M}", help="dossier de sortie")
    p.add_argument("--seuil", type=float, default=0.05, help="seuil de décrochage sur l'écart latéral (m)")
    p.add_argument("--carre", type=float, default=None,
                   help="côté (m) du carré de la vue de dessus (par défaut : distance parcourue arrondie)")
    p.add_argument("--mur", choices=("auto", "gauche", "droite"), default="auto",
                   help="mur de référence (auto : le plus proche parallèle au robot)")
    args = p.parse_args(argv)

    measurements = read_measurements(args.mesures)
    runs: list[Run] = []
    for path in args.bags:
        if not os.path.isdir(path):
            print(f"{path} : pas un dossier de bag, ignoré")
            continue
        print(f"Lecture de {path}")
        b = read_bag(path)
        segments = find_runs(b)
        if not segments:
            print(f"  [{b.name}] aucun déplacement détecté (consigne non nulle pendant > {MIN_RUN_DURATION:g} s)")
            continue
        if len(segments) > 1:
            print(f"  [{b.name}] {len(segments)} essais dans ce bag : ils sont numérotés {b.name}#1, #2...")
        for k, (t0, t1, cmd) in enumerate(segments):
            label = b.name if len(segments) == 1 else f"{b.name}#{k + 1}"
            run = analyse_run(b, t0, t1, cmd, measurements.get(label, measurements.get(b.name)), label, args.seuil,
                              args.mur)
            if run:
                runs.append(run)
    if not runs:
        sys.exit("Aucun essai exploitable.")
    unknown = [r.name for r in runs if r.mode == "inconnu"]
    if unknown:
        print(f"Mode non reconnu dans le nom de : {', '.join(unknown)} (attendu : pid, state, lq ou lqi)")

    os.makedirs(args.sortie, exist_ok=True)
    plt = setup_matplotlib()
    for r in runs:
        plot_run(plt, r, args.sortie, args.seuil)
    plot_comparison(plt, runs, args.sortie, args.seuil)
    plot_summary(plt, runs, args.sortie)
    plot_top_view(plt, runs, args.sortie, args.carre)

    summary = per_mode(runs)
    write_csv(os.path.join(args.sortie, "synthese.csv"), [r.metrics for r in runs])
    write_csv(os.path.join(args.sortie, "synthese_par_mode.csv"), summary)
    write_latex(os.path.join(args.sortie, "tableau.tex"), summary, reference_source(runs))
    print_report(runs, args.seuil)
    print(f"\nFigures (PNG et PDF), synthese.csv, synthese_par_mode.csv et tableau.tex dans {os.path.abspath(args.sortie)}")


if __name__ == "__main__":
    main()
