"""
Position du robot par rapport à un mur droit, mesurée directement sur les scans du lidar.

Sert de référence indépendante pour les essais en ligne droite : on n'utilise ni les encodeurs ni l'ICP,
seulement la géométrie du scan courant. Le robot roule le long d'un mur (couloir) ; à chaque scan on
estime la droite du mur dans le repère du robot, sous forme normale :
    n . p = rho,  n = (cos phi, sin phi)  (n pointe du robot vers le mur, rho = distance au mur)
Alors, par rapport au premier scan (phi0, rho0) :
    écart latéral    d  = cote * (rho0 - rho)    (> 0 : le robot s'est déplacé vers sa gauche)
    variation de cap dth = -(phi - phi0)          (> 0 : le robot a tourné vers sa gauche)
avec cote = +1 si le mur est à gauche, -1 s'il est à droite.

Convention des angles de /robot/lidar (voir LIDAR_ANGLE_SENS dans robot_config.py) :
    angle dans le repère robot (x devant, y à gauche) = LIDAR_ANGLE_OFFSET + LIDAR_ANGLE_SENS * angle publié
Ce module ne dépend pas de ROS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RANGE_MIN = 0.15        # m : points plus proches ignorés (châssis, câbles)
RANGE_MAX = 6.0         # m
WALL_MAX_DIST = 3.0     # m : distance max du mur au départ
WALL_MAX_ANGLE = math.radians(25)  # écart max entre le mur et l'axe d'avance au départ
WALL_MIN_LENGTH = 1.0   # m : longueur visible minimale du mur
WALL_MIN_POINTS = 25
RANSAC_TOL = 0.025      # m : distance d'un point à la droite pour être compté
TRACK_BAND = 0.15       # m : bande autour du mur prédit dans laquelle on cherche ses points
TRACK_HALF_LENGTH = 2.5  # m : portion du mur utilisée, de part et d'autre du robot
TRACK_MAX_TURN = math.radians(15)  # saut de cap max entre deux scans


def scan_to_xy(angles, distances, sens: float = 1.0, offset: float = 0.0) -> np.ndarray:
    """Points (N, 2) dans le repère du robot (x devant, y à gauche)."""
    a = np.asarray(angles, dtype=float)
    r = np.asarray(distances, dtype=float)
    ok = np.isfinite(r) & (r > RANGE_MIN) & (r < RANGE_MAX)
    th = offset + sens * a[ok]
    return np.column_stack((r[ok] * np.cos(th), r[ok] * np.sin(th)))


def fit_line(pts: np.ndarray) -> tuple[float, float]:
    """Droite des moindres carrés orthogonaux : (phi, rho) avec rho >= 0."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[1]                     # normale = direction de plus faible dispersion
    rho = float(n @ c)
    if rho < 0:
        n, rho = -n, -rho
    return math.atan2(n[1], n[0]), rho


def line_dist(pts: np.ndarray, phi: float, rho: float) -> np.ndarray:
    return pts @ np.array([math.cos(phi), math.sin(phi)]) - rho


def ransac_line(pts: np.ndarray, rng: np.random.Generator, iters: int = 150, tol: float = RANSAC_TOL):
    """Meilleure droite (phi, rho, masque des inliers), ou None."""
    if len(pts) < WALL_MIN_POINTS:
        return None
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(pts), 2, replace=False)
        d = pts[j] - pts[i]
        norm = math.hypot(d[0], d[1])
        if norm < 0.2:
            continue
        n = np.array([-d[1], d[0]]) / norm
        inl = np.abs((pts - pts[i]) @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < WALL_MIN_POINTS:
        return None
    phi, rho = fit_line(pts[best])
    inl = np.abs(line_dist(pts, phi, rho)) < tol
    phi, rho = fit_line(pts[inl])
    return phi, rho, inl


def extent(pts: np.ndarray, phi: float) -> float:
    """Longueur couverte par les points le long de la droite."""
    t = pts @ np.array([-math.sin(phi), math.cos(phi)])
    return float(t.max() - t.min()) if len(t) else 0.0


@dataclass
class Wall:
    phi: float
    rho: float
    side: int          # +1 : mur à gauche, -1 : à droite
    n_points: int
    length: float

    @property
    def side_name(self) -> str:
        return "gauche" if self.side > 0 else "droite"


def find_walls(pts: np.ndarray, seed: int = 0, max_lines: int = 5) -> list[Wall]:
    """Murs parallèles à l'axe d'avance, triés du plus proche au plus lointain."""
    rng = np.random.default_rng(seed)
    rest = pts
    walls = []
    for _ in range(max_lines):
        res = ransac_line(rest, rng)
        if res is None:
            break
        phi, rho, inl = res
        seg = rest[inl]
        rest = rest[~inl]
        # parallèle à x  <=>  normale presque selon y
        if (abs(math.sin(phi)) >= math.cos(WALL_MAX_ANGLE) and rho <= WALL_MAX_DIST
                and extent(seg, phi) >= WALL_MIN_LENGTH):
            walls.append(Wall(phi, rho, 1 if math.sin(phi) > 0 else -1, int(inl.sum()), extent(seg, phi)))
    return sorted(walls, key=lambda w: w.rho)


def choose_wall(walls: list[Wall], side: str = "auto") -> Wall | None:
    if side in ("gauche", "droite"):
        walls = [w for w in walls if w.side_name == side]
    return walls[0] if walls else None


class WallTracker:
    """Suit le mur choisi au départ, scan après scan."""

    def __init__(self, wall: Wall, seed: int = 0):
        self.wall0 = wall
        self.phi, self.rho = wall.phi, wall.rho
        self.rng = np.random.default_rng(seed)
        self.lost = 0

    def update(self, pts: np.ndarray) -> tuple[float, float] | None:
        """Renvoie (écart latéral d en m, variation de cap en rad) depuis le départ, ou None si mur non vu."""
        if len(pts):
            u = np.array([-math.sin(self.phi), math.cos(self.phi)])
            near = (np.abs(line_dist(pts, self.phi, self.rho)) < TRACK_BAND) & (np.abs(pts @ u) < TRACK_HALF_LENGTH)
            res = ransac_line(pts[near], self.rng, iters=60, tol=RANSAC_TOL)
        else:
            res = None
        if res is not None:
            phi, rho, _ = res
            if abs(math.remainder(phi - self.phi, 2 * math.pi)) < TRACK_MAX_TURN and abs(rho - self.rho) < TRACK_BAND:
                self.phi, self.rho, self.lost = phi, rho, 0
                return self.offsets()
        self.lost += 1
        return None

    def offsets(self) -> tuple[float, float]:
        d = self.wall0.side * (self.wall0.rho - self.rho)
        dth = -math.remainder(self.phi - self.wall0.phi, 2 * math.pi)
        return d, dth


def front_clearance(pts: np.ndarray, half_width: float = 0.2) -> float:
    """Distance libre devant le robot dans un couloir de largeur 2*half_width (inf si rien)."""
    ahead = pts[(pts[:, 0] > 0) & (np.abs(pts[:, 1]) < half_width)]
    return float(ahead[:, 0].min()) if len(ahead) else float("inf")


def side_clearance(pts: np.ndarray, half_length: float = 0.3) -> float:
    """Distance latérale du point le plus proche à hauteur du robot (|x| < half_length), inf si rien."""
    beside = pts[np.abs(pts[:, 0]) < half_length]
    return float(np.abs(beside[:, 1]).min()) if len(beside) else float("inf")


def direction_name(angle_robot: float) -> str:
    a = math.degrees(math.remainder(angle_robot, 2 * math.pi))
    if -45 <= a <= 45:
        return "DEVANT"
    if 45 < a < 135:
        return "à GAUCHE"
    if -135 < a < -45:
        return "à DROITE"
    return "DERRIÈRE"
