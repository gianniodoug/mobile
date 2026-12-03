"""
Essai en ligne droite le long d'un mur, enregistré automatiquement.

    ros2 run robot essai_ligne lqi                    # essai complet en mode lqi, 45 RPM, 8 m
    ros2 run robot essai_ligne state --rpm 45 --distance 8
    ros2 run robot essai_ligne --verifier             # ne bouge pas : vérifie le lidar et le mur

Déroulement :
    1. attend les nœuds (control, encodeurs, lidar, localisation) ;
    2. cherche un mur droit parallèle au robot (à moins de 3 m) et affiche de quel côté il est ;
    3. lance `ros2 bag record` dans ~/essais/essai_<mode>_<n> (numéro automatique) ;
    4. choisit le correcteur (asserv <mode>) puis envoie la consigne (setrpm <rpm>) ;
    5. affiche à chaque mètre l'écart au mur mesuré par le lidar ;
    6. s'arrête seul : distance atteinte (odométrie des encodeurs), obstacle devant, durée max ou Ctrl+C ;
    7. arrête l'enregistrement et affiche la commande d'analyse.

Le robot roule tout droit : place-le parallèle à un mur, avec au moins distance + 1 m de libre devant.
Les nœuds du robot doivent tourner (ros2 launch robot robot_launch.py) dans un autre terminal.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose2D
from msgs.msg import AsservParamChange, Lidar, RPMs

from robot.lidar_mur import (WallTracker, choose_wall, direction_name, find_walls, front_clearance, scan_to_xy,
                             side_clearance)
from robot.robot_config import LIDAR_ANGLE_OFFSET, LIDAR_ANGLE_SENS, WHEEL_RADIUS

CONTROL_MODES = ("pid", "state", "lq", "lqi")  # même ordre que dans control.py
TOPICS = ["/robot/encoders", "/robot/wheels", "/robot/command", "/robot/pos", "/robot/lidar"]
WAIT_TIMEOUT = 15.0
BAG_STARTUP = 2.5   # s laissées à ros2 bag pour s'abonner avant de démarrer
STOP_TAIL = 1.5     # s enregistrées après l'arrêt


class EssaiLigne(Node):

    def __init__(self, args):
        super().__init__("essai_ligne")
        self.args = args
        self.pub_cmd = self.create_publisher(RPMs, "/robot/command", 10)
        self.pub_param = self.create_publisher(AsservParamChange, "robot/asserv_params", 10)
        self.create_subscription(RPMs, "/robot/encoders", self.encoders_cb, 10)
        self.create_subscription(Lidar, "/robot/lidar", self.lidar_cb, 10)
        self.create_subscription(Pose2D, "/robot/pos", self.pos_cb, 10)

        self.enc_time: float | None = None
        self.enc_count = 0
        self.pts: np.ndarray | None = None
        self.raw_scan: tuple[np.ndarray, np.ndarray] | None = None
        self.scan_count = 0
        self.pose: tuple[float, float, float] | None = None

        self.phase = "wait"
        self.phase_start = time.time()
        self.done = False
        self.bag: subprocess.Popen | None = None
        self.bag_path = ""
        self.tracker: WallTracker | None = None
        self.distance = 0.0           # m parcourus selon les encodeurs (indépendant de l'ICP)
        self.next_report = 1.0
        self.last_wall = (float("nan"), float("nan"))
        self.stop_reason = ""
        self.pose0: tuple[float, float, float] | None = None
        self.create_timer(0.05, self.loop)

    # ------------------------------------------------------------------ capteurs
    def encoders_cb(self, msg: RPMs):
        now = time.time()
        if self.phase == "run" and self.enc_time is not None:
            rpm = (msg.front_left_rpm + msg.front_right_rpm + msg.back_right_rpm + msg.back_left_rpm) / 4.0
            self.distance += rpm * 2 * math.pi / 60 * WHEEL_RADIUS * min(now - self.enc_time, 0.2)
        self.enc_time = now
        self.enc_count += 1

    def lidar_cb(self, msg: Lidar):
        self.raw_scan = (np.asarray(msg.angles), np.asarray(msg.distances))
        self.pts = scan_to_xy(msg.angles, msg.distances, LIDAR_ANGLE_SENS, LIDAR_ANGLE_OFFSET)
        self.scan_count += 1
        if self.tracker is not None:
            res = self.tracker.update(self.pts)
            if res is not None:
                self.last_wall = res

    def pos_cb(self, msg: Pose2D):
        self.pose = (msg.x, msg.y, msg.theta)

    # ------------------------------------------------------------------ commandes
    def send_rpm(self, rpm: float):
        m = RPMs()
        m.front_left_rpm = m.front_right_rpm = m.back_right_rpm = m.back_left_rpm = float(rpm)
        self.pub_cmd.publish(m)

    def send_mode(self, mode: str):
        m = AsservParamChange()
        m.wheel_id = "all"
        m.param_id = "mode"
        m.new_value = float(CONTROL_MODES.index(mode))
        self.pub_param.publish(m)

    def set_phase(self, phase: str):
        self.phase = phase
        self.phase_start = time.time()

    def log(self, text: str):
        self.get_logger().info(text)

    # ------------------------------------------------------------------ déroulement
    def loop(self):
        if self.done:
            return
        elapsed = time.time() - self.phase_start

        if self.phase == "wait":
            ok_control = self.pub_cmd.get_subscription_count() > 0
            ok = ok_control and self.enc_count > 0 and self.scan_count > 0 and (self.pose is not None or self.args.verifier)
            if ok:
                self.set_phase("verify" if self.args.verifier else "detect")
            elif elapsed > WAIT_TIMEOUT:
                missing = [name for name, good in (("noeud control", ok_control), ("/robot/encoders", self.enc_count),
                                                   ("/robot/lidar", self.scan_count), ("/robot/pos", self.pose))
                           if not good]
                self.get_logger().error(f"Rien reçu de : {', '.join(missing)}. Le robot est-il lancé "
                                        "(ros2 launch robot robot_launch.py) et le terminal sourcé ?")
                self.finish()
            return

        if self.phase == "verify":
            if elapsed >= 1.0:
                self.print_check()
                self.phase_start = time.time()
            return

        if self.phase == "detect":
            walls = find_walls(self.pts) if self.pts is not None else []
            wall = choose_wall(walls, self.args.mur)
            front = front_clearance(self.pts)
            if wall is None:
                self.get_logger().error(
                    "Aucun mur droit parallèle au robot à moins de 3 m"
                    + (f" du côté {self.args.mur}" if self.args.mur != "auto" else "")
                    + ". Place le robot parallèle à un mur (couloir) ou lance avec --sans-mur.")
                if not self.args.sans_mur:
                    self.finish()
                    return
            else:
                self.tracker = WallTracker(wall)
                self.log(f"Mur de référence : à {wall.side_name.upper()} du robot, à {wall.rho:.2f} m, "
                         f"angle {math.degrees(math.remainder(wall.phi - wall.side * math.pi / 2, 2 * math.pi)):+.1f}° "
                         f"par rapport à l'axe du robot ({wall.length:.1f} m visibles).")
                self.log("  -> Vérifie que le mur est bien de ce côté ; sinon LIDAR_ANGLE_SENS est faux (voir --verifier).")
            self.log("Espace libre devant : " + (f"{front:.2f} m" if math.isfinite(front) else "rien détecté à moins de 6 m"))
            side0 = side_clearance(self.pts) if self.pts is not None else float("inf")
            if side0 < self.args.marge_cote + 0.05:
                self.get_logger().warn(f"Un point est déjà à {side0:.2f} m sur le côté au départ (partie du robot ?) : "
                                       "l'arrêt sur obstacle latéral est désactivé.")
                self.args.marge_cote = 0.0
            if front < self.args.distance + self.args.marge:
                self.get_logger().warn(f"Moins de {self.args.distance + self.args.marge:.1f} m libres devant : "
                                       f"l'essai s'arrêtera avant {self.args.distance:g} m (obstacle).")
            self.start_bag()
            self.set_phase("bag")
            return

        if self.phase == "bag":
            if self.bag is not None and self.bag.poll() is not None:
                self.get_logger().error("ros2 bag record s'est arrêté tout seul : essai annulé.")
                self.finish()
            elif elapsed >= BAG_STARTUP:
                self.send_mode(self.args.mode)
                self.log(f"asserv {self.args.mode}")
                self.set_phase("mode")
            return

        if self.phase == "mode":
            if elapsed >= 0.5:
                self.pose0 = self.pose
                self.send_rpm(self.args.rpm)
                self.log(f"setrpm {self.args.rpm:g} : départ (Ctrl+C pour arrêter)")
                self.set_phase("run")
            return

        if self.phase == "run":
            front = front_clearance(self.pts) if self.pts is not None else float("inf")
            side = side_clearance(self.pts) if self.pts is not None else float("inf")
            if self.distance >= self.next_report:
                self.report()
                self.next_report += 1.0
            if self.distance >= self.args.distance:
                self.stop(f"distance de {self.args.distance:g} m atteinte")
            elif front < self.args.marge:
                self.stop(f"obstacle à {front:.2f} m devant")
            elif side < self.args.marge_cote:
                self.stop(f"obstacle à {side:.2f} m sur le côté (le robot se rapproche trop du mur)")
            elif elapsed > self.args.duree_max:
                self.stop(f"durée max de {self.args.duree_max:g} s atteinte")
            elif elapsed > 3.0 and self.distance < 0.05:
                self.stop("le robot n'avance pas (encodeurs à 0)")
            return

        if self.phase == "stopping":
            self.send_rpm(0.0)
            if elapsed >= STOP_TAIL:
                self.finish()

    def report(self):
        d, dth = self.last_wall
        txt = f"{self.distance:4.1f} m"
        if self.tracker is not None:
            lost = " (mur non vu)" if self.tracker.lost else ""
            txt += f" | lidar/mur : écart {100 * d:+6.1f} cm, cap {math.degrees(dth):+5.1f}°{lost}"
        if self.pose is not None and self.pose0 is not None:
            x0, y0, th0 = self.pose0
            x, y, th = self.pose
            dp = -math.sin(th0) * (x - x0) + math.cos(th0) * (y - y0)
            txt += f" | localisation : écart {100 * dp:+6.1f} cm, cap {math.degrees(math.remainder(th - th0, 2 * math.pi)):+5.1f}°"
        self.log(txt)

    def stop(self, reason: str):
        self.stop_reason = reason
        self.send_rpm(0.0)
        self.log(f"Arrêt : {reason}")
        self.report()
        self.set_phase("stopping")

    def print_check(self):
        pts = self.pts
        if pts is None or not len(pts):
            self.log("Aucun point lidar valide.")
            return
        angles, dists = self.raw_scan
        ok = np.isfinite(dists) & (dists > 0.15)
        k = int(np.argmin(np.where(ok, dists, np.inf)))
        a_robot = LIDAR_ANGLE_OFFSET + LIDAR_ANGLE_SENS * float(angles[k])
        walls = find_walls(pts)
        wall_txt = ", ".join(f"{w.side_name} à {w.rho:.2f} m" for w in walls) or "aucun"
        self.log(f"Point le plus proche : {dists[k]:.2f} m, angle publié {math.degrees(angles[k]):6.1f}° "
                 f"-> {direction_name(a_robot)} | libre devant : {front_clearance(pts):.2f} m | murs parallèles : {wall_txt}")

    # ------------------------------------------------------------------ enregistrement
    def start_bag(self):
        folder = os.path.expanduser(self.args.dossier)
        os.makedirs(folder, exist_ok=True)
        nums = [int(m.group(1)) for f in os.listdir(folder)
                if (m := re.fullmatch(rf"essai_{self.args.mode}_(\d+)", f))]
        self.bag_path = os.path.join(folder, f"essai_{self.args.mode}_{max(nums, default=0) + 1}")
        self.log(f"Enregistrement : {self.bag_path}")
        self.bag = subprocess.Popen(["ros2", "bag", "record", "-o", self.bag_path, *TOPICS],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, start_new_session=True)

    def stop_bag(self):
        if self.bag is None or self.bag.poll() is not None:
            return
        os.killpg(self.bag.pid, signal.SIGINT)
        try:
            self.bag.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(self.bag.pid, signal.SIGKILL)

    def finish(self):
        self.send_rpm(0.0)
        self.stop_bag()
        self.done = True
        if self.bag_path and os.path.isdir(self.bag_path):
            self.log(f"Essai enregistré dans {self.bag_path}" + (f" ({self.stop_reason})" if self.stop_reason else ""))
            self.log("Analyse (sur le Mac, après copie du dossier ~/essais) :\n"
                     "  python3 robot_ws/src/robot/robot/analyse_essais.py essais/essai_* --sortie resultats")


def parse_args(argv):
    p = argparse.ArgumentParser(prog="ros2 run robot essai_ligne", description="Essai en ligne droite enregistré.")
    p.add_argument("mode", nargs="?", choices=CONTROL_MODES, help="correcteur à essayer")
    p.add_argument("--verifier", action="store_true", help="ne bouge pas : affiche ce que voit le lidar chaque seconde")
    p.add_argument("--rpm", type=float, default=45.0, help="consigne des 4 roues (RPM), 45 par défaut")
    p.add_argument("--distance", type=float, default=8.0, help="distance à parcourir (m), 8 par défaut")
    p.add_argument("--marge", type=float, default=0.5, help="arrêt si un obstacle est à moins de MARGE m devant")
    p.add_argument("--marge-cote", type=float, default=0.2,
                   help="arrêt si un obstacle est à moins de MARGE_COTE m du centre du robot, sur le côté")
    p.add_argument("--duree-max", type=float, default=120.0, help="durée max de l'essai (s)")
    p.add_argument("--mur", choices=("auto", "gauche", "droite"), default="auto", help="mur de référence")
    p.add_argument("--sans-mur", action="store_true", help="faire l'essai même sans mur détecté")
    p.add_argument("--dossier", default="~/essais", help="dossier des enregistrements")
    args = p.parse_args(argv)
    if not args.verifier and args.mode is None:
        p.error("indiquer le mode (pid, state, lq ou lqi) ou --verifier")
    return args


def main():
    try:
        # Ctrl+C lève KeyboardInterrupt sans fermer ROS : on peut encore envoyer la consigne nulle
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init()
    args = parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    node = EssaiLigne(args)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        node.stop_reason = "interrompu (Ctrl+C)"
        node.get_logger().info("Interrompu : arrêt des roues")
    finally:
        for _ in range(3):
            node.send_rpm(0.0)
            time.sleep(0.05)
        if not node.done:
            node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
