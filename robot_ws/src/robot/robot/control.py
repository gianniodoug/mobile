import rclpy
import numpy as np
from math import copysign
from robot.steady_node import SteadyNode
from msgs.msg import WheelSpeeds, RPMs, AsservParamChange
from std_msgs.msg import Empty, String
from geometry_msgs.msg import Pose2D
from time import time
from typing import Callable
from robot.robot_config import FL_KP, FL_KI, FL_KD, FR_KP, FR_KI, FR_KD, BR_KP, BR_KI, BR_KD, BL_KP, BL_KI, BL_KD, MAX_ACCUMULATED_ERROR, WHEEL_UPDATING_PERIOD
from robot.robot_config import WHEEL_PWM_TO_RPM
from robot.robot_config import (CONTROL_MODE, WHEEL_TAU, SF_XI, SF_OMEGA0, SF_USE_POSE, SF_POSE_TIMEOUT,
                                SF_MAX_INTEGRAL_CORRECTION, SF_RPM_DEADBAND, WHEEL_RADIUS, LX, LY,
                                LQ_R, LQ_Q1, LQI_Q1, LQI_Q2)
from robot.state_feedback import (StateFeedbackController, MODES, MODE_INDEX, gains_from_poles, gains_from_lq,
                                  gains_from_lqi, poles_of)

# Codage du mode dans AsservParamChange.new_value (commande console « asserv ... »)
CONTROL_MODES = ("pid", "state", "lq", "lqi")
from textwrap import dedent

class Control(SteadyNode):

    class WheelControl:
        # PID pour une roue
        # Ce PID n'est là que pour compenser des petites erreurs, la formule finale pour calc la PMW est
        # PWM = int(basePWM + WheelControl.calcPWM())
        def __init__(self, basePWMFunction: Callable[[float], float], kp: float, ki: float, kd: float, logger) -> None:
            self.kp = kp
            self.ki = ki
            self.kd = kd
            self.accumulated_error = 0.0
            self.last_error = 0.0
            self.max_accumulated_error = MAX_ACCUMULATED_ERROR
            self.min_accumulated_error = -MAX_ACCUMULATED_ERROR
            self.last_time = time()
            self.basePWMFunction = basePWMFunction
            self.target_rpm = 0.
            self.current_rpm = 0.
            self.logger = logger
            self.overriden_pwm: None | int = None  # Bypass asserv and just send a pwm


        def calcPWM(self) -> int:
            t = time()
            deltaTime = t - self.last_time
            self.last_time = t

            if self.overriden_pwm != None:
                return self.overriden_pwm


            error = self.target_rpm - self.current_rpm

            self.accumulated_error += error * deltaTime
            if self.accumulated_error > self.max_accumulated_error:
                self.accumulated_error = self.max_accumulated_error
            elif self.accumulated_error < self.min_accumulated_error:
                self.accumulated_error = self.min_accumulated_error

            derivative = 0
            if deltaTime != 0:
                derivative = (error - self.last_error) / deltaTime

            #pwm = int(self.basePWMFunction(self.target_rpm) + self.kp * error + self.ki * self.accumulated_error + self.kd * derivative)
            pwm = int(self.kp * error + self.ki * self.accumulated_error + self.kd * derivative)

            if pwm > 255:
                pwm = 255
            elif pwm < -255:
                pwm = -255

            return pwm


    def __init__(self):
        super().__init__("control")

        self.pub_wheels = self.create_publisher(WheelSpeeds, "/robot/wheels", 10)
        self.sub_encoders = self.create_subscription(RPMs, "/robot/encoders", self.encoders_callback, 10)
        self.sub_asserv_params_change = self.create_subscription(AsservParamChange, "robot/asserv_params", self.asserv_param_change_callback, 10)

        self.create_subscription(RPMs, "/robot/command", self.cmd_callback, 10)
        self.create_subscription(Pose2D, "/robot/pos", self.pos_callback, 10)
        self.create_subscription(WheelSpeeds, "/robot/raw_command", self.raw_cmd_callback, 10)

        self.pub_pid_print = self.create_publisher(String, "/robot/pid_print_values", 10)
        self.create_subscription(Empty, "/robot/pid_print_request", self.pid_print_request, 10)

        self.t = self.create_timer(WHEEL_UPDATING_PERIOD, self.update_wheels)

        # init asservissement
        def base_pwm(rpmfunc):
            def calculate_base_pwm(rpm):
                if rpm == 0.0:
                    return 0
                return int(copysign(self.binary_search(rpmfunc, abs(rpm)), rpm))
            return calculate_base_pwm

        self.wheel_map = {
            "frontleft": 0,
            "frontright": 1,
            "backright": 2,
            "backleft": 3,
        }

        self.wheelControls = [
            self.WheelControl(base_pwm(self.front_left_RPM), FL_KP, FL_KI, FL_KD, self.get_logger()),
            self.WheelControl(base_pwm(self.front_right_RPM), FR_KP, FR_KI, FR_KD, self.get_logger()),
            self.WheelControl(base_pwm(self.back_right_RPM), BR_KP, BR_KI, BR_KD, self.get_logger()),
            self.WheelControl(base_pwm(self.back_left_RPM), BL_KP, BL_KI, BL_KD, self.get_logger()),
        ]

        # init retours d'état modaux (voir robot/state_feedback.py et Documentation/asservissement_retour_etat.pdf)
        #   state : placement de pôles + intégrale, lq : LQ sans intégrale, lqi : LQ + intégrale
        self.control_mode = CONTROL_MODE
        self.lq_q1 = dict(LQ_Q1)
        self.lqi_q1 = dict(LQI_Q1)
        self.lqi_q2 = dict(LQI_Q2)
        self.lq_r = {mode: LQ_R for mode in MODES}
        self.lqi_r = {mode: LQ_R for mode in MODES}
        gains = {
            "state": [gains_from_poles(SF_OMEGA0[mode], SF_XI, WHEEL_TAU) for mode in MODES],
            "lq": [gains_from_lq(self.lq_q1[mode], self.lq_r[mode], WHEEL_TAU) for mode in MODES],
            "lqi": [gains_from_lqi(self.lqi_q1[mode], self.lqi_q2[mode], self.lqi_r[mode], WHEEL_TAU) for mode in MODES],
        }
        for mode, (k1, k2) in zip(MODES, gains["state"]):
            if k1 <= -1:
                self.get_logger().warn(f"k1 <= -1 for mode {mode} : unstable, increase omega0 (tau={WHEEL_TAU})")

        def rpm_to_pwm(rpmfunc):
            # Inverse du polynôme P_i, cherché dans la plage réelle de PWM [0, 255]
            return lambda rpm: self.binary_search(rpmfunc, rpm, high=255.0)

        rpm_to_pwm_list = [rpm_to_pwm(self.front_left_RPM), rpm_to_pwm(self.front_right_RPM),
                           rpm_to_pwm(self.back_right_RPM), rpm_to_pwm(self.back_left_RPM)]
        self.state_controllers = {
            name: StateFeedbackController(
                k1=[k1 for k1, _ in gains[name]],
                k2=[k2 for _, k2 in gains[name]],
                rpm_to_pwm=rpm_to_pwm_list,
                wheel_radius=WHEEL_RADIUS,
                half_track=LX + LY,
                use_pose=SF_USE_POSE,
                max_integral_correction=SF_MAX_INTEGRAL_CORRECTION,
                rpm_deadband=SF_RPM_DEADBAND,
                integral=(name != "lq"),
            )
            for name in ("state", "lq", "lqi")
        }
        self.pose: tuple[float, float, float] | None = None
        self.pose_time = 0.0
        self.last_update_time = time()

        self.get_logger().info("Control Node launched")

    def cmd_callback(self, cmd_msg: RPMs):
        self.get_logger().info(
            f"Set target RPMs {cmd_msg.front_left_rpm}, {cmd_msg.front_right_rpm}, {cmd_msg.back_right_rpm}, {cmd_msg.back_left_rpm}"
        )

        for i in range(4):
            self.wheelControls[i].overriden_pwm = None

        self.wheelControls[0].target_rpm = cmd_msg.front_left_rpm
        self.wheelControls[1].target_rpm = cmd_msg.front_right_rpm
        self.wheelControls[2].target_rpm = cmd_msg.back_right_rpm
        self.wheelControls[3].target_rpm = cmd_msg.back_left_rpm

    def pos_callback(self, msg: Pose2D):
        self.pose = (msg.x, msg.y, msg.theta)
        self.pose_time = time()

    def raw_cmd_callback(self, cmd_msg: WheelSpeeds):
        self.get_logger().info(
            f"Set target WheelSpeeds {cmd_msg.front_left_wheel_speed}, {cmd_msg.front_right_wheel_speed}, {cmd_msg.back_right_wheel_speed}, {cmd_msg.back_left_wheel_speed}"
        )

        self.wheelControls[0].overriden_pwm = cmd_msg.front_left_wheel_speed
        self.wheelControls[1].overriden_pwm = cmd_msg.front_right_wheel_speed
        self.wheelControls[2].overriden_pwm = cmd_msg.back_right_wheel_speed
        self.wheelControls[3].overriden_pwm = cmd_msg.back_left_wheel_speed
        for ctrl in self.state_controllers.values():
            ctrl.reset()


    def encoders_callback(self, msg: RPMs):
        self.wheelControls[0].current_rpm = msg.front_left_rpm
        self.wheelControls[1].current_rpm = msg.front_right_rpm
        self.wheelControls[2].current_rpm = msg.back_right_rpm
        self.wheelControls[3].current_rpm = msg.back_left_rpm

    def update_wheels(self):
        t = time()
        dt = min(t - self.last_update_time, 0.1)
        self.last_update_time = t

        overriden = any(wc.overriden_pwm is not None for wc in self.wheelControls)
        if self.control_mode in self.state_controllers and not overriden:
            sf = self.state_controllers[self.control_mode]
            pose = self.pose if t - self.pose_time < SF_POSE_TIMEOUT else None
            pwms = sf.compute(
                n_c=[wc.target_rpm for wc in self.wheelControls],
                n=[wc.current_rpm for wc in self.wheelControls],
                dt=dt,
                pose=pose,
            )
            self.get_logger().debug(
                f"[{self.control_mode}] z={sf.z.round(1)} z_c={sf.z_c.round(1)} q={sf.q.round(2)} rho={sf.rho.round(1)} "
                f"r={sf.r.round(1)} pwm={pwms} pose={sf.using_pose} sat={sf.saturated}"
            )
        else:
            pwms = [wc.calcPWM() for wc in self.wheelControls]

        msg = WheelSpeeds()
        msg.front_left_wheel_speed = pwms[0]
        msg.front_right_wheel_speed = pwms[1]
        msg.back_right_wheel_speed = pwms[2]
        msg.back_left_wheel_speed = pwms[3]

        self.pub_wheels.publish(msg)

    def active_state_controller(self) -> StateFeedbackController:
        """Retour d'état réglé par setk1/setk2 : celui qui est actif, « state » si on est en pid."""
        return self.state_controllers.get(self.control_mode, self.state_controllers["state"])

    def asserv_param_change_callback(self, msg: AsservParamChange):
        # Changement de correcteur : asserv pid | state | lq | lqi (new_value = indice dans CONTROL_MODES)
        if msg.param_id == "mode":
            index = int(round(msg.new_value))
            if not 0 <= index < len(CONTROL_MODES):
                self.get_logger().error(f"Unknown control mode {msg.new_value}")
                return
            self.control_mode = CONTROL_MODES[index]
            for ctrl in self.state_controllers.values():
                ctrl.reset()
            for wc in self.wheelControls:
                wc.accumulated_error = 0.0
                wc.last_error = 0.0
                wc.last_time = time()
            self.get_logger().info(f"Control mode set to {self.control_mode}")
            return

        # Gains et poids des retours d'état : wheel_id contient le mode (x, y, theta, t)
        if msg.param_id in ("k1", "k2", "omega0", "q1", "q2", "r"):
            mode = msg.wheel_id
            if mode not in MODES:
                self.get_logger().error(f"Unknown mode {mode}, use one of {MODES}")
                return
            if msg.param_id == "k1":
                ctrl = self.active_state_controller()
                ctrl.set_gain(mode, k1=msg.new_value)
            elif msg.param_id == "k2":
                ctrl = self.active_state_controller()
                if not ctrl.integral:
                    self.get_logger().error("k2 has no effect in lq mode (no integral), use asserv lqi")
                    return
                ctrl.set_gain(mode, k2=msg.new_value)
            elif msg.param_id == "omega0":
                ctrl = self.state_controllers["state"]
                k1, k2 = gains_from_poles(msg.new_value, SF_XI, WHEEL_TAU)
                ctrl.set_gain(mode, k1=k1, k2=k2)
            else:
                if self.control_mode not in ("lq", "lqi"):
                    self.get_logger().error("setq1/setq2/setr act on the lq or lqi controller : use asserv lq or asserv lqi first")
                    return
                if msg.new_value < 0 or (msg.param_id == "r" and msg.new_value == 0):
                    self.get_logger().error("LQ weights must be q1, q2 >= 0 and r > 0")
                    return
                if self.control_mode == "lq":
                    if msg.param_id == "q2":
                        self.get_logger().error("q2 has no effect in lq mode (no integral), use asserv lqi")
                        return
                    {"q1": self.lq_q1, "r": self.lq_r}[msg.param_id][mode] = msg.new_value
                    k1, k2 = gains_from_lq(self.lq_q1[mode], self.lq_r[mode], WHEEL_TAU)
                else:
                    {"q1": self.lqi_q1, "q2": self.lqi_q2, "r": self.lqi_r}[msg.param_id][mode] = msg.new_value
                    k1, k2 = gains_from_lqi(self.lqi_q1[mode], self.lqi_q2[mode], self.lqi_r[mode], WHEEL_TAU)
                ctrl = self.state_controllers[self.control_mode]
                ctrl.set_gain(mode, k1=k1, k2=k2)
            i = MODE_INDEX[mode]
            poles = poles_of(ctrl.k1[i], ctrl.k2[i], WHEEL_TAU)
            self.get_logger().info(
                f"Set {msg.param_id} of mode {mode} to {msg.new_value} : k1={ctrl.k1.round(3)}, k2={ctrl.k2.round(3)}, "
                f"poles of {mode} = {np.round(poles, 2)}"
            )
            return

        wheel_control = self.wheelControls[self.wheel_map[msg.wheel_id]]
        if msg.param_id == "kp":
            wheel_control.kp = msg.new_value
        elif msg.param_id == "kd":
            wheel_control.kd = msg.new_value
        elif msg.param_id == "ki":
            wheel_control.ki = msg.new_value

        self.get_logger().info(f"Set {msg.param_id} of wheel {msg.wheel_id} to {msg.new_value}")

    def pid_print_request(self, request: Empty):
        sc = self.state_controllers
        msg = String()
        msg.data = dedent(f"""
            pid values :
            Front Left : kp={self.wheelControls[0].kp}, ki={self.wheelControls[0].ki}, kd={self.wheelControls[0].kd},
            Front Right : kp={self.wheelControls[1].kp}, ki={self.wheelControls[1].ki}, kd={self.wheelControls[1].kd}
            Back Right : kp={self.wheelControls[2].kp}, ki={self.wheelControls[2].ki}, kd={self.wheelControls[2].kd}
            Back Left : kp={self.wheelControls[3].kp}, ki={self.wheelControls[3].ki}, kd={self.wheelControls[3].kd}
            Control mode : {self.control_mode}
            State feedback gains (modes {", ".join(MODES)}) :
            state : k1={sc["state"].k1.round(3)}, k2={sc["state"].k2.round(3)}
            lq    : k1={sc["lq"].k1.round(3)}  (q1={[self.lq_q1[m] for m in MODES]}, r={[self.lq_r[m] for m in MODES]})
            lqi   : k1={sc["lqi"].k1.round(3)}, k2={sc["lqi"].k2.round(3)}  (q1={[self.lqi_q1[m] for m in MODES]}, q2={[self.lqi_q2[m] for m in MODES]}, r={[self.lqi_r[m] for m in MODES]})
        """)
        self.get_logger().info(msg.data)
        self.pub_pid_print.publish(msg)

    # Polynômes P_i : PWM -> RPM mesurés avec wheelBenchmark.cpp. Leur inverse (binary_search) sert à la
    # linéarisation du retour d'état : u_i = P_i^-1(r_i). Le reste (match_front_right...) n'est plus utilisé
    # Coefficients dans robot_config.WHEEL_PWM_TO_RPM (mesurés avec : ros2 run robot wheel_benchmark)
    def pwm_to_rpm(self, wheel: str, speed: float) -> float:
        if speed == 0:
            return 0.0
        return float(np.polyval(WHEEL_PWM_TO_RPM[wheel], speed))

    def front_left_RPM(self, speed: int):
        return self.pwm_to_rpm("frontleft", speed)

    def front_right_RPM(self, speed: int):
        return self.pwm_to_rpm("frontright", speed)

    def back_left_RPM(self, speed: int):
        return self.pwm_to_rpm("backleft", speed)

    def back_right_RPM(self, speed: int):
        return self.pwm_to_rpm("backright", speed)

    def match_front_right(self, rpm_function, speed: int):
        if (speed == 0):
            return 0
        return copysign(self.find_matching_wheel_speed(rpm_function, self.front_right_RPM(abs(speed))), speed)

    # https://github.com/Fypur/Navigation/wiki/Encoders#software-based-drive-correction-via-polynomial-regression
    def find_matching_wheel_speed(self, rpm_function, target_RPM: float):
        """
        Finds the required speed for a specific wheel (given its rpm_function) 
        to match a target_RPM.
        """
        if (target_RPM == 0):
            return 0.

        return self.binary_search(rpm_function, target_RPM)

    def binary_search(self, func, target, high=500.0):
        # Binary Search to find the required speed
        low = 0.0
        tolerance = 1e-2

        while (high - low) > tolerance:
            mid = (low + high) / 2.0
            mid_rpm = func(mid)

            if mid_rpm < target:
                low = mid
            else:
                high = mid

        return (low + high) / 2.0

def main():
    rclpy.init()
    node = Control()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
