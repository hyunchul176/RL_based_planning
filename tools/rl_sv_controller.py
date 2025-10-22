"""
RL-Controlled Surrounding Vehicle (SV) Controller
This module handles the RL-based control of a surrounding vehicle that switches from cruise control to RL control
"""

import os
import math
import time
import numpy as np
from collections import deque

from config import cfg
from agents.tools.misc import get_speed
from agents.local_planner.frenet_optimal_trajectory import FrenetPlanner as MotionPlanner
from agents.low_level_controller.controller import VehiclePIDController, IntelligentDriverModel


class RLSVController:
    """
    Controller for RL-controlled Surrounding Vehicle
    Manages the RL model, motion planning, and overtaking behavior
    """

    def __init__(self, sv_actor, sv_sensor, rl_model, global_route, module_manager):
        """
        Initialize the RL-SV controller

        Args:
            sv_actor: CARLA actor for the SV
            sv_sensor: LineOfSightSensor attached to the SV
            rl_model: Loaded DDPG model for RL control
            global_route: Global route numpy array for Frenet planning
            module_manager: ModuleManager instance for accessing other modules
        """
        self.sv_actor = sv_actor
        self.sv_sensor = sv_sensor
        self.rl_model = rl_model
        self.module_manager = module_manager
        self.global_route = global_route

        # Initialize motion planner for this SV
        self.motionPlanner = MotionPlanner()
        self.motionPlanner.start(global_route)

        # Initialize PID controller and IDM for this SV
        self.vehicleController = VehiclePIDController(
            self.sv_actor,
            args_lateral={'K_P': 1.5, 'K_D': 0.0, 'K_I': 0.0}
        )
        self.IDM = IntelligentDriverModel(self.sv_actor)

        # Configuration parameters
        self.targetSpeed = float(cfg.GYM_ENV.TARGET_SPEED)
        self.maxSpeed = float(cfg.GYM_ENV.MAX_SPEED)
        self.LANE_WIDTH = float(cfg.CARLA.LANE_WIDTH)
        self.max_s = int(cfg.CARLA.MAX_S)
        self.look_back = int(cfg.GYM_ENV.LOOK_BACK)
        self.loop_break = int(cfg.GYM_ENV.LOOP_BREAK)
        self.dt = float(cfg.CARLA.DT) if float(cfg.CARLA.DT) > 0 else 0.1

        # State tracking (will be initialized later)
        self.s_history = deque([0], maxlen=50)
        self.d_value = 0
        self.current_lane = 0
        self.overtake_initiated = False
        self.overtake_completed = False
        self.f_idx = 1  # Frenet path index

        # For observation tracking
        self.sv_obs_dict = {'S': [], 'D': [], 'SPEED': []}

    def estimate_frenet_state(self, sv_state, f_idx=0):
        """
        Estimate the current Frenet state of the SV

        Args:
            sv_state: [x, y, yaw, ...]
            f_idx: Starting index for search

        Returns:
            (s, d): Frenet coordinates
        """
        # Check if motionPlanner has a valid path
        if hasattr(self.motionPlanner, 'path') and self.motionPlanner.path is not None:
            return self.motionPlanner.estimate_frenet_state(sv_state, f_idx)
        else:
            # Fallback: use simple projection onto global route
            x, y = sv_state[0], sv_state[1]
            csp = self.motionPlanner.csp

            # Find closest point on the route
            min_dist = float('inf')
            closest_s = 0

            # Sample along the route to find closest point
            for s in range(0, self.max_s, 5):  # Sample every 5m
                rx, ry, _ = csp.calc_position(s)
                dist = math.sqrt((x - rx)**2 + (y - ry)**2)
                if dist < min_dist:
                    min_dist = dist
                    closest_s = s

            # Calculate d (lateral offset)
            rx, ry, _ = csp.calc_position(closest_s)
            yaw_route = csp.calc_yaw(closest_s)

            # Vector from route to vehicle
            dx = x - rx
            dy = y - ry

            # Project onto perpendicular direction (d)
            d = -dx * math.sin(yaw_route) + dy * math.cos(yaw_route)

            return closest_s, d

    def get_observation(self, ev_actor, traffic_actors):
        """
        Generate observation for the RL-SV
        Similar to EV observation but from SV's perspective

        Args:
            ev_actor: The EV (experiment vehicle) actor
            traffic_actors: List of other traffic actors

        Returns:
            Observation tensor for the RL model
        """
        # Get SV's current state
        sv_speed = get_speed(self.sv_actor)
        sv_location = self.sv_actor.get_location()
        sv_yaw = math.radians(self.sv_actor.get_transform().rotation.yaw)

        # Estimate Frenet coordinates
        sv_state = [sv_location.x, sv_location.y, sv_yaw, 0, 0, None, self.max_s]
        sv_s, sv_d = self.estimate_frenet_state(sv_state, 0)

        # Update history
        self.sv_obs_dict['S'].append(sv_s)
        self.sv_obs_dict['D'].append(sv_d)
        self.sv_obs_dict['SPEED'].append(sv_speed / self.maxSpeed)

        # Keep only look_back elements
        if len(self.sv_obs_dict['S']) > self.look_back:
            self.sv_obs_dict['S'] = self.sv_obs_dict['S'][-self.look_back:]
            self.sv_obs_dict['D'] = self.sv_obs_dict['D'][-self.look_back:]
            self.sv_obs_dict['SPEED'] = self.sv_obs_dict['SPEED'][-self.look_back:]

        # Pad if necessary
        while len(self.sv_obs_dict['SPEED']) < self.look_back:
            self.sv_obs_dict['SPEED'].insert(0, 0)
            self.sv_obs_dict['S'].insert(0, sv_s)
            self.sv_obs_dict['D'].insert(0, sv_d)

        # Simplified observation: just use SV's own state and relative position to EV
        # For a full implementation, you'd enumerate all surrounding vehicles

        ev_location = ev_actor.get_location()
        ev_yaw = math.radians(ev_actor.get_transform().rotation.yaw)
        ev_state = [ev_location.x, ev_location.y, ev_yaw, 0, 0, None, self.max_s]
        ev_s, ev_d = self.motionPlanner.estimate_frenet_state(ev_state, 0)

        # Relative position to EV
        rel_s = (ev_s - sv_s) / self.max_s

        # Create observation tensor (simplified version)
        # Shape: (TIME_STEP + 1, 9) - matching EV observation space
        time_step = int(cfg.GYM_ENV.TIME_STEP)
        obs_timesteps = []

        for i in range(time_step + 1):
            idx = max(0, len(self.sv_obs_dict['SPEED']) - (time_step + 1 - i))
            obs_row = [
                self.sv_obs_dict['SPEED'][idx],  # SV speed (normalized)
                rel_s,  # Relative position to EV
                0, 0, 0, 0, 0, 0, 0  # Placeholders for other vehicles
            ]
            obs_timesteps.append(obs_row)

        return np.array(obs_timesteps, dtype=np.float32)

    def should_overtake(self, ev_actor):
        """
        Determine if the SV should attempt to overtake the EV

        Args:
            ev_actor: The EV actor

        Returns:
            bool: True if overtaking should be attempted
        """
        # Get positions
        sv_location = self.sv_actor.get_location()
        sv_yaw = math.radians(self.sv_actor.get_transform().rotation.yaw)
        sv_state = [sv_location.x, sv_location.y, sv_yaw, 0, 0, None, self.max_s]
        sv_s, sv_d = self.estimate_frenet_state(sv_state, 0)

        ev_location = ev_actor.get_location()
        ev_yaw = math.radians(ev_actor.get_transform().rotation.yaw)
        ev_state = [ev_location.x, ev_location.y, ev_yaw, 0, 0, None, self.max_s]
        ev_s, ev_d = self.motionPlanner.estimate_frenet_state(ev_state, 0)

        # Check if EV is ahead and in adjacent/same lane
        is_ev_ahead = ev_s > sv_s
        lane_diff = abs(ev_d - sv_d)
        is_same_or_adjacent = lane_diff < 2 * self.LANE_WIDTH

        return is_ev_ahead and is_same_or_adjacent and not self.overtake_completed

    def execute_control_step(self, ev_actor, traffic_actors, elapsed_time):
        """
        Execute one control step for the RL-SV

        Args:
            ev_actor: The EV actor
            traffic_actors: List of traffic actor dictionaries
            elapsed_time: Time elapsed since episode start

        Returns:
            (sv_s, sv_d, sv_speed): Current state of the SV
        """
        # Get observation
        obs = self.get_observation(ev_actor, traffic_actors)

        # Get action from RL model
        action, _ = self.rl_model.predict(obs, deterministic=True)

        # Determine if we should attempt overtaking
        if not self.overtake_initiated and self.should_overtake(ev_actor):
            self.overtake_initiated = True
            print(f"RL-SV: Initiating overtake maneuver at t={elapsed_time:.1f}s")
            # Bias action toward lane change (left preference)
            action = np.clip(action - 0.5, -1, 1)  # Bias left

        # Execute motion planning
        sv_location = self.sv_actor.get_location()
        sv_speed = get_speed(self.sv_actor)
        sv_acc_vec = self.sv_actor.get_acceleration()
        sv_acc = math.sqrt(sv_acc_vec.x ** 2 + sv_acc_vec.y ** 2 + sv_acc_vec.z ** 2)
        sv_yaw = math.radians(self.sv_actor.get_transform().rotation.yaw)
        sv_temp = [self.sv_actor.get_velocity(), self.sv_actor.get_acceleration()]

        sv_state = [sv_location.x, sv_location.y, sv_speed, sv_acc, sv_yaw, sv_temp, self.max_s]

        # Get current Frenet position
        sv_s, sv_d = self.estimate_frenet_state([sv_location.x, sv_location.y, sv_yaw, 0, 0, sv_temp, self.max_s], 0)

        # Run motion planner
        fpath, lanechange, off_the_road = self.motionPlanner.run_step_single_path(
            sv_state, f_idx=self.f_idx, df_n=float(action), Tf=5, Vf_n=-1
        )

        # Check if path was generated successfully
        if fpath is None:
            print("[WARNING] RL-SV: Failed to generate path")
            return sv_s, sv_d, sv_speed

        # Follow the path for a short duration
        wps_to_go = len(fpath.t) - 3
        self.f_idx = 1

        # Execute path following for limited iterations
        for _ in range(min(5, wps_to_go)):  # Follow for 5 steps or until path end
            sv_state_update = [
                self.sv_actor.get_location().x,
                self.sv_actor.get_location().y,
                math.radians(self.sv_actor.get_transform().rotation.yaw),
                0, 0, sv_temp, self.max_s
            ]

            # Find closest waypoint
            min_dist = 300
            closest_idx = self.f_idx
            sv_loc = [sv_state_update[0], sv_state_update[1]]

            for i in range(min(10, wps_to_go - self.f_idx)):
                temp_wp = [fpath.x[self.f_idx + i], fpath.y[self.f_idx + i]]
                dist = math.sqrt((sv_loc[0] - temp_wp[0])**2 + (sv_loc[1] - temp_wp[1])**2)
                if dist <= min_dist:
                    closest_idx = self.f_idx + i
                    min_dist = dist

            self.f_idx = closest_idx
            cmdWP = [fpath.x[self.f_idx], fpath.y[self.f_idx]]
            cmdWP2 = [fpath.x[min(self.f_idx + 1, len(fpath.x) - 1)], fpath.y[min(self.f_idx + 1, len(fpath.y) - 1)]]

            # Get vehicle ahead
            vehicle_ahead = self.sv_sensor.get_vehicle_ahead()
            cmdSpeed = self.IDM.run_step(vd=self.targetSpeed, vehicle_ahead=vehicle_ahead)

            # Execute control
            control = self.vehicleController.run_step_2_wp(cmdSpeed, cmdWP, cmdWP2)
            self.sv_actor.apply_control(control)

            # Update world (handled by main tick)
            break  # Only execute one step per RL decision

        # Update state tracking
        self.s_history.append(sv_s)
        self.d_value = sv_d

        # Check if overtake is completed
        if self.overtake_initiated and not self.overtake_completed:
            ev_location = ev_actor.get_location()
            ev_yaw = math.radians(ev_actor.get_transform().rotation.yaw)
            ev_state = [ev_location.x, ev_location.y, ev_yaw, 0, 0, None, self.max_s]
            ev_s, _ = self.motionPlanner.estimate_frenet_state(ev_state, 0)

            if sv_s > ev_s + 10:  # 10m ahead of EV
                self.overtake_completed = True
                print(f"RL-SV: Overtake completed at t={elapsed_time:.1f}s")

        return sv_s, sv_d, sv_speed

    def reset(self):
        """Reset the controller state"""
        self.overtake_initiated = False
        self.overtake_completed = False
        self.sv_obs_dict = {'S': [], 'D': [], 'SPEED': []}
        self.s_history = deque([0], maxlen=50)
        self.vehicleController.reset()
