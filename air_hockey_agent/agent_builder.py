import threading
import time

import numpy as np
from scipy.interpolate import CubicSpline

from air_hockey_challenge.framework.agent_base import AgentBase
from air_hockey_challenge.utils import inverse_kinematics, world_to_robot
from baseline.baseline_agent import BezierPlanner, TrajectoryOptimizer, PuckTracker


def build_agent(env_info, **kwargs):
    """
    Function where an Agent that controls the environments should be returned.
    The Agent should inherit from the mushroom_rl Agent base env.

    Args:
        env_info (dict): The environment information
        kwargs (any): Additionally setting from agent_config.yml
    Returns:
         (AgentBase) An instance of the Agent
    """
    return UnifiedHockeyAgent(env_info, **kwargs)


class UnifiedHockeyAgent(AgentBase):
    def __init__(self, env_info, agent_id=1, mode="auto", **kwargs):
        """
        Unified agent that can both hit and defend based on puck parameters
        
        Args:
            mode: "hit", "defend", or "auto" (automatically switch based on puck parameters)
        """
        super(UnifiedHockeyAgent, self).__init__(env_info, agent_id, **kwargs)
        
        # Common initialization
        self.last_cmd = None
        self.joint_trajectory = None
        self.restart = True
        self.optimization_failed = False
        self._obs = None
        self.mode = mode
        
        # Timing and physics parameters
        self.dt = 1 / self.env_info['robot']['control_frequency']
        self.ee_height = self.env_info['robot']["ee_desired_height"]

        # Table boundaries
        self.bound_points = np.array([[-(self.env_info['table']['length'] / 2 - 0.05),
                                       -(self.env_info['table']['width'] / 2 - 0.05)],
                                      [-(self.env_info['table']['length'] / 2 - 0.05),
                                       (self.env_info['table']['width'] / 2 - 0.05)],
                                      [-0.3, (self.env_info['table']['width'] / 2 - 0.05)],
                                      [-0.3, -(self.env_info['table']['width'] / 2 - 0.05)]])
        self.bound_points = self.bound_points + np.tile([1.51, 0.], (4, 1))

        # Planning components
        table_bounds = np.array([[self.bound_points[0], self.bound_points[1]],
                                 [self.bound_points[1], self.bound_points[2]],
                                 [self.bound_points[2], self.bound_points[3]],
                                 [self.bound_points[3], self.bound_points[0]]])
        self.bezier_planner = BezierPlanner(table_bounds, self.dt)
        self.optimizer = TrajectoryOptimizer(self.env_info)
        self.puck_tracker = PuckTracker(env_info, agent_id=agent_id)

        # Puck parameter thresholds for mode switching
        self.puck_thresholds = {
            'hit': {
                'position_x': [0.81, 1.31],      # x range for hitting
                'position_y': [-0.39, 0.39],     # y range for hitting  
                'linear_speed': [0, 0.5],        # linear speed range for hitting
                'angular_speed': [-2, 2]         # angular speed range for hitting
            },
            'defend': {
                'position_x': [1.80, 2.16],      # x range for defending
                'position_y': [-0.4, 0.4],       # y range for defending
                'linear_speed': [1, 5],          # linear speed range for defending
                'angular_speed': [-10, 10]       # angular speed range for defending
            }
        }

        # Agent-specific parameters
        self.agent_params = {
            'hit_range': [0.8, 1.3],
            'defend_line': 0.8,
            'max_plan_steps': 10,
            'predicted_time': 0.75,
            'hit_vel': 3.0
        }

        # Mode-specific state variables
        self._init_mode_variables()
        
        # Threading control
        self.plan_thread = None
        self.tactic_finished = False
        self._stop_thread = False
        self._round_finished = False

    def _init_mode_variables(self):
        """Initialize mode-specific variables"""
        # Common to both modes
        self.plan_new_trajectory = True
        self.x_cmd = None
        self.v_cmd = None
        self.replan_time = 0
        self.x_init = None
        self.q_init = None
        
        # Hitting mode variables
        self.hit_finished = False
        self.replan_hit = False
        
        # Defending mode variables  
        self.defend_finished = False
        
        # Joint anchor positions based on robot type
        if self.env_info['robot']['n_joints'] == 3:
            self.joint_anchor_pos = np.array([-0.9273, 0.9273, np.pi / 2])
        else:
            self.joint_anchor_pos = np.array([6.28479822e-11, 7.13520517e-01, -2.96302903e-11, -5.02477487e-01,
                                              -7.67250279e-11, 1.92566224e+00, -2.34645597e-11])

        # Goal position for hitting
        goal_pos = np.array([1.51 + 0.98, 0.0, 0.0])  # Absolute position
        goal_pos_robot = world_to_robot(self.env_info["robot"]["base_frame"][0], goal_pos)
        self.goal_pos_2d = goal_pos_robot[0][:2]

    def _get_puck_velocity(self, obs):
        """Extract puck linear and angular velocity from observation"""
        # Assuming puck state is [pos_x, pos_y, pos_z, lin_vel_x, lin_vel_y, lin_vel_z, ang_vel_x, ang_vel_y, ang_vel_z]
        puck_state = self.get_puck_pos(obs)
        if len(puck_state) >= 9:
            lin_vel = puck_state[3:6]  # Linear velocity vector
            ang_vel = puck_state[6:9]  # Angular velocity vector
            
            linear_speed = np.linalg.norm(lin_vel)  # Magnitude of linear velocity
            angular_speed = np.linalg.norm(ang_vel)  # Magnitude of angular velocity
            
            return linear_speed, angular_speed
        return 0.0, 0.0

    def _should_switch_to_hit(self, puck_pos, linear_speed, angular_speed):
        """Check if conditions are met for hitting mode"""
        hit_thresh = self.puck_thresholds['hit']
        
        # Check position constraints
        in_hit_x = hit_thresh['position_x'][0] <= puck_pos[0] <= hit_thresh['position_x'][1]
        in_hit_y = hit_thresh['position_y'][0] <= puck_pos[1] <= hit_thresh['position_y'][1]
        
        # Check velocity constraints
        in_hit_lin_speed = hit_thresh['linear_speed'][0] <= linear_speed <= hit_thresh['linear_speed'][1]
        in_hit_ang_speed = hit_thresh['angular_speed'][0] <= angular_speed <= hit_thresh['angular_speed'][1]
        
        # All conditions must be satisfied for hitting
        return in_hit_x and in_hit_y and in_hit_lin_speed and in_hit_ang_speed

    def _should_switch_to_defend(self, puck_pos, linear_speed, angular_speed):
        """Check if conditions are met for defending mode"""
        defend_thresh = self.puck_thresholds['defend']
        
        # Check position constraints
        in_defend_x = defend_thresh['position_x'][0] <= puck_pos[0] <= defend_thresh['position_x'][1]
        in_defend_y = defend_thresh['position_y'][0] <= puck_pos[1] <= defend_thresh['position_y'][1]
        
        # Check velocity constraints
        in_defend_lin_speed = defend_thresh['linear_speed'][0] <= linear_speed <= defend_thresh['linear_speed'][1]
        in_defend_ang_speed = defend_thresh['angular_speed'][0] <= angular_speed <= defend_thresh['angular_speed'][1]
        
        # All conditions must be satisfied for defending
        return in_defend_x and in_defend_y and in_defend_lin_speed and in_defend_ang_speed

    def _get_current_mode(self):
        """Determine whether to hit or defend based on puck parameters"""
        if self.mode == "hit":
            return "hit"
        elif self.mode == "defend":
            return "defend"
        else:  # auto mode - use puck parameter-based switching
            if self._obs is None:
                return "defend"  # Default to defend
                
            puck_pos = self.get_puck_pos(self._obs)
            linear_speed, angular_speed = self._get_puck_velocity(self._obs)
            
            # Priority: defend conditions first (since puck is moving faster and in defensive zone)
            if self._should_switch_to_defend(puck_pos, linear_speed, angular_speed):
                return "defend"
            elif self._should_switch_to_hit(puck_pos, linear_speed, angular_speed):
                return "hit"
            else:
                # # Default behavior based on puck position
                # if puck_pos[0] < 0.0:  # Puck in our half
                #     return "defend"
                # else:  # Puck in opponent half
                    return "hit"

    def reset(self):
        """Reset the agent state - called at the start of each round"""
        # Stop planning thread
        self._stop_thread = True
        if self.plan_thread is not None and self.plan_thread.is_alive():
            self.plan_thread.join(timeout=0.2)
        
        # Reset all state variables
        self.last_cmd = None
        self.joint_trajectory = []
        self.optimization_failed = False
        self._obs = None
        self.tactic_finished = False
        self._round_finished = False
        self._stop_thread = False
        self.restart = True
        
        # Reset mode-specific state
        self._init_mode_variables()

    def draw_action(self, obs):
        """Main interface method called by environment"""
        # Check if we need to restart (new round or first step)
        if self.restart:
            self._initialize_agent(obs)
            
        # Update puck tracking
        self.puck_tracker.step(self.get_puck_pos(obs))
        self._obs = obs.copy()

        return self._get_next_command()

    def _initialize_agent(self, obs):
        """Initialize agent state on first step or reset"""
        self.restart = False
        puck_pos = self.get_puck_pos(obs)

        # Initialize common state
        ee_pos, _ = self.get_ee_pose(obs)
        self.x_cmd = ee_pos[:2]
        self.v_cmd = np.zeros(2)
        self.q_cmd = self.get_joint_pos(obs)
        self.dq_cmd = self.get_joint_vel(obs)
        self.x_init = self.x_cmd.copy()
        self.q_init = self.q_cmd.copy()

        # Reset puck tracker with new puck position
        self.puck_tracker.reset(puck_pos)
        
        # Initialize command and trajectory
        self.last_cmd = np.vstack([self.q_cmd, self.dq_cmd])
        self.q_anchor_pos = self.q_cmd.copy()
        self.joint_trajectory = np.array([[self.q_cmd, self.dq_cmd]])

        # Start planning thread if not already running
        if self.plan_thread is None or not self.plan_thread.is_alive():
            self.plan_thread = threading.Thread(target=self._plan_trajectory_thread, daemon=True)
            self._stop_thread = False
            self.plan_thread.start()

    def _get_next_command(self):
        """Get the next command from trajectory or return zero velocity"""
        if len(self.joint_trajectory) > 0:
            joint_pos_des, joint_vel_des = self.joint_trajectory[0]
            self.joint_trajectory = self.joint_trajectory[1:]
            self.last_cmd[1] = joint_vel_des
            self.last_cmd[0] = joint_pos_des
        else:
            # Return to anchor position if no trajectory
            self.last_cmd[1] = np.zeros(self.env_info['robot']['n_joints'])
            if not self.tactic_finished and not self._round_finished:
                time.sleep(0.001)
        return self.last_cmd

    def _plan_trajectory_thread(self):
        """Main planning thread that selects strategy based on mode"""
        planning_cycles = 0
        
        while not self._stop_thread and not self.restart:
            planning_cycles += 1
            time.sleep(0.01)
            
            if self._stop_thread or self.restart or self._round_finished:
                break
                
            if self._obs is None:
                continue
            
            try:
                # Determine current mode based on puck parameters
                current_mode = self._get_current_mode()
                
                # Execute appropriate planning strategy
                if current_mode == "hit":
                    self._execute_hitting_strategy()
                else:  # defend
                    self._execute_defending_strategy()
                    
                # Reset planning flags periodically to allow replanning
                if planning_cycles % 50 == 0:
                    if self.hit_finished:
                        self.hit_finished = False
                    if self.defend_finished:
                        self.defend_finished = False
                        
            except Exception as e:
                print(f"Error in planning thread: {e}")
                continue

    def _execute_hitting_strategy(self):
        """Execute hitting strategy planning"""
        opt_trial = 0
        max_opt_trials = 3
        
        for _ in range(max_opt_trials):
            if self._stop_thread or self.restart:
                break
                
            if len(self.joint_trajectory) < self.agent_params['max_plan_steps'] and self._obs is not None:
                predicted_state, P, t_predict = self.puck_tracker.get_prediction(
                    self.agent_params['predicted_time'], self.agent_params['defend_line']
                )
                
                if self._should_hit(predicted_state) and not self.hit_finished:
                    if self.replan_hit:
                        self.plan_new_trajectory = True
                        self.agent_params['predicted_time'] = 0.75
                        self.replan_hit = False
                    ee_traj, q_anchor = self.plan_hit_trajectory(predicted_state, 
                                                                self.agent_params['hit_vel'], 
                                                                self.agent_params['predicted_time'])
                else:
                    self.plan_new_trajectory = True
                    if self.agent_params['predicted_time'] <= 1e-3:
                        self.agent_params['predicted_time'] = 0.5
                    ee_traj, q_anchor = self.plan_stop_trajectory(self.agent_params['predicted_time'])

                if ee_traj is not None and len(ee_traj) > 0:
                    success, joint_pos_traj = self.optimizer.optimize_trajectory(ee_traj, self.q_cmd, self.dq_cmd, q_anchor)
                    
                    if not success:
                        self.agent_params['hit_vel'] = max(0.3, self.agent_params['hit_vel'] * 0.8)
                        self.hit_finished = False
                        self.agent_params['predicted_time'] += 0.1
                        self.replan_time = 0.
                        opt_trial += 1
                        continue
                    elif len(joint_pos_traj) > 0:
                        self._update_trajectory(joint_pos_traj, ee_traj)
                        break
                else:
                    opt_trial += 1
                    continue

        if opt_trial >= max_opt_trials:
            self.hit_finished = True

    def _execute_defending_strategy(self):
        """Execute defending strategy planning"""
        opt_trial = 0
        max_opt_trials = 3
        
        for _ in range(max_opt_trials):
            if self._stop_thread or self.restart:
                break
                
            if len(self.joint_trajectory) < self.agent_params['max_plan_steps'] and self._obs is not None:
                t_predict = 1.0
                state, P, t_predict = self.puck_tracker.get_prediction(t_predict, self.agent_params['defend_line'])
                
                if np.linalg.det(P[:2, :2]) < 1e-3:  # Prediction is reliable
                    joint_pos = self.get_joint_pos(self._obs)
                    joint_vel = self.get_joint_vel(self._obs)
                    puck_pos = state[[0, 1, 4]]
                    ee_pos, _ = self.get_ee_pose(self._obs)

                    ee_traj, switch_idx = self.plan_defend_trajectory(puck_pos, ee_pos, t_predict)
                    
                    if ee_traj is not None and len(ee_traj) > 0:
                        success, joint_pos_traj = self.optimizer.optimize_trajectory(ee_traj, joint_pos, joint_vel, None)
                        
                        if success and len(joint_pos_traj) > 0:
                            new_trajectory = self.cubic_spline_interpolation(joint_pos_traj)
                            if len(new_trajectory) > 0:
                                if len(self.joint_trajectory) > 0:
                                    self.joint_trajectory = np.vstack([self.joint_trajectory, new_trajectory])
                                else:
                                    self.joint_trajectory = new_trajectory
                            self.defend_finished = True
                            break
                        else:
                            opt_trial += 1
                            self.optimization_failed = True
                    else:
                        opt_trial += 1
                else:
                    opt_trial += 1
            else:
                break

        if opt_trial >= max_opt_trials:
            self.optimization_failed = True

    def _should_hit(self, state):
        """Determine if hitting is appropriate based on puck position"""
        if (self.agent_params['hit_range'][0] < state[0] < self.agent_params['hit_range'][1] and 
            np.abs(state[1]) < self.env_info['table']['width'] / 2 - self.env_info['puck']['radius'] - 
            2 * self.env_info['mallet']['radius']):
            return True
        return False

    def _update_trajectory(self, joint_pos_traj, ee_traj):
        """Update the joint trajectory with new planned trajectory"""
        if joint_pos_traj.shape[0] > 2 * self.agent_params['max_plan_steps'] and not self.hit_finished:
            traj_len = self.agent_params['max_plan_steps']
        else:
            traj_len = joint_pos_traj.shape[0]

        joint_pos_traj = joint_pos_traj[:traj_len]
        
        if hasattr(self.bezier_planner, 't_final'):
            self.agent_params['predicted_time'] = max(0.1, self.bezier_planner.t_final - traj_len * self.dt)
        
        new_trajectory = self.cubic_spline_interpolation(joint_pos_traj)
        
        if len(new_trajectory) > 0:
            if len(self.joint_trajectory) > 0:
                self.joint_trajectory = np.vstack([self.joint_trajectory, new_trajectory])
            else:
                self.joint_trajectory = new_trajectory
                
            if traj_len > 0:
                self.x_cmd = ee_traj[traj_len - 1][:3].copy()
                self.v_cmd = ee_traj[traj_len - 1][3:6].copy()
                self.q_cmd = self.joint_trajectory[-1][0].copy()
                self.dq_cmd = self.joint_trajectory[-1][1].copy()

        self.plan_new_trajectory = False
        self.replan_time = self.agent_params['max_plan_steps'] * self.dt

    # [Keep all the trajectory planning methods the same as before...]
    def plan_hit_trajectory(self, predicted_state, hit_vel, t_predict):
        """Plan trajectory for hitting the puck"""
        try:
            puck_pos = predicted_state[:2]

            hit_dir_2d = self.goal_pos_2d - puck_pos[:2]
            hit_dir_norm = np.linalg.norm(hit_dir_2d)
            if hit_dir_norm < 1e-6:
                hit_dir_2d = np.array([1.0, 0.0])
            else:
                hit_dir_2d = hit_dir_2d / hit_dir_norm

            hit_pos_2d = puck_pos[:2] - hit_dir_2d * (self.env_info['puck']['radius'] + self.env_info['mallet']['radius'])
            hit_vel_2d = hit_dir_2d * hit_vel

            if self.plan_new_trajectory:
                self.q_anchor_pos = self.solve_anchor_pos_ik_null(hit_pos_2d, hit_dir_2d, self.q_init, solve_max_time=5e-3)
                self.bezier_planner.compute_control_point(self.x_cmd[:2], self.v_cmd[:2], hit_pos_2d,
                                                          hit_vel_2d, t_predict)
                cart_traj = self.generate_bezier_trajectory(self.agent_params['max_plan_steps'])
            else:
                if self.bezier_planner.t_final > self.replan_time:
                    self.q_anchor_pos = self.solve_anchor_pos_ik_null(hit_pos_2d, hit_dir_2d, self.q_init,
                                                                      solve_max_time=0.1)
                    self.bezier_planner.update_bezier_curve(self.replan_time, hit_pos_2d, hit_vel_2d, t_predict)
                cart_traj = self.generate_bezier_trajectory()

            if hasattr(self.bezier_planner, 't_final') and self.bezier_planner.t_final <= 2 * self.agent_params['max_plan_steps'] * self.dt:
                self.hit_finished = True
                
            return cart_traj, self.q_anchor_pos
        except Exception as e:
            print(f"Error in plan_hit_trajectory: {e}")
            return None, self.q_init

    def plan_defend_trajectory(self, puck_pos, ee_pos, t_plan):
        """Plan trajectory for defending against the puck"""
        try:
            hit_dir_2d = np.array([0., np.sign(puck_pos[1])])
            hit_pos_2d = puck_pos[:2] - hit_dir_2d * (self.env_info['mallet']['radius'])
            start_pos_2d = ee_pos[:2]

            hit_vel = 0
            self.bezier_planner.compute_control_point(start_pos_2d, np.zeros(2), hit_pos_2d, hit_dir_2d * hit_vel, t_plan)

            # Generate hitting trajectory
            hit_traj = self.generate_bezier_trajectory_full()

            # Plan return trajectory
            last_point_2d = hit_traj[-1, :2]
            last_vel_2d = hit_traj[-1, 3:5]
            stop_point = np.array([0.65, 0.])
            
            self.bezier_planner.compute_control_point(last_point_2d, last_vel_2d, stop_point, np.zeros(2), 1.5)
            return_traj = self.generate_bezier_trajectory_full()

            ee_traj = np.vstack([hit_traj, return_traj])
            return ee_traj, len(hit_traj)
        except Exception as e:
            print(f"Error in plan_defend_trajectory: {e}")
            return None, 0

    def plan_stop_trajectory(self, t_predict):
        """Plan trajectory to stop or return to ready position"""
        try:
            if np.linalg.norm(self.v_cmd) > 1e-2:
                x_stop = (self.x_cmd[:2] + self.v_cmd[:2] / 5)
                self.hit_finished = True
            elif np.linalg.norm(self.x_cmd[:2] - self.x_init) > 1e-3:
                x_stop = self.x_init.copy()
                t_predict = 1.5
                self.hit_finished = True
            else:
                x_stop = self.x_init.copy()
                self.hit_finished = False
                self.replan_hit = True

            # Ensure stop position is within bounds
            x_stop = np.clip(x_stop, self.bound_points[0] + 0.05, self.bound_points[2] - 0.05)
            self.bezier_planner.compute_control_point(self.x_cmd[:2], self.v_cmd[:2], x_stop,
                                                      np.zeros_like(self.x_init), t_predict)
            cart_traj = self.generate_bezier_trajectory()
            return cart_traj, self.q_init
        except Exception as e:
            print(f"Error in plan_stop_trajectory: {e}")
            return None, self.q_init

    def generate_bezier_trajectory(self, max_steps=-1):
        """Generate Bezier trajectory for specified number of steps"""
        try:
            if max_steps > 0:
                t_plan = np.minimum(self.bezier_planner.t_final, max_steps * self.dt)
            else:
                t_plan = self.bezier_planner.t_final
                
            time_points = np.arange(self.dt, t_plan + 1e-6, self.dt)
            if len(time_points) == 0:
                time_points = np.array([self.dt])
                
            res = []
            for t_i in time_points:
                point_data = self.bezier_planner.get_point(t_i)
                res.append(point_data)
            
            res = np.array(res)
            
            if res.ndim == 1:
                p = res[0] if len(res) > 0 else np.array([])
                dp = res[1] if len(res) > 1 else np.array([])
                ddp = res[2] if len(res) > 2 else np.array([])
            else:
                p = res[:, 0] if res.shape[0] > 0 else np.array([])
                dp = res[:, 1] if res.shape[0] > 0 else np.array([])
                ddp = res[:, 2] if res.shape[0] > 0 else np.array([])

            if len(p) == 0:
                return np.array([])

            if p.ndim == 1:
                p = p.reshape(-1, 1)
            if dp.ndim == 1:
                dp = dp.reshape(-1, 1)
            if ddp.ndim == 1:
                ddp = ddp.reshape(-1, 1)

            p = np.hstack([p, np.ones((p.shape[0], 1)) * self.env_info['robot']["ee_desired_height"]])
            dp = np.hstack([dp, np.zeros((dp.shape[0], 1))])
            ddp = np.hstack([ddp, np.zeros((ddp.shape[0], 1))])
            return np.hstack([p, dp, ddp])
        except Exception as e:
            print(f"Error in generate_bezier_trajectory: {e}")
            return np.array([])

    def generate_bezier_trajectory_full(self):
        """Generate full Bezier trajectory from start to finish"""
        try:
            time_points = np.arange(0, self.bezier_planner.t_final + 1e-6, self.dt)
            if len(time_points) == 0:
                return np.array([])
                
            res = []
            for t_i in time_points:
                point_data = self.bezier_planner.get_point(t_i)
                res.append(point_data)
            
            res = np.array(res)
            
            if res.ndim == 1:
                p = res[0] if len(res) > 0 else np.array([])
                dp = res[1] if len(res) > 1 else np.array([])
                ddp = res[2] if len(res) > 2 else np.array([])
            else:
                p = res[1:, 0] if res.shape[0] > 1 else np.array([])
                dp = res[1:, 1] if res.shape[0] > 1 else np.array([])
                ddp = res[1:, 2] if res.shape[0] > 1 else np.array([])

            if len(p) == 0:
                return np.array([])

            if p.ndim == 1:
                p = p.reshape(-1, 1)
            if dp.ndim == 1:
                dp = dp.reshape(-1, 1)
            if ddp.ndim == 1:
                ddp = ddp.reshape(-1, 1)

            p = np.hstack([p, np.ones((p.shape[0], 1)) * self.ee_height])
            dp = np.hstack([dp, np.zeros((dp.shape[0], 1))])
            ddp = np.hstack([ddp, np.zeros((ddp.shape[0], 1))])

            return np.hstack([p, dp, ddp])
        except Exception as e:
            print(f"Error in generate_bezier_trajectory_full: {e}")
            return np.array([])
        
    def get_joint_trajectory(self, ee_traj):
        init_q = self.last_cmd[0]
        joint_pos_traj = list()
        while len(ee_traj) > 0:
            ee_pos_des = ee_traj[0][:3]
            ee_traj = ee_traj[1:]
            success, joint_pos_des = inverse_kinematics(self.robot_model, self.robot_data,
                                                        ee_pos_des, initial_q=init_q)
            if not success:
                joint_pos_traj.clear()
                return joint_pos_traj
            init_q = joint_pos_des
            joint_pos_traj.append(joint_pos_des[:self.env_info['robot']['n_joints']])
        return joint_pos_traj    

    def cubic_spline_interpolation(self, joint_pos_traj):
        """Convert joint position trajectory to smooth trajectory with velocities"""
        try:
            joint_pos_traj = np.array(joint_pos_traj)
            if len(joint_pos_traj) == 0:
                return np.array([])
                
            t = np.linspace(0, (len(joint_pos_traj) - 1) * self.dt, len(joint_pos_traj))

            f = CubicSpline(t, joint_pos_traj, axis=0)
            df = f.derivative(1)
            
            pos = f(t)
            vel = df(t)
            
            return np.stack([pos, vel], axis=1)
        except Exception as e:
            print(f"Error in cubic_spline_interpolation: {e}")
            return np.array([])

    def solve_anchor_pos_ik_null(self, hit_pos_2d, hit_dir_2d, q_0, solve_max_time):
        """Solve inverse kinematics for hitting configuration"""
        try:
            hit_pos = np.concatenate([hit_pos_2d, [self.env_info['robot']["ee_desired_height"]]])
            hit_dir = np.concatenate([hit_dir_2d, [0]])
            success, q_star = self.optimizer.solve_hit_config_ik_null(hit_pos, hit_dir, q_0, max_time=solve_max_time)
            return q_star
        except Exception as e:
            print(f"Error in solve_anchor_pos_ik_null: {e}")
            return q_0

    def stop(self):
        """Stop the agent and planning thread"""
        self._stop_thread = True
        self.restart = True
        if self.plan_thread is not None and self.plan_thread.is_alive():
            self.plan_thread.join(timeout=0.1)


def main():
    """Main function for testing the unified agent"""
    from air_hockey_challenge.framework.air_hockey_challenge_wrapper import AirHockeyChallengeWrapper
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("tkAgg")

    # Test in hit environment first
    env = AirHockeyChallengeWrapper(env="7dof-hit", interpolation_order=3, debug=True)
    agent = UnifiedHockeyAgent(env.base_env.env_info, mode="auto")

    obs = env.reset()
    agent.reset()

    rounds_played = 0
    steps = 0
    
    try:
        while rounds_played < 10:
            steps += 1
            action = agent.draw_action(obs)
            obs, reward, done, info = env.step(action)
            env.render()

            if done or steps > env.info.horizon:
                rounds_played += 1
                print(f"Round {rounds_played} finished. Steps: {steps}, Reward: {reward}")
                
                nq = env.base_env.env_info['robot']['n_joints']
                if env.base_env.debug and rounds_played % 3 == 0:
                    trajectory_record = np.array(env.base_env.controller_record)
                    fig, axes = plt.subplots(3, nq)
                    nq_total = nq * env.base_env.n_agents
                    for j in range(nq):
                        axes[0, j].plot(trajectory_record[:, j])
                        axes[0, j].plot(trajectory_record[:, j + nq_total])
                        axes[1, j].plot(trajectory_record[:, j + 2 * nq_total])
                        axes[1, j].plot(trajectory_record[:, j + 3 * nq_total])
                        axes[2, j].plot(trajectory_record[:, j + 4 * nq_total])
                    plt.suptitle(f"Round {rounds_played} Trajectories")
                    plt.show()

                steps = 0
                obs = env.reset()
                agent.reset()
                
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        agent.stop()
        print(f"Finished after {rounds_played} rounds")


if __name__ == '__main__':
    main()