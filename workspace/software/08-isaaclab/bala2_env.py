# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Isaac Lab port of the chapter-04 balance-bot environment (04-domain-randomization/balance_bot_env_dr.py) plus the
7 privileged critic inputs of 07-privileged-critic, with the same observations, actions, reward, termination,
curriculum and domain randomization. Everything runs on the GPU, one env per robot.

Same-as-MuJoCo details that are easy to miss (verified against MuJoCo in parity_check.py):
  * MuJoCo sensors read after mj_step describe the state BEFORE the step (gyro, wheel velocity, accelerometer), so
    the observation is one physics step stale. The port can reproduce that (stale_sensors=True); the default uses fresh
    gyro and wheel velocity because that matched MuJoCo's closed-loop behaviour better in the parity check. The
    accelerometer is the finite-difference acceleration of the IMU site over the step either way.
  * The reward and the tip check use the noisy pitch observation.
  * The action penalty uses the raw (unclipped) action until motor noise is on (phase 4), then the clipped one.
  * The privileged forward velocity is MuJoCo's cvel: velocity of the whole-robot centre of mass point attached to
    the chassis, also one step stale. x, y and yaw rate are post-step.
Deliberate difference: friction randomization is effective (see FRICTION below).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from bala2_asset import BALA2_CFG, GEAR, AXLE_Z, make_cfg

IMU_SITE = (-0.008, 0.0225, 0.040)  # MJCF imu_site in the chassis frame
GRAVITY = 9.81
ALPHA = 0.99
TIP_RAD = math.radians(30.0)
ENC_TICK = 2.0 * math.pi / 420.0      # rad per encoder count (BALA2: 420 counts per revolution)
ENC_HIST = 9                           # counts of the last 8 steps plus the current one, as in the firmware

# FRICTION. MuJoCo uses max(wheel 0.8, ground), so ground friction below 0.8 does nothing there. In PhysX the default
# combine mode is the average of the two materials. Ground material is fixed at 0.8; the wheel material is set per env
# to w = 1.6*s - 0.8, so the effective friction (0.8 + w) / 2 = 0.8*s for s in 0.5..1.5, as MuJoCo would give if
# only the ground were scaled and the maximum rule did not apply. (s = friction scale, nominal 1.0 -> 0.8.)
GROUND_FRICTION = 0.8


@dataclass
class Phase:
    """Settings of one of the 7 curriculum phases (cumulative, as in train.py / the notebook)."""
    pitch_coef: float = 0.5
    action_coef: float = 0.01
    position_coef: float = 0.0
    yaw_coef: float = 0.0
    obs_noise: bool = False      # pitch 0.01, rate 0.01, wheel 0.1
    delay_max: int = 0           # random per episode in 0..delay_max
    motor_noise: float = 0.0
    push_prob: float = 0.0
    push_force: float = 0.0
    mass_range: tuple = (1.0, 1.0)
    friction_range: tuple = (1.0, 1.0)
    gain_range: tuple = (1.0, 1.0)
    ridge_prob: float = 0.0
    ridge_torque: float = 0.0


def phase_config(phase: int) -> Phase:
    p = Phase()
    if phase >= 2:
        p.position_coef, p.yaw_coef = 0.001, 0.1
    if phase >= 3:
        p.obs_noise, p.delay_max = True, 1
    if phase >= 4:
        p.motor_noise, p.push_prob, p.push_force = 0.02, 0.005, 0.3
    if phase >= 5:
        p.mass_range, p.friction_range = (0.8, 1.2), (0.5, 1.5)
    if phase >= 6:
        p.gain_range = (0.6, 1.0)
    if phase >= 7:
        p.ridge_prob, p.ridge_torque = 0.05, 0.005
    return p


@configclass
class Bala2EnvCfg(DirectRLEnvCfg):
    decimation = 1
    episode_length_s = 50.0                  # 10000 steps at 200 Hz
    action_space = 2
    observation_space = 4
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=1)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1024, env_spacing=2.0, replicate_physics=True,
                                                      filter_collisions=True)
    robot: ArticulationCfg = BALA2_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    start_phase: int = 7
    privileged: bool = True                  # also provide the 7 critic-only inputs in group "privileged"
    # --- firmware-faithful extras, all off by default (with them off the original behaviour is unchanged)
    enc_window: int = 0                      # 0: smooth wheel velocity; N >= 1: velocity from encoder counts over N steps
    act_alpha: float = 0.0                   # output low-pass in the loop: f = alpha * f + (1 - alpha) * clip(a); 0 = off
    action_rate_coef: float = 0.0            # reward: - coef * sum((policy output - last output)^2)
    pitch_rate_coef: float = 0.0             # reward: - coef * max(|pitch rate| - thr, 0)^2
    pitch_rate_thr: float = 0.5


class Bala2Env(DirectRLEnv):
    cfg: Bala2EnvCfg

    def __init__(self, cfg: Bala2EnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device
        self.set_phase(cfg.start_phase)
        self.dt = self.cfg.sim.dt * self.cfg.decimation
        # per-env randomized parameters and state
        self.gain = torch.ones(n, device=dev)
        self.mass_scale = torch.ones(n, device=dev)
        self.fric_scale = torch.ones(n, device=dev)
        self.delay = torch.zeros(n, dtype=torch.long, device=dev)
        self.prev_action = torch.zeros(n, 2, device=dev)
        self.pitch_f = torch.zeros(n, device=dev)
        # pre-step cache = what MuJoCo's sensors report after the next step
        self.c_quat = torch.zeros(n, 4, device=dev)
        self.c_gyro_y = torch.zeros(n, device=dev)
        self.c_wheel = torch.zeros(n, 2, device=dev)
        self.c_vsite = torch.zeros(n, 3, device=dev)
        self.c_fwd = torch.zeros(n, device=dev)
        self.obs_actor = torch.zeros(n, 4, device=dev)
        self.obs_priv = torch.zeros(n, 7, device=dev)
        self.noisy_pitch = torch.zeros(n, device=dev)
        self.applied = torch.zeros(n, 2, device=dev)   # action used for the action penalty
        self.act_filt = torch.zeros(n, 2, device=dev)  # output low-pass state
        self.pol_prev = torch.zeros(n, 2, device=dev)  # last policy output, for the action-change penalty
        self.pol_have = torch.zeros(n, dtype=torch.bool, device=dev)
        self.act_rate_sq = torch.zeros(n, device=dev)
        self.enc_hist = torch.zeros(n, ENC_HIST, 2, device=dev)   # encoder counts of the last steps
        self.enc_pos = 0
        self.enc_phase = torch.zeros(n, 2, device=dev)           # unknown position inside one count at power-on
        self.imu = torch.tensor(IMU_SITE, device=dev).repeat(n, 1)
        self.chassis_mass0 = None
        self.wheel_shapes = None
        self.com_chassis = torch.tensor([0.0, 0.0, 0.017], device=dev)
        self.body_mass0 = None  # filled lazily from the physics view
        self.stale_sensors = False  # True = MuJoCo's one-step-stale sensors; False (default) = fresh post-step gyro and wheel velocity, which matched MuJoCo's closed loop better (see parity_report.md)
        self.ep_ret = torch.zeros(n, device=dev)
        self.stats = {"n": 0, "ret": 0.0, "len": 0.0, "falls": 0}
        self.gain_override = None   # evaluation: fixed motor gain per env (tensor of size num_envs)
        self.mass_override = None   # evaluation: fixed chassis mass scale per env
        self.no_reset = False       # video playback: robots that tip over stay down instead of being reset
        self.fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.kick_override = None   # parity checks: fixed initial pitch rate
        self.push_override = None   # parity checks: (n, 3) world-frame chassis force for the next step
        self.action_override = None # parity checks: (n, 2) actions to apply instead of the policy's (open loop)

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        ground = sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=GROUND_FRICTION, dynamic_friction=GROUND_FRICTION, restitution=0.0),
            color=(0.3, 0.4, 0.5))
        ground.func("/World/ground", ground)
        self._paint_robot()
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])
        self.scene.articulations["robot"] = self.robot
        light = sim_utils.DomeLightCfg(intensity=1500.0, color=(0.85, 0.85, 0.9))
        light.func("/World/Light", light)

    def consume_stats(self):
        s, self.stats = self.stats, {"n": 0, "ret": 0.0, "len": 0.0, "falls": 0}
        n = max(s["n"], 1)
        return {"episodes": s["n"], "mean_return": s["ret"] / n, "mean_length": s["len"] / n, "fall_fraction": s["falls"] / n}

    def _paint_robot(self):
        """Bind colours to the robot's visual meshes (the URDF importer leaves them white): red chassis, dark wheels."""
        import omni.usd
        from pxr import UsdShade
        stage = omni.usd.get_context().get_stage()
        looks = {"chassis": ("/World/Looks/chassis_red", (0.87, 0.23, 0.16)), "wheel": ("/World/Looks/wheel_black", (0.08, 0.08, 0.09))}
        for key, (path, rgb) in looks.items():
            cfg = sim_utils.PreviewSurfaceCfg(diffuse_color=rgb, roughness=0.6)
            cfg.func(path, cfg)
        for link, key in (("chassis", "chassis"), ("wheel_left", "wheel"), ("wheel_right", "wheel")):
            prim = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/{link}/visuals")
            if prim.IsValid():
                material = UsdShade.Material(stage.GetPrimAtPath(looks[key][0]))
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)

    def set_phase(self, phase: int):
        self.phase = phase
        self.ph = phase_config(phase)

    # ------------------------------------------------------------------ helpers
    def _site_velocity(self, quat, lin_vel_link, ang_vel_w):
        r_w = quat_apply(quat, self.imu)
        return lin_vel_link + torch.cross(ang_vel_w, r_w, dim=-1)

    def _read_state(self):
        d = self.robot.data
        quat = d.root_link_quat_w
        w_b = d.root_link_ang_vel_b
        v_site = self._site_velocity(quat, d.root_link_lin_vel_w, d.root_link_ang_vel_w)
        return quat, w_b, v_site, d.joint_vel[:, :2]

    def _forward_velocity(self):
        """MuJoCo cvel . xmat[:,0]: velocity of the whole-robot COM point attached to the chassis, along body x."""
        d = self.robot.data
        quat = d.root_link_quat_w
        com_w = d.body_com_pos_w                                   # (n, 3 bodies, 3)
        m = self._masses()                                          # (n, 3)
        tree_com = (com_w * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
        v_c = d.root_com_lin_vel_w
        v = v_c + torch.cross(d.root_link_ang_vel_w, tree_com - com_w[:, 0], dim=-1)
        x_axis = quat_apply(quat, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        return (v * x_axis).sum(-1)

    def _masses(self):
        if self.body_mass0 is None:
            self.body_mass0 = self.robot.root_physx_view.get_masses().to(self.device)
        m = self.body_mass0.clone()
        m[:, 0] *= self.mass_scale
        return m

    # ------------------------------------------------------------------ step pipeline
    def _pre_physics_step(self, actions: torch.Tensor):
        ph = self.ph
        n = self.num_envs
        raw = actions.clone() if self.action_override is None else self.action_override.clone()
        cfg = self.cfg
        if cfg.action_rate_coef > 0.0:
            pol = torch.clamp(raw, -1.0, 1.0)
            self.act_rate_sq = torch.where(self.pol_have, ((pol - self.pol_prev) ** 2).sum(-1), torch.zeros_like(self.act_rate_sq))
            self.pol_prev = pol
            self.pol_have[:] = True
        if cfg.act_alpha > 0.0:     # the firmware's output low-pass, before the action delay and the motor noise
            self.act_filt = cfg.act_alpha * self.act_filt + (1.0 - cfg.act_alpha) * torch.clamp(raw, -1.0, 1.0)
            raw = self.act_filt.clone()
        # action delay: the delayed env applies last step's action (buffer starts at zeros)
        delayed = self.delay > 0
        applied = torch.where(delayed.unsqueeze(-1), self.prev_action, raw)
        self.prev_action = raw
        if ph.motor_noise > 0.0:
            noise = (torch.rand(n, 2, device=self.device) * 2.0 - 1.0) * ph.motor_noise
            applied = torch.clamp(applied + noise, -1.0, 1.0)
        self.applied = applied
        torque = torch.clamp(applied, -1.0, 1.0) * (GEAR * self.gain).unsqueeze(-1)
        # tire-ridge torques on the axles
        if ph.ridge_prob > 0.0:
            hit = (torch.rand(n, device=self.device) < ph.ridge_prob).unsqueeze(-1)
            ridge = (torch.rand(n, 2, device=self.device) * 2.0 - 1.0) * ph.ridge_torque
            torque = torque + torch.where(hit, ridge, torch.zeros_like(ridge))
        self.torque = torque
        # random pushes on the chassis (x, y, one step, applied at the chassis centre of mass, world frame)
        force = torch.zeros(n, 3, 3, device=self.device)
        pos = torch.zeros(n, 3, 3, device=self.device)
        pos[:, 0, :] = self.robot.data.body_com_pos_w[:, 0, :]   # is_global=True: world position of the chassis COM
        if ph.push_prob > 0.0:
            hit = (torch.rand(n, device=self.device) < ph.push_prob).unsqueeze(-1)
            xy = (torch.rand(n, 2, device=self.device) * 2.0 - 1.0) * ph.push_force
            force[:, 0, :2] = torch.where(hit, xy, torch.zeros_like(xy))
        if self.push_override is not None:
            force[:, 0, :] += self.push_override
        self.robot.permanent_wrench_composer.set_forces_and_torques(
            forces=force, torques=torch.zeros_like(force), positions=pos, is_global=True)

    def _apply_action(self):
        full = torch.zeros(self.num_envs, self.robot.num_joints, device=self.device)
        full[:, :2] = self.torque
        self.robot.set_joint_effort_target(full)

    def _sensors(self, quat_pre, gyro_y_pre, wheel_pre, vsite_pre, vsite_post):
        accel_w = (vsite_post - vsite_pre) / self.dt
        g = torch.tensor([0.0, 0.0, -GRAVITY], device=self.device)
        accel_b = quat_apply_inverse(quat_pre, accel_w - g)
        return gyro_y_pre, wheel_pre, accel_b

    def _filter_and_noise(self, gyro_y, wheel, accel_b, mask=None):
        ph = self.ph
        accel_pitch = -torch.atan2(accel_b[:, 0], accel_b[:, 2])
        self.pitch_f = ALPHA * (self.pitch_f + gyro_y * self.dt) + (1.0 - ALPHA) * accel_pitch
        obs = torch.stack([self.pitch_f, gyro_y, wheel[:, 0], wheel[:, 1]], dim=-1)
        if ph.obs_noise:
            sig = torch.tensor([0.01, 0.01, 0.1, 0.1], device=self.device)
            if self.cfg.enc_window > 0:      # the count quantization replaces the Gaussian wheel noise
                sig[2:] = 0.0
            obs = obs + torch.randn_like(obs) * sig
        return obs

    def _encoder_velocity(self):
        """Wheel velocity as the firmware computes it: whole encoder counts, difference over enc_window steps."""
        n_win = int(self.cfg.enc_window)
        counts = torch.floor(self.robot.data.joint_pos[:, :2] / ENC_TICK + self.enc_phase)
        self.enc_pos = (self.enc_pos + 1) % ENC_HIST
        self.enc_hist[:, self.enc_pos] = counts
        old = (self.enc_pos - n_win) % ENC_HIST
        return (counts - self.enc_hist[:, old]) * ENC_TICK / (n_win * self.dt)

    def _privileged(self, fwd_stale):
        d = self.robot.data
        origin = self.scene.env_origins
        pos = d.root_link_pos_w - origin
        yaw_rate = d.root_link_ang_vel_b[:, 2]
        mass = self.mass_scale
        vals = torch.stack([pos[:, 0] / 0.5, pos[:, 1] / 0.5, fwd_stale / 1.0, yaw_rate / 2.0,
                            (mass - 1.0) / 0.2, (self.fric_scale - 1.0) / 0.5, (self.gain - 1.0) / 0.4], dim=-1)
        return torch.clamp(vals, -5.0, 5.0)

    def _get_dones(self):
        quat, w_b, vsite, wheel = self._read_state()
        if self.stale_sensors:
            gyro_y, wheel_s, accel_b = self._sensors(self.c_quat, self.c_gyro_y, self.c_wheel, self.c_vsite, vsite)
        else:
            gyro_y, wheel_s, accel_b = self._sensors(quat, w_b[:, 1], wheel, self.c_vsite, vsite)
        if self.cfg.enc_window > 0:
            wheel_s = self._encoder_velocity()
        obs = self._filter_and_noise(gyro_y, wheel_s, accel_b)
        self.obs_actor = obs
        self.noisy_pitch = obs[:, 0]
        self.obs_priv = self._privileged(self.c_fwd)
        # cache the post-step state: it is what the next step's sensors will report
        self.c_quat, self.c_gyro_y, self.c_wheel, self.c_vsite = quat.clone(), w_b[:, 1].clone(), wheel.clone(), vsite.clone()
        self.c_fwd = self._forward_velocity()
        terminated = torch.abs(self.noisy_pitch) > TIP_RAD
        if self.no_reset:
            self.fallen |= terminated
            terminated = torch.zeros_like(terminated)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _get_rewards(self):
        ph = self.ph
        pos = self.robot.data.root_link_pos_w - self.scene.env_origins
        yaw_rate = self.robot.data.root_link_ang_vel_b[:, 2]
        action_pen = ph.action_coef * torch.sum(self.applied ** 2, dim=-1)
        r = (1.0 - ph.pitch_coef * self.noisy_pitch ** 2 - action_pen
             - ph.position_coef * (pos[:, 0] ** 2 + pos[:, 1] ** 2) - ph.yaw_coef * torch.abs(yaw_rate))
        cfg = self.cfg
        if cfg.action_rate_coef > 0.0:
            r = r - cfg.action_rate_coef * self.act_rate_sq
        if cfg.pitch_rate_coef > 0.0:
            r = r - cfg.pitch_rate_coef * torch.clamp(torch.abs(self.obs_actor[:, 1]) - cfg.pitch_rate_thr, min=0.0) ** 2
        self.ep_ret += r
        return r

    def _get_observations(self):
        out = {"policy": self.obs_actor.clone()}
        if self.cfg.privileged:
            out["privileged"] = self.obs_priv.clone()
        return out

    # ------------------------------------------------------------------ reset and domain randomization
    def _reset_idx(self, env_ids):
        if env_ids is None or len(env_ids) == 0:
            return
        ph, dev = self.ph, self.device
        k = len(env_ids)
        env_ids_t = env_ids if isinstance(env_ids, torch.Tensor) else torch.as_tensor(env_ids, device=dev)
        started = self.episode_length_buf[env_ids_t] > 0   # envs that actually ran an episode (not the very first reset)
        if started.any():
            self.stats["n"] += int(started.sum())
            self.stats["ret"] += float(self.ep_ret[env_ids_t][started].sum())
            self.stats["len"] += float(self.episode_length_buf[env_ids_t][started].sum())
            self.stats["falls"] += int(self.reset_terminated[env_ids_t][started].sum())
        self.ep_ret[env_ids_t] = 0.0
        super()._reset_idx(env_ids)
        # ---- domain randomization draws
        u = lambda lo_hi: torch.rand(k, device=dev) * (lo_hi[1] - lo_hi[0]) + lo_hi[0]
        if ph.mass_range != (1.0, 1.0):
            self.mass_scale[env_ids_t] = u(ph.mass_range)
        if ph.friction_range != (1.0, 1.0):
            self.fric_scale[env_ids_t] = u(ph.friction_range)
        if ph.gain_range != (1.0, 1.0):
            self.gain[env_ids_t] = u(ph.gain_range)
        if self.gain_override is not None:
            self.gain[env_ids_t] = self.gain_override[env_ids_t]
        if self.mass_override is not None:
            self.mass_scale[env_ids_t] = self.mass_override[env_ids_t]
        if ph.delay_max > 0:
            self.delay[env_ids_t] = torch.randint(0, ph.delay_max + 1, (k,), device=dev)
        else:
            self.delay[env_ids_t] = 0
        self.prev_action[env_ids_t] = 0.0
        self.act_filt[env_ids_t] = 0.0
        self.pol_prev[env_ids_t] = 0.0
        self.pol_have[env_ids_t] = False
        self.enc_hist[env_ids_t] = 0.0                       # counters start at 0 ...
        self.enc_phase[env_ids_t] = torch.rand(k, 2, device=dev)   # ... at an unknown position inside the count
        self._apply_physics_randomization(env_ids_t)
        # ---- state
        root = torch.zeros(k, 13, device=dev)
        root[:, :3] = self.scene.env_origins[env_ids_t]
        root[:, 2] += AXLE_Z
        root[:, 3] = 1.0
        root[:, 11] = (torch.rand(k, device=dev) * 2.0 - 1.0) * 0.5   # initial pitch-rate kick, body y
        if self.kick_override is not None:
            root[:, 11] = self.kick_override[env_ids_t] if torch.is_tensor(self.kick_override) else self.kick_override
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids_t)
        self.robot.write_root_link_velocity_to_sim(root[:, 7:], env_ids_t)   # velocity of the chassis frame origin (the axle), as MuJoCo qvel
        zeros = torch.zeros(k, self.robot.num_joints, device=dev)
        self.robot.write_joint_state_to_sim(zeros, zeros, None, env_ids_t)
        # ---- sensor cache and reset observation (MuJoCo: mj_forward then _get_obs, filter starts at 0)
        quat = root[:, 3:7]
        w_b = torch.zeros(k, 3, device=dev)
        w_b[:, 1] = root[:, 11]
        accel_b = torch.zeros(k, 3, device=dev)
        accel_b[:, 2] = GRAVITY
        self.pitch_f[env_ids_t] = 0.0
        saved = self.pitch_f
        # filter update restricted to the reset envs
        pf = ALPHA * (0.0 + w_b[:, 1] * self.dt) + (1.0 - ALPHA) * (-torch.atan2(accel_b[:, 0], accel_b[:, 2]))
        self.pitch_f[env_ids_t] = pf
        obs = torch.stack([pf, w_b[:, 1], torch.zeros(k, device=dev), torch.zeros(k, device=dev)], dim=-1)
        if ph.obs_noise:
            sig = torch.tensor([0.01, 0.01, 0.1, 0.1], device=dev)
            if self.cfg.enc_window > 0:
                sig[2:] = 0.0
            obs = obs + torch.randn_like(obs) * sig
        self.obs_actor[env_ids_t] = obs
        self.noisy_pitch[env_ids_t] = obs[:, 0]
        self.c_quat[env_ids_t] = quat
        self.c_gyro_y[env_ids_t] = w_b[:, 1]
        self.c_wheel[env_ids_t] = 0.0
        site_v = torch.zeros(k, 3, device=dev)
        # site velocity from the kick: omega x r, omega along world y
        r = torch.tensor(IMU_SITE, device=dev).repeat(k, 1)
        site_v = torch.cross(torch.stack([torch.zeros(k, device=dev), w_b[:, 1], torch.zeros(k, device=dev)], -1), r, dim=-1)
        self.c_vsite[env_ids_t] = site_v
        self.c_fwd[env_ids_t] = 0.0
        pos = self.scene.env_origins[env_ids_t] * 0.0
        priv = torch.stack([torch.zeros(k, device=dev), torch.zeros(k, device=dev), torch.zeros(k, device=dev),
                            torch.zeros(k, device=dev), (self.mass_scale[env_ids_t] - 1.0) / 0.2,
                            (self.fric_scale[env_ids_t] - 1.0) / 0.5, (self.gain[env_ids_t] - 1.0) / 0.4], dim=-1)
        self.obs_priv[env_ids_t] = torch.clamp(priv, -5.0, 5.0)

    def _apply_physics_randomization(self, env_ids):
        ph = self.ph
        view = self.robot.root_physx_view
        if ph.mass_range != (1.0, 1.0):
            masses = view.get_masses()
            if self.body_mass0 is None:
                self.body_mass0 = masses.to(self.device).clone()
            masses = masses.clone()
            ids = env_ids.cpu()
            masses[ids, 0] = self.body_mass0[env_ids, 0].cpu() * self.mass_scale[env_ids].cpu()
            view.set_masses(masses, ids)
        if ph.friction_range != (1.0, 1.0):
            mats = view.get_material_properties()
            ids = env_ids.cpu()
            w = (1.6 * self.fric_scale[env_ids] - 0.8).clamp(min=0.0).cpu()
            for s in self._wheel_shape_slice():
                mats[ids, s, 0] = w.unsqueeze(-1) if mats[ids, s, 0].dim() > 1 else w
                mats[ids, s, 1] = w.unsqueeze(-1) if mats[ids, s, 1].dim() > 1 else w
            view.set_material_properties(mats, ids)

    def _wheel_shape_slice(self):
        if self.wheel_shapes is None:
            view = self.robot.root_physx_view
            counts = []
            for link_path in view.link_paths[0]:
                counts.append(self.robot._physics_sim_view.create_rigid_body_view(link_path).max_shapes)
            starts = [sum(counts[:i]) for i in range(len(counts))]
            names = self.robot.body_names
            self.wheel_shapes = [slice(starts[i], starts[i] + counts[i]) for i, nme in enumerate(names)
                                 if nme.startswith("wheel")]
        return self.wheel_shapes
