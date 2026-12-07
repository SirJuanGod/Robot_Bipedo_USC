"""Entorno vectorizado del bípedo sobre MuJoCo Warp (GPU, o CPU para pruebas) con la interfaz VecEnv de rsl-rl.

Restricción sim2real: la política (actor) SOLO observa
  - IMU: giroscopio + acelerómetro (con ruido, historia corta),
  - cámara de profundidad frontal,
  - la acción inmediatamente anterior.
El crítico (solo existe en entrenamiento) sí usa estado privilegiado del simulador.

Currículo global (todas las etapas comparten la misma red):
  0 stand     — mantenerse de pie ante empujones crecientes
  1 walk      — caminar con marcha fluida
  2 run       — correr
  3 obstacles — caminar evitando obstáculos vistos por la cámara
"""
import math
import mujoco
import torch
import warp as wp
import mujoco_warp as mjw
from tensordict import TensorDict
from rsl_rl.env import VecEnv

wp.config.quiet = True  # silencia los logs de compilación de kernels

SCENE_XML = "model/scene.xml"

HEIGHT_OFFSET = 0.2340
SIM_DT        = 0.005
DECIMATION    = 4        # control a 50 Hz (dt = 0.02 s)

# Orden de acciones (igual al ActuatorManager de la versión Genesis)
JOINT_NAMES = ["BD", "HD", "HI", "BI", "HEAD",
               "CD", "LD", "KD", "FD",
               "CI", "LI", "KI", "FI"]
DEFAULT_POS = {
    "BD": 0.943, "HD": 0.0, "HI": 0.0, "BI": -0.943, "HEAD": 0.0,
    "CD": 0.0, "LD": -0.22, "KD": -0.236, "FD": -0.0157,
    "CI": 0.22, "LI": 0.157, "KI": 0.0, "FI": 0.0157,
}
MAX_FORCE = {
    "BD": 2.0, "HD": 2.0, "HI": 2.0, "BI": 2.0, "HEAD": 1.0,
    "CD": 3.0, "LD": 3.0, "KD": 3.0, "FD": 2.5,
    "CI": 3.0, "LI": 3.0, "KI": 3.0, "FI": 2.5,
}
ACTION_SCALE = 0.4

# Domain randomization: (valor, ruido uniforme ±), re-muestreado por entorno en cada reset
KP           = (20.0, 0.15)
KV           = (0.4, 0.15)
DAMPING      = (0.5, 0.25)
FRICTIONLOSS = (0.15, 0.1)
DEFAULT_POS_NOISE = 0.01

# Sensores de la política
IMU_HISTORY = 5
NOISE = {"gyro": 0.05, "acc": 0.1, "depth": 0.02}   # gyro rad/s, acc en g, depth normalizada
CAM_RES = (32, 24)        # (ancho, alto); debe coincidir con <camera resolution> en Bipedo.xml
CAM_MAX_RANGE = 2.0       # m; la profundidad se normaliza a [0, 1]

FEET   = ["leg_p1_i", "leg_p1_d"]                    # (L, R)
FOOT_SENSORS = ["foot_L_floor", "foot_R_floor"]
KNEE_SENSORS = ["kne_d_floor", "kne_i_floor", "ank_d_floor", "ank_i_floor"]
NUM_OBSTACLES = 12
OBSTACLE_RING = (0.5, 3.0)   # radio (m) donde se colocan obstáculos alrededor del robot
OBSTACLE_Z = 0.121
FOOT_CONTACT_N = 1.0

FALL_LIMIT_ANGLE_DEG = 45.0
TORSO_CONTACT_THRESHOLD = 1.0

# ── Currículo ────────────────────────────────────────────────────────────────
STAGES = [
    # target_vel: velocidad de avance deseada (marco del robot, +x); push: (inicial, máx) m/s de empujón
    {"name": "stand",     "target_vel": 0.0, "push": (0.05, 0.40), "obstacles": False, "air_time": 0.0,  "clearance": 0.0},
    {"name": "walk",      "target_vel": 0.3, "push": (0.25, 0.25), "obstacles": False, "air_time": 0.25, "clearance": 0.03},
    {"name": "run",       "target_vel": 0.6, "push": (0.25, 0.25), "obstacles": False, "air_time": 0.15, "clearance": 0.05},
    {"name": "obstacles", "target_vel": 0.3, "push": (0.20, 0.20), "obstacles": True,  "air_time": 0.25, "clearance": 0.03},
]
PUSH_INTERVAL_S      = (2.0, 4.0)
PUSH_INCREMENT       = 0.05
CURRICULUM_CHECK_STEPS = 250      # pasos de control entre evaluaciones (~5 s de sim)
MIN_STEPS_PER_STAGE  = 3000       # ~3 episodios completos antes de poder avanzar
PROMOTE_SURVIVAL     = 0.85       # fracción de episodios que terminan por timeout (no caída)
PROMOTE_TRACKING     = 0.6        # recompensa media (sin peso) de seguimiento de velocidad
EMA = 0.05


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rota v (...,3) del marco mundo al marco del cuerpo con cuaternión q (...,4) wxyz."""
    w, u = q[..., :1], q[..., 1:]
    return v * (2.0 * w * w - 1.0) - 2.0 * w * torch.cross(u, v, dim=-1) + 2.0 * u * (u * v).sum(-1, keepdim=True)


def _uniform(shape, center: float, noise: float, device) -> torch.Tensor:
    return center + (torch.rand(shape, device=device) * 2.0 - 1.0) * noise


class BipedGaitTrainingEnv(VecEnv):
    def __init__(self, num_envs: int = 1, device: str = "cuda:0", max_episode_length_s: float = 20.0, stage: int = 0):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dt = SIM_DT * DECIMATION
        self.max_episode_length_s = max_episode_length_s
        self.max_episode_length = math.ceil(max_episode_length_s / self.dt)
        self.num_actions = len(JOINT_NAMES)
        self.cfg = {"sim_dt": SIM_DT, "decimation": DECIMATION, "scene": SCENE_XML}
        self.step_count = 0
        N, dev = num_envs, self.device

        # ── Modelo MuJoCo (host) ─────────────────────────────────────────────
        mjm = mujoco.MjModel.from_xml_path(SCENE_XML)
        mjm.opt.timestep = SIM_DT
        self.mjm = mjm
        act_ids = [mjm.actuator(n).id for n in JOINT_NAMES]
        for n, a in zip(JOINT_NAMES, act_ids):
            mjm.actuator_forcelimited[a] = 1
            mjm.actuator_forcerange[a] = [-MAX_FORCE[n], MAX_FORCE[n]]
        idx = lambda xs: torch.tensor(xs, device=dev, dtype=torch.long)
        self._act_idx  = idx(act_ids)
        self._qpos_idx = idx([mjm.joint(n).qposadr[0] for n in JOINT_NAMES])
        self._dof_idx  = idx([mjm.joint(n).dofadr[0] for n in JOINT_NAMES])
        self._feet_idx = idx([mjm.body(n).id for n in FEET])
        self._root_body = mjm.body("cadera").id
        sens = lambda names, dim=3: idx([mjm.sensor(n).adr[0] + k for n in names for k in range(dim)])
        self._torso_sens = sens(["torso_floor"])
        self._foot_sens  = sens(FOOT_SENSORS)
        self._knee_sens  = sens(KNEE_SENSORS)
        self._gyro_sens  = sens(["imu_gyro"])
        self._acc_sens   = sens(["imu_acc"])
        self._hit_sens   = sens([f"hit_obs{k}" for k in range(NUM_OBSTACLES)], dim=1)
        self._cam_id = mjm.camera("depth_cam").id

        # ── Modelo/datos/cámara en dispositivo (MuJoCo Warp) ─────────────────
        self._wp_device = "cpu" if dev.type == "cpu" else f"cuda:{dev.index or 0}"
        W, H = CAM_RES
        wp.set_device(self._wp_device)  # mjw.reset_data/forward crean temporales en el dispositivo por defecto
        with wp.ScopedDevice(self._wp_device):
            self.mw = mjw.put_model(mjm, batch_sizes={
                f: N for f in ("actuator_gainprm", "actuator_biasprm", "dof_damping", "dof_frictionloss")})
            self.dw = mjw.make_data(mjm, nworld=N, nconmax=64, njmax=400)
            self.rc = mjw.create_render_context(mjm, nworld=N, cam_res=CAM_RES, render_rgb=False, render_depth=True,
                                                cam_active=["depth_cam"], use_textures=False, use_shadows=False,
                                                enabled_geom_groups=[0, 1])  # suelo + obstáculos; sin las mallas del propio robot (grupo 2)
            self._depth_wp = wp.zeros((N, H, W), dtype=wp.float32)
            self._reset_mask_wp = wp.zeros(N, dtype=wp.int32)
        t = wp.to_torch  # vistas zero-copy: escribir en ellas escribe en el simulador
        self._qpos, self._qvel, self._ctrl = t(self.dw.qpos), t(self.dw.qvel), t(self.dw.ctrl)
        self._xpos, self._cvel, self._subtree_com = t(self.dw.xpos), t(self.dw.cvel), t(self.dw.subtree_com)
        self._act_force, self._sensordata = t(self.dw.actuator_force), t(self.dw.sensordata)
        self._mocap_pos = t(self.dw.mocap_pos)
        self._gainprm, self._biasprm = t(self.mw.actuator_gainprm), t(self.mw.actuator_biasprm)
        self._dof_damping, self._dof_frictionloss = t(self.mw.dof_damping), t(self.mw.dof_frictionloss)
        self._depth = t(self._depth_wp)
        self._reset_mask = t(self._reset_mask_wp)
        self._graph = None

        # ── Buffers ──────────────────────────────────────────────────────────
        self._default_pos_nominal = torch.tensor([DEFAULT_POS[n] for n in JOINT_NAMES], device=dev)
        self.default_pos = self._default_pos_nominal.repeat(N, 1)
        self.actions = torch.zeros(N, self.num_actions, device=dev)
        self.prev_actions = torch.zeros_like(self.actions)
        self.prev_prev_actions = torch.zeros_like(self.actions)
        self.episode_length_buf = torch.zeros(N, dtype=torch.long, device=dev)
        self.feet_air_time = torch.zeros(N, 2, device=dev)
        self._push_timer = torch.zeros(N, dtype=torch.long, device=dev)
        self._imu_hist = torch.zeros(N, IMU_HISTORY, 6, device=dev)

        # Estado del currículo
        self.stage = stage
        self.push_max = STAGES[stage]["push"][0]
        self._stage_start_step = 0
        self._survival_ema = 0.0
        self._tracking_ema = 0.0

        self.reward_cfg = {
            # nombre: (peso, fn) — los objetivos dependen de la etapa actual
            "alive_bonus":       (1.0,  lambda: torch.ones(self.num_envs, device=self.device)),
            "upright_stability": (1.0,  lambda: torch.clamp(-self.proj_grav[:, 2], 0.0, 1.0)),
            "tracking_lin_vel":  (1.5,  lambda: torch.exp(-((self.base_lin_vel[:, 0] - self._s["target_vel"]) ** 2 + self.base_lin_vel[:, 1] ** 2) / 0.1)),
            "tracking_yaw":      (0.5,  lambda: torch.exp(-self.base_ang_vel[:, 2] ** 2 / 0.25)),
            "feet_air_time":     (1.0,  self._reward_feet_air_time),
            "foot_alternation":  (0.5,  self._reward_foot_alternation),
            "foot_clearance":    (0.5,  self._reward_foot_clearance),
            "base_height":       (-0.2, lambda: torch.clamp((self.base_pos[:, 2] - (HEIGHT_OFFSET - 0.02)) ** 2 / 0.05 ** 2, 0.0, 1.0)),
            "bad_contact_knee":  (-1.5, lambda: 1.0 - torch.exp(-torch.norm(self.knee_force, dim=-1).amax(-1) * 0.5)),
            "obstacle_hit":      (-2.0, lambda: (self.obstacle_hits > 0).any(-1).float()),
            "ang_vel_xy":        (-0.7, lambda: torch.clamp(torch.sum(self.base_ang_vel[:, :2] ** 2, -1) / 5.0 ** 2, 0.0, 1.0)),
            "lin_vel_z":         (-0.3, lambda: torch.clamp(self.base_lin_vel[:, 2] ** 2, 0.0, 1.0)),
            "action_rate":       (-0.5, lambda: torch.clamp(torch.sum((self.actions - self.prev_actions) ** 2, -1) / (self.num_actions * 2.0 ** 2), 0.0, 1.0)),
            "action_smoothness": (-0.3, lambda: torch.clamp(torch.sum((self.actions - 2 * self.prev_actions + self.prev_prev_actions) ** 2, -1) / (self.num_actions * 2.0 ** 2), 0.0, 1.0)),
            "dof_pos_deviation": (-0.4, lambda: torch.clamp(torch.sum((self.dof_pos - self.default_pos) ** 2, -1) / (self.num_actions * 0.5 ** 2), 0.0, 1.0)),
            "energy":            (-0.8, lambda: torch.clamp(torch.sum(self.actions ** 2, -1) / (self.num_actions * 1.5 ** 2), 0.0, 1.0)),
        }
        self._ep_sums = {k: torch.zeros(N, device=dev) for k in self.reward_cfg}       # ponderado
        self._ep_sums_raw = {k: torch.zeros(N, device=dev) for k in self.reward_cfg}   # sin peso (currículo)
        self.extras: dict = {"log": {}}

        # Compila kernels / captura el grafo CUDA desde una pose válida, luego deja todo en estado inicial
        all_ids = torch.arange(N, device=dev)
        self._reset_idx(all_ids)
        self._simulate()
        self._reset_idx(all_ids)
        self.obs = self._compute_obs()

    @property
    def _s(self) -> dict:
        return STAGES[self.stage]

    # ── Física y render ──────────────────────────────────────────────────────
    def _physics_and_camera(self):
        for _ in range(DECIMATION):
            mjw.step(self.mw, self.dw)
        self._render()

    def _render(self):
        mjw.refit_bvh(self.mw, self.dw, self.rc)
        mjw.render(self.mw, self.dw, self.rc)
        mjw.get_depth(self.rc, 0, CAM_MAX_RANGE, self._depth_wp)  # devuelve clamp(depth / CAM_MAX_RANGE, 0, 1)

    def _sync_in(self):
        if self.device.type == "cuda":  # shortcut: sincronización explícita torch→warp; usar streams compartidos si el perfil lo pide
            torch.cuda.current_stream(self.device).synchronize()

    def _sync_out(self):
        if self.device.type == "cuda":
            wp.synchronize_device(self._wp_device)

    def _simulate(self):
        self._sync_in()
        if self.device.type == "cuda":
            if self._graph is None:
                self._physics_and_camera()  # carga módulos antes de capturar
                wp.synchronize_device(self._wp_device)
                with wp.ScopedCapture(device=self._wp_device) as cap:
                    self._physics_and_camera()
                self._graph = cap.graph
            wp.capture_launch(self._graph)
        else:
            self._physics_and_camera()
        self._sync_out()

    def _refresh_state(self):
        q, qd = self._qpos, self._qvel
        self.base_pos  = q[:, 0:3]
        self.base_quat = q[:, 3:7]
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, qd[:, 0:3])  # qvel lineal de freejoint: marco mundo
        self.base_ang_vel = qd[:, 3:6]                                        # qvel angular de freejoint: marco cuerpo
        gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        self.proj_grav = quat_rotate_inverse(self.base_quat, gravity)
        self.dof_pos   = q[:, self._qpos_idx]
        self.dof_vel   = qd[:, self._dof_idx]
        self.dof_force = self._act_force[:, self._act_idx]
        self.foot_pos  = self._xpos[:, self._feet_idx]
        self.foot_vel  = self._link_lin_vel(self._feet_idx)
        sd = self._sensordata
        self.torso_force = sd[:, self._torso_sens]
        self.foot_force  = sd[:, self._foot_sens].view(self.num_envs, -1, 3)
        self.knee_force  = sd[:, self._knee_sens].view(self.num_envs, -1, 3)
        self.gyro = sd[:, self._gyro_sens]
        self.acc  = sd[:, self._acc_sens]
        self.obstacle_hits = sd[:, self._hit_sens]
        self.foot_contact = torch.norm(self.foot_force, dim=-1) > FOOT_CONTACT_N

    def _link_lin_vel(self, body_idx: torch.Tensor) -> torch.Tensor:
        """Velocidad lineal (mundo) del origen de cada cuerpo, a partir de cvel (rot:lin en subtree_com raíz)."""
        cvel = self._cvel[:, body_idx]
        offset = self._xpos[:, body_idx] - self._subtree_com[:, self._root_body].unsqueeze(1)
        return cvel[..., 3:] + torch.cross(cvel[..., :3], offset, dim=-1)

    # ── Recompensas de marcha (sin reloj: la política no lo observa) ─────────
    def _reward_feet_air_time(self) -> torch.Tensor:
        first_contact = (self.feet_air_time > 0) & self.foot_contact
        self.feet_air_time += self.dt
        rew = torch.sum((self.feet_air_time - self._s["air_time"]) * first_contact, dim=-1)
        self.feet_air_time *= ~self.foot_contact
        return rew * (self._s["target_vel"] > 0)

    def _reward_foot_alternation(self) -> torch.Tensor:
        """Un pie apoyado y el otro en el aire (evita saltar con ambos pies)."""
        p = torch.sigmoid(torch.norm(self.foot_force, dim=-1) / 5.0 - 1.0)
        alternation = p[:, 0] * (1.0 - p[:, 1]) + p[:, 1] * (1.0 - p[:, 0])
        return alternation * (self._s["target_vel"] > 0)

    def _reward_foot_clearance(self) -> torch.Tensor:
        """Pie en movimiento a la altura objetivo de la etapa."""
        v_xy = torch.norm(self.foot_vel[:, :, :2], dim=-1)
        err = torch.sum(v_xy * (self.foot_pos[:, :, 2] - self._s["clearance"]) ** 2, dim=-1)
        return torch.exp(-err / 0.002) * (self._s["target_vel"] > 0)

    # ── VecEnv ───────────────────────────────────────────────────────────────
    def get_observations(self) -> TensorDict:
        return self.obs

    def step(self, actions: torch.Tensor):
        self.prev_prev_actions[:] = self.prev_actions
        self.prev_actions[:] = self.actions
        self.actions[:] = actions
        self._ctrl[:, self._act_idx] = self.default_pos + actions * ACTION_SCALE
        self._simulate()
        self.episode_length_buf += 1
        self.step_count += 1
        self._refresh_state()

        # Recompensas (escaladas por dt, como en legged_gym)
        reward = torch.zeros(self.num_envs, device=self.device)
        for name, (w, fn) in self.reward_cfg.items():
            raw = fn()
            reward += w * raw * self.dt
            self._ep_sums[name] += w * raw * self.dt
            self._ep_sums_raw[name] += raw

        # Terminaciones
        time_out = self.episode_length_buf >= self.max_episode_length
        torso_contact = torch.norm(self.torso_force, dim=-1) > TORSO_CONTACT_THRESHOLD
        fall_over = self.proj_grav[:, 2] > -math.cos(math.radians(FALL_LIMIT_ANGLE_DEG))
        diverged = ~torch.isfinite(self._qpos).all(-1) | ~torch.isfinite(self._qvel).all(-1)
        dones = time_out | torso_contact | fall_over | diverged

        self.extras = {"time_outs": time_out, "log": {}}
        log = self.extras["log"]
        reset_ids = dones.nonzero(as_tuple=False).flatten()
        if len(reset_ids):
            for name in self.reward_cfg:
                log[f"Episode_Reward/{name}"] = self._ep_sums[name][reset_ids].mean().item() / self.max_episode_length_s
            for name, flag in (("timeout", time_out), ("body_contact", torso_contact), ("fall_over", fall_over), ("diverged", diverged)):
                log[f"Episode_Termination/{name}"] = flag.sum().item()
            survival = time_out[reset_ids].float().mean().item()
            ep_len = self.episode_length_buf[reset_ids].clamp(min=1)
            tracking = (self._ep_sums_raw["tracking_lin_vel"][reset_ids] / ep_len).mean().item()
            self._survival_ema += EMA * (survival - self._survival_ema)
            self._tracking_ema += EMA * (tracking - self._tracking_ema)
            self._reset_idx(reset_ids)
            self._sync_in()
            self._render()  # la cámara de los entornos reiniciados debe ver su nuevo estado
            self._sync_out()
        self._apply_pushes()
        if self.step_count % CURRICULUM_CHECK_STEPS == 0:
            self._update_curriculum()
        log.update({"Curriculum/stage": self.stage, "Curriculum/push_max": self.push_max,
                    "Curriculum/survival_ema": self._survival_ema, "Curriculum/tracking_ema": self._tracking_ema})

        self.obs = self._compute_obs(reset_ids)
        return self.obs, torch.nan_to_num(reward), dones.long(), self.extras

    def _apply_pushes(self):
        """Empujón: cambio brusco de velocidad horizontal del torso (como en legged_gym)."""
        self._push_timer -= 1
        ids = (self._push_timer <= 0).nonzero(as_tuple=False).flatten()
        if len(ids) == 0:
            return
        self._qvel[ids, 0:2] += _uniform((len(ids), 2), 0.0, self.push_max, self.device)
        self._reset_push_timer(ids)

    def _reset_push_timer(self, ids: torch.Tensor):
        lo, hi = (round(s / self.dt) for s in PUSH_INTERVAL_S)
        self._push_timer[ids] = torch.randint(lo, hi + 1, (len(ids),), device=self.device)

    def _update_curriculum(self):
        if self.step_count - self._stage_start_step < MIN_STEPS_PER_STAGE:
            return
        s = self._s
        if self._survival_ema < PROMOTE_SURVIVAL:
            return
        if self.push_max < s["push"][1]:                      # primero endurecer los empujones de la etapa
            self.push_max = round(min(self.push_max + PUSH_INCREMENT, s["push"][1]), 3)
            self._survival_ema = 0.0  # debe volver a demostrar que aguanta el nuevo empujón
            print(f"📈 Currículo [{s['name']}]: empujón máx = {self.push_max:.2f} m/s")
            return
        moving_ok = s["target_vel"] == 0 or self._tracking_ema >= PROMOTE_TRACKING
        if moving_ok and self.stage < len(STAGES) - 1:
            self.set_stage(self.stage + 1)

    def set_stage(self, stage: int):
        self.stage = stage
        self.push_max = STAGES[stage]["push"][0]
        self._stage_start_step = self.step_count
        self._survival_ema = self._tracking_ema = 0.0
        print(f"🎓 Currículo: etapa {stage} '{self._s['name']}' (v objetivo {self._s['target_vel']} m/s)")
        # Los obstáculos se activan/desactivan al próximo reset de cada entorno

    def _reset_idx(self, env_ids: torch.Tensor):
        n, dev = len(env_ids), self.device
        self._reset_mask.zero_()
        self._reset_mask[env_ids] = 1
        self._sync_in()
        mjw.reset_data(self.mw, self.dw, reset=self._reset_mask_wp)
        self._sync_out()

        yaw = torch.rand(n, device=dev) * 2 * math.pi
        self.default_pos[env_ids] = self._default_pos_nominal + _uniform((n, self.num_actions), 0.0, DEFAULT_POS_NOISE, dev)
        self._qpos[env_ids, 0:2] = 0.0
        self._qpos[env_ids, 2] = HEIGHT_OFFSET
        self._qpos[env_ids, 3:7] = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], -1)
        self._qpos[env_ids.unsqueeze(1), self._qpos_idx] = self.default_pos[env_ids]
        self._qvel[env_ids] = 0.0
        self._ctrl[env_ids.unsqueeze(1), self._act_idx] = self.default_pos[env_ids]

        # Obstáculos: anillo alrededor del robot en la etapa de obstáculos; lejos (y=100+k) en las demás
        k = torch.arange(NUM_OBSTACLES, device=dev, dtype=torch.float)
        if self._s["obstacles"]:
            r = torch.empty(n, NUM_OBSTACLES, device=dev).uniform_(*OBSTACLE_RING)
            th = torch.rand(n, NUM_OBSTACLES, device=dev) * 2 * math.pi
            pos = torch.stack([r * torch.cos(th), r * torch.sin(th), torch.full_like(r, OBSTACLE_Z)], -1)
        else:
            pos = torch.stack([torch.zeros_like(k), 100.0 + k, torch.full_like(k, OBSTACLE_Z)], -1).expand(n, -1, -1)
        self._mocap_pos[env_ids] = pos

        # Domain randomization de actuadores/articulaciones
        shape = (n, self.num_actions)
        kp, kv = _uniform(shape, *KP, dev), _uniform(shape, *KV, dev)
        a = (env_ids.unsqueeze(1), self._act_idx)
        self._gainprm[a + (0,)] = kp
        self._biasprm[a + (1,)] = -kp
        self._biasprm[a + (2,)] = -kv
        d = (env_ids.unsqueeze(1), self._dof_idx)
        self._dof_damping[d] = _uniform(shape, *DAMPING, dev).clamp(min=0.0)
        self._dof_frictionloss[d] = _uniform(shape, *FRICTIONLOSS, dev).clamp(min=0.0)

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.prev_prev_actions[env_ids] = 0.0
        self.feet_air_time[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self._reset_push_timer(env_ids)
        for name in self.reward_cfg:
            self._ep_sums[name][env_ids] = 0.0
            self._ep_sums_raw[name][env_ids] = 0.0

        self._sync_in()
        mjw.forward(self.mw, self.dw)  # recalcula cinemática/sensores de los entornos reiniciados
        self._sync_out()
        self._refresh_state()
        self._imu_hist[env_ids] = self._imu_frame()[env_ids].unsqueeze(1)  # historia llena con el frame actual

    # ── Observaciones ────────────────────────────────────────────────────────
    def _imu_frame(self) -> torch.Tensor:
        gyro = self.gyro + torch.randn_like(self.gyro) * NOISE["gyro"]
        acc = self.acc / 9.81 + torch.randn_like(self.acc) * NOISE["acc"]
        return torch.nan_to_num(torch.cat([gyro, acc], dim=-1))

    def _compute_obs(self, reset_ids: torch.Tensor | None = None) -> TensorDict:
        N = self.num_envs
        frame = self._imu_frame()
        self._imu_hist = torch.cat([self._imu_hist[:, 1:], frame.unsqueeze(1)], dim=1)
        if reset_ids is not None and len(reset_ids):
            self._imu_hist[reset_ids] = frame[reset_ids].unsqueeze(1)

        # Actor: SOLO IMU + última acción (1D) y cámara de profundidad (2D)
        policy = torch.cat([self._imu_hist.reshape(N, -1), self.actions], dim=-1)
        depth = torch.where(self._depth > 0, self._depth, 1.0)  # 0 = rayo sin impacto (cielo) → distancia máxima
        depth = (depth + torch.randn_like(depth) * NOISE["depth"]).clamp(0.0, 1.0).unsqueeze(1)  # (N, 1, H, W)

        # Crítico privilegiado (solo entrenamiento)
        rel_obs = self._mocap_pos[:, :, :2] - self.base_pos[:, None, :2]
        rel_obs = torch.cat([rel_obs, torch.zeros_like(rel_obs[..., :1])], -1)
        rel_obs = quat_rotate_inverse(self.base_quat[:, None].expand(-1, NUM_OBSTACLES, -1), rel_obs)[..., :2].clamp(-3.0, 3.0)
        stage = torch.zeros(N, len(STAGES), device=self.device)
        stage[:, self.stage] = 1.0
        critic = torch.cat([
            self.base_lin_vel, self.base_ang_vel, self.proj_grav, self.base_pos[:, 2:3],
            self.dof_pos, self.dof_vel, self.dof_force * 0.1,
            (self.foot_pos - self.base_pos[:, None]).reshape(N, -1), self.foot_vel.reshape(N, -1),
            self.foot_force.reshape(N, -1), self.knee_force.reshape(N, -1), self.feet_air_time,
            rel_obs.reshape(N, -1), stage, torch.full((N, 1), self._s["target_vel"], device=self.device),
            self.actions,
        ], dim=-1)
        return TensorDict({"policy": torch.nan_to_num(policy), "depth": depth, "critic": torch.nan_to_num(critic)},
                          batch_size=[N], device=self.device)

    def close(self):
        pass


if __name__ == "__main__":
    # Autoverificación: de pie con acción cero, cámara viendo el suelo y luego obstáculos.
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_default_device(dev)  # los tensores de la prueba en el mismo dispositivo que el entorno
    env = BipedGaitTrainingEnv(num_envs=4, device=dev)
    for _ in range(25):
        obs, rew, dones, extras = env.step(torch.zeros(4, env.num_actions))
    assert torch.isfinite(rew).all()
    assert obs["policy"].shape == (4, 6 * IMU_HISTORY + env.num_actions), obs["policy"].shape
    assert obs["depth"].shape == (4, 1, CAM_RES[1], CAM_RES[0])
    print("stand ok | altura:", [round(z, 3) for z in env.base_pos[:, 2].tolist()], "| acc/g:", (env.acc[0] / 9.81).tolist(),
          "| depth (suelo, centro):", round(env._depth[0, CAM_RES[1] // 2, CAM_RES[0] // 2].item(), 3))
    env.set_stage(3)
    env._reset_idx(torch.arange(4))
    env._render()
    # un obstáculo justo delante (en la dirección +x del robot) debe acercar la profundidad
    fwd = quat_rotate_inverse(env.base_quat * torch.tensor([1.0, -1, -1, -1]), torch.tensor([[0.3, 0, 0]]).expand(4, 3))
    env._mocap_pos[:, 0, :2] = fwd[:, :2]
    from mujoco_warp import forward
    forward(env.mw, env.dw); env._render()
    seen = torch.where(env._depth > 0, env._depth, 1.0).amin(dim=(1, 2))  # 0 crudo = cielo
    print("obstáculo a 0.3 m delante → depth min (normalizada):", [round(x, 3) for x in seen.tolist()])
    assert (seen < 0.2).all(), "la cámara no ve el obstáculo"

    # Currículo: con supervivencia alta, primero sube el empujón hasta el máximo y luego cambia de etapa
    env.set_stage(0)
    env.step_count += MIN_STEPS_PER_STAGE
    for _ in range(20):
        env._survival_ema = 1.0
        env._update_curriculum()
    assert env.stage == 1 and env.push_max == STAGES[1]["push"][0], (env.stage, env.push_max)
    env._survival_ema, env._tracking_ema = 1.0, 0.0
    env.step_count += MIN_STEPS_PER_STAGE
    env._update_curriculum()
    assert env.stage == 1, "no debe avanzar sin seguir la velocidad objetivo"
    print("currículo ok")
