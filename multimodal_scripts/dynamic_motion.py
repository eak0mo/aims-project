"""Multimodal copy of oscbf/examples/dynamic_motion.py (sinusoidal trajectory only).

Captures clean PNG camera view(s) from PyBullet (without modifying visualization.py),
passes them with the sinusoidal prompt to generate_barrier_multimodal(), and then
runs the torque or velocity OSCBF simulation using the generated barriers.
"""

import argparse
import os
import sys

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pybullet
from cbfpy import CBF
from jax.typing import ArrayLike

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from barriertransformer import metrics as met
from barriertransformer import visualization as vis
from barriertransformer.barrier_generate import create_prompt
from barriertransformer.multimodal_prompt import (
    DEFAULT_VIEW_LABELS,
    append_visual_context,
    generate_barrier_multimodal,
)
from oscbf.core.controllers import (
    PoseTaskTorqueController,
    PoseTaskVelocityController,
)
from oscbf.core.manipulation_env import FrankaTorqueControlEnv, FrankaVelocityControlEnv
from oscbf.core.manipulator import Manipulator, load_panda
from oscbf.core.oscbf_configs import OSCBFTorqueConfig, OSCBFVelocityConfig
from oscbf.utils.trajectory import SinusoidalTaskTrajectory

DATA_DIR = "multimodal/results"
IMAGE_PROMPT_DIR = "multimodal/image"
MODEL_NAME = "gemma4:e2b"
MAX_IMAGES = 1  # Set to 1 to force single-image fallback
SHOW_IMAGES = True
SAVE_DATA = False
RECORD_VIDEO = False

name_date = "dynamic_motion_mm_gemma4_e2b"
exp_title = "Dynamic_Motion_Multimodal_gemma4_e2b"
prompt_vers = "mm_v1"


def start_preview_env(
    traj,
    target_pos,
    timestep: float,
    bg_color=(1, 1, 1),
    warmup_steps: int = 2,
):
    """Start a clean PyBullet env (no barrier cuboid) and sync the target onto traj(0)."""
    env = FrankaTorqueControlEnv(
        xyz_min=None,
        xyz_max=None,
        target_pos=target_pos,
        traj=traj,
        real_time=False,
        bg_color=bg_color,
        load_floor=False,
        timestep=timestep,
    )
    # get_desired_ee_state() moves the red target sphere to traj.position(env.t)
    env.get_desired_ee_state()
    for _ in range(warmup_steps):
        env.step()
        env.get_desired_ee_state()
    env.t = 0.0
    return env


def capture_and_plot_views(
    env,
    output_dir: str,
    prefix: str,
    show_plots: bool = False,
    save_image: bool = True,
    file_format: str = "png",
    sync_target: bool = False,
) -> list[str]:
    """Capture all 4 camera views and return uniform output paths."""
    if sync_target:
        env.get_desired_ee_state()

    cameras, pixel_width, pixel_height = vis.get_camera_matrices()
    images = []
    for view, proj in cameras:
        _, _, rgb, _, _ = env.client.getCameraImage(
            width=pixel_width,
            height=pixel_height,
            viewMatrix=view,
            projectionMatrix=proj,
            renderer=pybullet.ER_BULLET_HARDWARE_OPENGL,
        )
        images.append(rgb)

    ext = file_format.lstrip(".").lower()
    if ext not in {"png", "pdf"}:
        raise ValueError(
            f"Unsupported file_format: {file_format!r}. Use 'png' or 'pdf'."
        )

    clean_dir = os.path.normpath(output_dir)
    base_path = os.path.join(clean_dir, prefix)

    if ext == "png":
        saved_paths = []
        if save_image:
            os.makedirs(clean_dir, exist_ok=True)
            for idx, rgb in enumerate(images, start=1):
                np_img = np.reshape(rgb, (pixel_height, pixel_width, 4))
                native_path = os.path.join(clean_dir, f"{prefix}_cam{idx}.png")
                plt.imsave(native_path, np_img)
                saved_paths.append(native_path.replace("\\", "/"))
        if show_plots:
            vis.plot_views(
                images,
                pixel_width,
                pixel_height,
                show_plots=True,
                name=base_path,
                save_image=False,
            )
        return saved_paths

    vis.plot_views(
        images,
        pixel_width,
        pixel_height,
        show_plots=show_plots,
        name=base_path,
        save_image=save_image,
    )
    if save_image:
        return [
            os.path.join(clean_dir, f"{prefix}_{idx}.pdf").replace("\\", "/")
            for idx in range(1, len(images) + 1)
        ]
    return []


@jax.tree_util.register_static
class EESafeSetTorqueConfig(OSCBFTorqueConfig):
    def __init__(
        self,
        robot: Manipulator,
        pos_min: ArrayLike,
        pos_max: ArrayLike,
        compensate_centrifugal_coriolis: bool,
    ):
        self.pos_min = np.asarray(pos_min)
        self.pos_max = np.asarray(pos_max)
        self.singularity_tol = 1e-3
        self.q_min = robot.joint_lower_limits
        self.q_max = robot.joint_upper_limits
        super().__init__(
            robot, compensate_centrifugal_coriolis=compensate_centrifugal_coriolis
        )

    def h_2(self, z, **kwargs):
        q = z[: self.num_joints]
        ee_pos = self.robot.ee_position(q)
        h_ee_safe_set = jnp.concatenate([self.pos_max - ee_pos, ee_pos - self.pos_min])

        sigmas = jax.lax.linalg.svd(self.robot.ee_jacobian(q), compute_uv=False)
        h_singularity = jnp.array([jnp.prod(sigmas) - self.singularity_tol])

        return jnp.concatenate([h_ee_safe_set, h_singularity])

    def alpha(self, h):
        return 10.0 * h

    def alpha_2(self, h_2):
        return 10.0 * h_2


@jax.tree_util.register_static
class EESafeSetVelocityConfig(OSCBFVelocityConfig):
    def __init__(self, robot: Manipulator, pos_min: ArrayLike, pos_max: ArrayLike):
        self.pos_min = np.asarray(pos_min)
        self.pos_max = np.asarray(pos_max)
        super().__init__(robot)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]
        ee_pos = self.robot.ee_position(q)
        return jnp.concatenate([self.pos_max - ee_pos, ee_pos - self.pos_min])

    def alpha(self, h):
        return 10.0 * h

    def alpha_2(self, h_2):
        return 10.0 * h_2


def compute_torque_control(
    robot: Manipulator,
    osc_controller: PoseTaskTorqueController,
    cbf: CBF,
    compensate_centrifugal_coriolis: bool,
    z: ArrayLike,
    z_ee_des: ArrayLike,
):
    q = z[: robot.num_joints]
    qdot = z[robot.num_joints :]
    M, M_inv, g, c, J, ee_tmat = robot.torque_control_matrices(q, qdot)

    if not compensate_centrifugal_coriolis:
        c = jnp.zeros(robot.num_joints)

    nullspace_posture_goal = jnp.array(
        [
            0.0,
            -jnp.pi / 6,
            0.0,
            -3 * jnp.pi / 4,
            0.0,
            5 * jnp.pi / 9,
            0.0,
        ]
    )

    u_nom = osc_controller(
        q,
        qdot,
        pos=ee_tmat[:3, 3],
        rot=ee_tmat[:3, :3],
        des_pos=z_ee_des[:3],
        des_rot=jnp.reshape(z_ee_des[3:12], (3, 3)),
        des_vel=z_ee_des[12:15],
        des_omega=z_ee_des[15:18],
        des_accel=jnp.zeros(3),
        des_alpha=jnp.zeros(3),
        des_q=nullspace_posture_goal,
        des_qdot=jnp.zeros(robot.num_joints),
        J=J,
        M=M,
        M_inv=M_inv,
        g=g,
        c=c,
    )
    return cbf.safety_filter(z, u_nom), u_nom


def compute_velocity_control(
    robot: Manipulator,
    osc_controller: PoseTaskVelocityController,
    cbf: CBF,
    z: ArrayLike,
    z_ee_des: ArrayLike,
):
    q = z[: robot.num_joints]
    M_inv, J, ee_tmat = robot.dynamically_consistent_velocity_control_matrices(q)
    pos = ee_tmat[:3, 3]
    rot = ee_tmat[:3, :3]
    des_pos = z_ee_des[:3]
    des_rot = jnp.reshape(z_ee_des[3:12], (3, 3))
    des_vel = z_ee_des[12:15]
    des_omega = z_ee_des[15:18]
    des_q = jnp.array(
        [
            0.0,
            -jnp.pi / 6,
            0.0,
            -3 * jnp.pi / 4,
            0.0,
            5 * jnp.pi / 9,
            0.0,
        ]
    )
    u_nom = osc_controller(
        q, pos, rot, des_pos, des_rot, des_vel, des_omega, des_q, J, M_inv
    )
    return cbf.safety_filter(q, u_nom)


def main(control_method="torque", model_name=MODEL_NAME, max_images=MAX_IMAGES):
    assert control_method in ["torque", "velocity"]

    robot = load_panda()

    ee_init_pos = (0.240, -0.000, 0.429)
    amplitude = (0, 0.14, 0)
    frequency = (0, 0.59, 0)
    sinusoid_init_pos = (0.37, 0.49, 0.45)

    traj = SinusoidalTaskTrajectory(
        init_pos=sinusoid_init_pos,
        init_rot=np.array(
            [
                [1, 0, 0],
                [0, -1, 0],
                [0, 0, -1],
            ]
        ),
        amplitude=amplitude,
        angular_freq=frequency,
        phase=(0, 0, 0),
    )

    timestep = 1 / 1000
    bg_color = (1, 1, 1)

    # 1. Start clean preview env, sync red target onto traj(0), and save 4 directional PNGs
    preview_env = start_preview_env(
        traj=traj,
        target_pos=sinusoid_init_pos,
        timestep=timestep,
        bg_color=bg_color,
        warmup_steps=2,
    )
    image_paths = capture_and_plot_views(
        preview_env,
        output_dir=IMAGE_PROMPT_DIR,
        prefix=f"{name_date}_init",
        show_plots=False,
        save_image=True,
        file_format="png",
        sync_target=True,
    )
    preview_env.client.disconnect()

    # 2. Build prompt (reusing create_prompt + visual context) and query VLM
    selected_paths = image_paths[:max_images] if max_images is not None else image_paths
    view_labels = DEFAULT_VIEW_LABELS[: len(selected_paths)]
    base_prompt = create_prompt(ee_init_pos, sinusoid_init_pos, amplitude, frequency)
    mm_prompt = append_visual_context(
        base_prompt,
        view_labels=view_labels,
        has_existing_barrier=False,
    )

    print(image_paths)

    print(
        f"Generating multimodal barrier from {model_name} using {len(selected_paths)} image(s)..."
    )
    pos_min, pos_max, wb_min, wb_max = generate_barrier_multimodal(
        user_prompt=mm_prompt,
        image_paths=selected_paths,
        model_name=model_name,
        max_images=max_images,
    )
    print("Barriers Generated: ee:", pos_min, pos_max)
    print("Barriers Generated: whole body:", wb_min, wb_max)

    # 3. Run simulation with generated barriers
    compensate_centrifugal_coriolis = False

    torque_config = EESafeSetTorqueConfig(
        robot,
        pos_min,
        pos_max,
        compensate_centrifugal_coriolis=compensate_centrifugal_coriolis,
    )
    torque_cbf = CBF.from_config(torque_config)
    velocity_config = EESafeSetVelocityConfig(robot, pos_min, pos_max)
    velocity_cbf = CBF.from_config(velocity_config)

    if control_method == "torque":
        env = FrankaTorqueControlEnv(
            torque_config.pos_min,
            torque_config.pos_max,
            traj=traj,
            real_time=True,
            bg_color=bg_color,
            load_floor=False,
            timestep=timestep,
        )
    else:
        env = FrankaVelocityControlEnv(
            velocity_config.pos_min,
            velocity_config.pos_max,
            traj=traj,
            real_time=True,
            bg_color=bg_color,
            load_floor=False,
            timestep=timestep,
        )

    env.client.resetDebugVisualizerCamera(
        cameraDistance=1.00,
        cameraYaw=12,
        cameraPitch=-2.6,
        cameraTargetPosition=(0.44, 0.16, 0.28),
    )

    kp_pos = 50.0
    kp_rot = 20.0
    kd_pos = 20.0
    kd_rot = 10.0
    kp_joint = 10.0
    kd_joint = 5.0
    osc_torque_controller = PoseTaskTorqueController(
        n_joints=robot.num_joints,
        kp_task=np.concatenate([kp_pos * np.ones(3), kp_rot * np.ones(3)]),
        kd_task=np.concatenate([kd_pos * np.ones(3), kd_rot * np.ones(3)]),
        kp_joint=kp_joint,
        kd_joint=kd_joint,
        tau_min=None,
        tau_max=None,
    )
    osc_velocity_controller = PoseTaskVelocityController(
        n_joints=robot.num_joints,
        kp_task=np.array([kp_pos, kp_pos, kp_pos, kp_rot, kp_rot, kp_rot]),
        kp_joint=kp_joint,
        qdot_min=None,
        qdot_max=None,
    )

    @jax.jit
    def compute_torque_control_jit(z, z_ee_des):
        return compute_torque_control(
            robot,
            osc_torque_controller,
            torque_cbf,
            compensate_centrifugal_coriolis,
            z,
            z_ee_des,
        )

    @jax.jit
    def compute_velocity_control_jit(z, z_ee_des):
        return compute_velocity_control(
            robot, osc_velocity_controller, velocity_cbf, z, z_ee_des
        )

    if control_method == "torque":
        compute_control = compute_torque_control_jit
    else:
        compute_control = compute_velocity_control_jit

    if RECORD_VIDEO:
        os.makedirs(DATA_DIR, exist_ok=True)
        env.client.startStateLogging(
            env.client.STATE_LOGGING_VIDEO_MP4, f"{DATA_DIR}/{name_date}.mp4"
        )

    duration = 11.0
    num_timestep = int(duration / timestep)

    q_hist = []
    q_des_hist = []
    u_safe_hist = []
    u_unsafe_hist = []
    h_hist = []

    for i in range(num_timestep):
        q_qdot = env.get_joint_state()
        z_zdot_ee_des = env.get_desired_ee_state()
        tau, u_unsafe = compute_control(q_qdot, z_zdot_ee_des)
        env.apply_control(tau)
        env.step()

        q_hist.append(q_qdot)
        q_des_hist.append(z_zdot_ee_des)
        u_safe_hist.append(tau)
        u_unsafe_hist.append(u_unsafe)

        if control_method == "torque":
            h_val = torque_cbf.h_2(z_zdot_ee_des)
            h_hist.append(h_val)

        if i == 1:
            capture_and_plot_views(
                env,
                output_dir=DATA_DIR,
                prefix=name_date,
                show_plots=SHOW_IMAGES,
                save_image=SAVE_DATA,
                file_format="pdf",
                sync_target=False,
            )

    if control_method == "torque":
        print(h_val)

    ts = duration * np.arange(num_timestep)
    vis.plot_link_simulations(
        np.array(q_hist),
        np.array(q_des_hist),
        np.array(u_safe_hist),
        ts,
        show_plots=SHOW_IMAGES,
        save_image=SAVE_DATA,
        name=f"{DATA_DIR}/{name_date}_links",
    )

    q_pos = jnp.array(q_hist)[:, : robot.num_joints]
    p_actual = jnp.array(jax.vmap(robot.ee_position)(q_pos))
    p_target = jnp.array(q_des_hist)[:, :3]

    wb_spheres_data = jnp.array(jax.vmap(robot.link_collision_data)(q_pos))
    joint_spheres = wb_spheres_data[:, :, :3]
    joint_sphere_radii = np.array(wb_spheres_data[0, :, 3])

    sim_data = met.SimulationData(
        dt=timestep,
        time=ts,
        q_traj=q_pos,
        u_actual=jnp.array(u_safe_hist),
        u_nominal=jnp.array(u_unsafe_hist),
        p_actual=p_actual,
        p_target=p_target,
        pos_min=pos_min,
        pos_max=pos_max,
        wb_min=wb_min,
        wb_max=wb_max,
        h_val=jnp.array(h_hist),
        joint_spheres=joint_spheres,
        joint_sphere_radii=joint_sphere_radii,
        collision_spheres=None,
        collision_sphere_radii=None,
        experiment_title=exp_title,
        prompt_version=prompt_vers,
    )

    if SAVE_DATA:
        met.generate_report(sim_data, output_dir=DATA_DIR)
        met.save_barriers_to_csv(sim_data, output_dir=DATA_DIR)

    mean_tau = met.compute_mean_abs_torque(sim_data.u_actual)
    vis.plot_per_joint_torque(
        mean_tau,
        show_plots=SHOW_IMAGES,
        save_image=SAVE_DATA,
        name=f"{DATA_DIR}/{name_date}_jtorque",
    )
    vis.plot_barrier_evolution(
        time=ts,
        h_val=sim_data.h_val,
        u_safe=sim_data.u_actual,
        u_unsafe=sim_data.u_nominal,
        show_plots=SHOW_IMAGES,
        save_image=SAVE_DATA,
        name=f"{DATA_DIR}/{name_date}_hevolve",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run multimodal dynamic motion OSCBF experiment (sinusoidal trajectory)."
    )
    parser.add_argument(
        "--control_method",
        type=str,
        choices=["torque", "velocity"],
        default="torque",
        help="Control method to use (default: torque)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        help=f"Ollama multimodal model name (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=MAX_IMAGES,
        help="Limit number of PNG images passed to the model (e.g., 1 for single-image fallback).",
    )
    args = parser.parse_args()
    main(
        control_method=args.control_method,
        model_name=args.model,
        max_images=args.max_images,
    )
