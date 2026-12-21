"""Multimodal copy of oscbf/examples/multiple_safety_conditions.py (sinusoidal trajectory only).

Captures clean PNG camera view(s) from PyBullet (without modifying visualization.py),
passes them with the collision-aware sinusoidal prompt to generate_barrier_multimodal(),
and then runs the CombinedConfig torque OSCBF simulation using the generated barriers.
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

from barriertransformer import barrier_generate as barrier
from barriertransformer import metrics as met
from barriertransformer import visualization as vis
from barriertransformer.multimodal_prompt import (
    DEFAULT_VIEW_LABELS,
    append_visual_context,
    generate_barrier_multimodal,
)
from oscbf.core.controllers import PoseTaskTorqueController
from oscbf.core.manipulation_env import FrankaTorqueControlEnv
from oscbf.core.manipulator import Manipulator, load_panda
from oscbf.core.oscbf_configs import OSCBFTorqueConfig
from oscbf.utils.trajectory import SinusoidalTaskTrajectory

DATA_DIR = "results/im/mulsafe"
MODEL_NAME = "gemma4:e2b"
MAX_IMAGES = None  # Set to 1 to force single-image fallback
RECORD_VIDEO = False
SAVE_DATA = True
SHOW_IMAGES = False

name_date = "mult_saf_mm_gemma4_e2b"
exp_title = "Multiple_Safety_Conditions_Multimodal_gemma4_e2b"
prompt_ver = "mm_v1"


def capture_scene_pngs(client, output_dir: str, prefix: str) -> list[str]:
    """Render PyBullet camera views directly to PNG files without editing visualization.py."""
    os.makedirs(output_dir, exist_ok=True)
    cameras, pixel_width, pixel_height = vis.get_camera_matrices()
    saved_paths = []
    for idx, (view, proj) in enumerate(cameras, start=1):
        _, _, rgb, _, _ = client.getCameraImage(
            width=pixel_width,
            height=pixel_height,
            viewMatrix=view,
            projectionMatrix=proj,
            renderer=pybullet.ER_BULLET_HARDWARE_OPENGL,
        )
        np_img = np.reshape(rgb, (pixel_height, pixel_width, 4))
        out_path = os.path.join(output_dir, f"{prefix}_cam{idx}.png")
        plt.imsave(out_path, np_img)
        saved_paths.append(out_path)
    return saved_paths


@jax.tree_util.register_static
class CombinedConfig(OSCBFTorqueConfig):
    def __init__(
        self,
        robot: Manipulator,
        pos_min: ArrayLike,
        pos_max: ArrayLike,
        collision_positions: ArrayLike,
        collision_radii: ArrayLike,
        whole_body_pos_min: ArrayLike,
        whole_body_pos_max: ArrayLike,
    ):
        self.pos_min = np.asarray(pos_min)
        self.pos_max = np.asarray(pos_max)
        self.q_min = robot.joint_lower_limits
        self.q_max = robot.joint_upper_limits
        self.singularity_tol = 1e-3
        self.collision_positions = np.atleast_2d(collision_positions)
        self.collision_radii = np.ravel(collision_radii)
        assert len(collision_positions) == len(collision_radii)
        self.num_collision_bodies = len(collision_positions)
        self.whole_body_pos_min = np.asarray(whole_body_pos_min)
        self.whole_body_pos_max = np.asarray(whole_body_pos_max)
        super().__init__(robot)

    def h_2(self, z, **kwargs):
        q = z[: self.num_joints]
        ee_pos = self.robot.ee_position(q)
        q_min = jnp.asarray(self.q_min)
        q_max = jnp.asarray(self.q_max)

        # EE Set Containment
        h_ee_safe_set = jnp.concatenate([self.pos_max - ee_pos, ee_pos - self.pos_min])

        # Joint Limit Avoidance
        h_joint_limits = jnp.concatenate([q_max - q, q - q_min])

        # Singularity Avoidance
        sigmas = jax.lax.linalg.svd(self.robot.ee_jacobian(q), compute_uv=False)
        h_singularity = jnp.array([jnp.prod(sigmas) - self.singularity_tol])

        # Collision Avoidance
        robot_collision_pos_rad = self.robot.link_collision_data(q)
        robot_collision_positions = robot_collision_pos_rad[:, :3]
        robot_collision_radii = robot_collision_pos_rad[:, 3, None]
        robot_num_pts = robot_collision_positions.shape[0]
        center_deltas = (
            robot_collision_positions[:, None, :] - self.collision_positions[None, :, :]
        ).reshape(-1, 3)
        radii_sums = (
            robot_collision_radii[:, None] + self.collision_radii[None, :]
        ).reshape(-1)
        h_collision = jnp.linalg.norm(center_deltas, axis=1) - radii_sums

        # Whole-body Set Containment
        h_whole_body_upper = (
            jnp.tile(self.whole_body_pos_max, (robot_num_pts, 1))
            - robot_collision_positions
            - robot_collision_radii
        ).ravel()
        h_whole_body_lower = (
            robot_collision_positions
            - jnp.tile(self.whole_body_pos_min, (robot_num_pts, 1))
            - robot_collision_radii
        ).ravel()

        return jnp.concatenate(
            [
                h_ee_safe_set,
                h_joint_limits,
                h_singularity,
                h_collision,
                h_whole_body_upper,
                h_whole_body_lower,
            ]
        )

    def alpha(self, h):
        return 10.0 * h

    def alpha_2(self, h_2):
        return 10.0 * h_2


def compute_control(
    robot: Manipulator,
    osc_controller: PoseTaskTorqueController,
    cbf: CBF,
    z: ArrayLike,
    z_ee_des: ArrayLike,
):
    q = z[: robot.num_joints]
    qdot = z[robot.num_joints :]
    M, M_inv, g, c, J, ee_tmat = robot.torque_control_matrices(q, qdot)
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
    tau = cbf.safety_filter(z, u_nom)
    return tau, u_nom


def main(model_name=MODEL_NAME, max_images=MAX_IMAGES):
    robot = load_panda()

    ee_init_pos = (0.240, -0.000, 0.429)

    collision_pos = np.array([[0.5, 0.5, 0.5]])
    collision_radii = np.array([0.3])
    collision_data = {"positions": collision_pos, "radii": collision_radii}

    sinusoid_init_pos = (0.39, 0.37, 0.33)
    amplitude = (0, 0, 0.29)
    frequency = (0, 0, 4.18)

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

    # 1. Render clean scene PNGs (robot, red target sphere, blue collision sphere — no barrier boxes)
    preview_env = FrankaTorqueControlEnv(
        xyz_min=None,
        xyz_max=None,
        target_pos=sinusoid_init_pos,
        collision_data=collision_data,
        wb_xyz_min=None,
        wb_xyz_max=None,
        traj=traj,
        load_floor=False,
        bg_color=(1, 1, 1),
        real_time=False,
    )
    preview_env.step()
    image_paths = capture_scene_pngs(preview_env.client, DATA_DIR, name_date)
    preview_env.client.disconnect()

    # 2. Build prompt (reusing create_prompt_col + visual context) and query VLM
    selected_paths = image_paths[:max_images] if max_images is not None else image_paths
    view_labels = DEFAULT_VIEW_LABELS[: len(selected_paths)]
    base_prompt = barrier.create_prompt_col(
        ee_init_pos,
        sinusoid_init_pos,
        amplitude,
        frequency,
        collision_pos,
        collision_radii,
    )
    mm_prompt = append_visual_context(
        base_prompt,
        view_labels=view_labels,
        has_existing_barrier=False,
    )

    print(f"Generating multimodal barrier from {model_name} using {len(selected_paths)} image(s)...")
    ee_pos_min, ee_pos_max, wb_pos_min, wb_pos_max = generate_barrier_multimodal(
        user_prompt=mm_prompt,
        image_paths=selected_paths,
        model_name=model_name,
        max_images=max_images,
    )
    print(f"pos_min: {ee_pos_min}, pos_max: {ee_pos_max}")
    print(f"wb_min: {wb_pos_min}, wb_max: {wb_pos_max}")

    # 3. Run simulation with generated barriers
    config = CombinedConfig(
        robot,
        ee_pos_min,
        ee_pos_max,
        collision_pos,
        collision_radii,
        wb_pos_min,
        wb_pos_max,
    )
    cbf = CBF.from_config(config)

    env = FrankaTorqueControlEnv(
        config.pos_min,
        config.pos_max,
        collision_data=collision_data,
        wb_xyz_min=wb_pos_min,
        wb_xyz_max=wb_pos_max,
        traj=traj,
        load_floor=False,
        bg_color=(1, 1, 1),
        real_time=True,
    )

    env.client.resetDebugVisualizerCamera(
        cameraDistance=2,
        cameraPitch=-27.80,
        cameraYaw=36.80,
        cameraTargetPosition=(0.08, 0.49, -0.04),
    )

    kp_pos = 50.0
    kp_rot = 20.0
    kd_pos = 20.0
    kd_rot = 10.0
    kp_joint = 10.0
    kd_joint = 5.0
    osc_controller = PoseTaskTorqueController(
        n_joints=robot.num_joints,
        kp_task=np.concatenate([kp_pos * np.ones(3), kp_rot * np.ones(3)]),
        kd_task=np.concatenate([kd_pos * np.ones(3), kd_rot * np.ones(3)]),
        kp_joint=kp_joint,
        kd_joint=kd_joint,
        tau_min=None,
        tau_max=None,
    )

    @jax.jit
    def compute_control_jit(z, z_des):
        return compute_control(robot, osc_controller, cbf, z, z_des)

    if RECORD_VIDEO:
        os.makedirs(DATA_DIR, exist_ok=True)
        env.client.startStateLogging(
            env.client.STATE_LOGGING_VIDEO_MP4,
            f"{DATA_DIR}/{name_date}_video.mp4",
        )

    duration = 11.0
    timestep = 1 / 1000
    n_timestep = int(duration / timestep)

    j_state = []
    j_state_des = []
    u_safe = []
    u_unsafe = []
    h_hist = []

    for i in range(n_timestep):
        joint_state = env.get_joint_state()
        ee_state_des = env.get_desired_ee_state()
        tau, u_nom = compute_control_jit(joint_state, ee_state_des)
        env.apply_control(tau)
        env.step()

        j_state.append(joint_state)
        j_state_des.append(ee_state_des)
        u_safe.append(tau)
        u_unsafe.append(u_nom)

        h_val = config.h_2(joint_state)
        h_hist.append(h_val)

        if i == 1:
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

            vis.plot_views(
                images,
                pixel_width,
                pixel_height,
                show_plots=SHOW_IMAGES,
                name=f"{DATA_DIR}/{name_date}",
                save_image=SAVE_DATA,
            )

    ts = duration * np.arange(n_timestep)
    vis.plot_link_simulations(
        np.array(j_state),
        np.array(j_state_des),
        np.array(u_safe),
        ts,
        show_plots=SHOW_IMAGES,
        save_image=SAVE_DATA,
        name=f"{DATA_DIR}/{name_date}_links",
    )

    q_pos = jnp.array(j_state)[:, : robot.num_joints]
    p_actual = jnp.array(jax.vmap(robot.ee_position)(q_pos))
    p_target = jnp.array(j_state_des)[:, :3]

    wb_spheres_data = jnp.array(jax.vmap(robot.link_collision_data)(q_pos))
    joint_spheres = wb_spheres_data[:, :, :3]
    joint_sphere_radii = np.array(wb_spheres_data[0, :, 3])

    sim_data = met.SimulationData(
        dt=timestep,
        time=ts,
        q_traj=q_pos,
        u_actual=jnp.array(u_safe),
        u_nominal=jnp.array(u_unsafe),
        p_actual=p_actual,
        p_target=p_target,
        pos_min=ee_pos_min,
        pos_max=ee_pos_max,
        wb_min=wb_pos_min,
        wb_max=wb_pos_max,
        h_val=jnp.array(h_hist),
        joint_spheres=joint_spheres,
        joint_sphere_radii=joint_sphere_radii,
        collision_spheres=collision_pos,
        collision_sphere_radii=collision_radii,
        experiment_title=exp_title,
        prompt_version=prompt_ver,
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
        description="Run multimodal multiple safety conditions OSCBF experiment (sinusoidal trajectory)."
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
    main(model_name=args.model, max_images=args.max_images)
