import numpy as np

from brittle_star.analysis.data import (
    RunData,
    get_arm_midpoint_directions,
    get_motion_direction,
)
from brittle_star.analysis.gait.constants import DT
from brittle_star.analysis.gait.filter import savgol_smooth


def compute_propulsion_sync_matrix(data: RunData, eps: float = 1e-12) -> np.ndarray:
    X = get_arm_propulsive_impulse(data=data, return_all=True)
    X = np.clip(savgol_smooth(X), 0.0, np.inf).astype(np.float64, copy=False)

    T = X.shape[0]

    rms = np.sqrt((X**2).mean(axis=0))
    num = (X.T @ X) / max(T, 1)
    den = np.outer(rms, rms)

    # Safe division: zeros where denominator ≈ 0 (inactive arms)
    S = np.divide(num, den, out=np.zeros_like(num), where=den > eps)

    # Diagonal: 1 for active arms, 0 for inactive
    active = rms > 1e-6
    np.fill_diagonal(S, 0.0)
    idx = np.diag_indices_from(S)
    S[idx] = active.astype(S.dtype)

    # Nonnegative signals ⇒ values ∈ [0, 1], clamp numerics
    np.clip(S, 0.0, 1.0, out=S)
    return S


def get_arm_propulsive_impulse(
    data: RunData, v_quantile: float = 0.10, return_all: bool = False
) -> np.ndarray:
    contact = np.asarray(data.segment_contact_vector)
    f_xy = contact.sum(axis=2)
    speed = np.asarray(data.disk_speed)

    # --- speed mask: ignore near-standstill frames via adaptive threshold
    nz = speed > 0.15
    if not np.any(nz):
        return np.zeros(
            f_xy.shape[1] if not return_all else (f_xy.shape[0], f_xy.shape[1])
        )
    speed_threshold = np.quantile(speed[nz], v_quantile)
    mask = speed > speed_threshold

    md = np.asarray(get_motion_direction(data))  # [2]

    # Project forces onto global direction and keep only forward (>=0)
    # einsum: (T,A,2) · (2,) -> (T,A)
    f_forward = np.einsum("taj,j->ta", f_xy, md)
    pos = np.clip(f_forward, 0.0, None)
    pos *= mask[:, None]  # apply speed mask

    if return_all:
        return pos

    # Integrate over time and normalize
    propulsive_impulse = pos.sum(axis=0) * DT  # [A]
    max_val = np.max(propulsive_impulse)
    if max_val > 1e-6:
        return propulsive_impulse / max_val
    return np.zeros_like(propulsive_impulse)


def get_arm_direction_alignment_score(data: RunData) -> float:
    motion_direction = get_motion_direction(data=data)

    arm_directions = get_arm_midpoint_directions(data=data)

    mean_arm_directions = arm_directions.mean(axis=0)
    mean_arm_directions /= np.linalg.norm(mean_arm_directions, axis=-1, keepdims=True)

    alignment = np.einsum("ij,j->i", mean_arm_directions, motion_direction)

    return alignment


def get_arm_joint_angle_variability(data: RunData) -> np.ndarray:
    # shape: (T, num_arms, num_segments)
    joint_pos = data.joint_position
    joint_pos = joint_pos.reshape((joint_pos.shape[0], 5, -1))
    joint_pos_centered = joint_pos - joint_pos.mean(axis=0, keepdims=True)

    std_per_joint = joint_pos_centered.std(axis=0, ddof=1)
    return std_per_joint.mean(axis=1)


def get_cost_of_transport(data: RunData) -> np.ndarray:
    disk_pos = data.disk_position
    distance = np.linalg.norm(disk_pos[-1] - disk_pos[0])

    torques = data.actuator_force
    energy = np.sum(np.abs(torques))

    cot = energy / distance
    return cot
