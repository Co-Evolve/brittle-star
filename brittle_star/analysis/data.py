from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from brittle_star.analysis.gait.constants import DT
from brittle_star.analysis.gait.filter import bandpass_filter, savgol_smooth
from brittle_star.analysis.gait.video_utils import video_to_numpy, write_video
from brittle_star.analysis.simulate_and_record import save_npz


def slice_episode_data(data: RunData, start_idx: int, end_idx: int) -> RunData:
    cls = data.__class__
    sliced_data = {k: v[start_idx:end_idx] for k, v in data.data.items()}
    return cls(name=data.name, data=sliced_data, meta_data=data.meta_data)


def discard_initial_seconds(data: RunData, seconds: float) -> RunData:
    start_idx = np.searchsorted(data.time, seconds)
    end_idx = len(data.time)

    window = slice_episode_data(data=data, start_idx=start_idx, end_idx=end_idx)
    return window


def get_motion_direction(data: RunData) -> np.ndarray:
    disp = data.disk_position[-1] - data.disk_position[0]  # (2,)
    disp_norm = np.linalg.norm(disp)
    assert disp_norm > 1e-8
    v_ref = disp / disp_norm
    return v_ref


def get_arm_base_angles(data: RunData) -> np.ndarray:
    # Returns the Z axis angle of each arm's base in world frame
    arm_base_angles = np.linspace(0, 2 * np.pi, 6)[:-1]
    disk_yaw = data.disk_rotation[:, 2]
    arm_global_angles = (arm_base_angles[None, :] + disk_yaw[:, None]) % (2 * np.pi)
    return arm_global_angles


def get_arm_base_directions(data: RunData) -> np.ndarray:
    # Returns the direction vector in world coordinates of each arm's base
    arm_global_angles = get_arm_base_angles(data=data)

    arm_directions = np.stack(
        [np.cos(arm_global_angles), np.sin(arm_global_angles)], axis=-1
    )

    return arm_directions


def get_arm_midpoint_directions(data: RunData) -> np.ndarray:
    T = len(data.time)

    # Arm midpoint direction vectors (world frame)
    seg_xy = data.segment_position.reshape((T, 5, -1, 2))  # (T, A=5, S, 2)
    S = seg_xy.shape[2]
    mid_idx = S // 2 - 1

    mid_xy = seg_xy[:, :, mid_idx, :]  # (T, 5, 2)
    disk_xy = data.disk_position[:, None, :]  # (T, 1, 2)
    v = mid_xy - disk_xy  # (T, 5, 2)

    # Normalize to unit vectors (safe-guard zero norms)
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    v_hat = v / np.maximum(v_norm, 1e-8)  # (T, 5, 2)

    return v_hat


def get_arm_midpoint_angles(data: RunData) -> np.ndarray:
    """
    Angle of each arm's midpoint direction w.r.t. the arm's base
    Returns an array of shape (T, 5) with angles in [-pi, pi].

    Convention:
      Positive values indicate CCW rotation from the motion direction.
    """
    arm_base_directions = get_arm_base_directions(data=data)
    arm_midpoint_directions = get_arm_midpoint_directions(data=data)

    # Signed angle
    dot = np.sum(arm_base_directions * arm_midpoint_directions, axis=-1)
    det = np.cross(arm_base_directions, arm_midpoint_directions, axis=-1)
    theta = np.arctan2(det, dot)

    return theta


class RunData:
    def __init__(self, name: str, data: dict, meta_data: dict | None = None) -> None:
        self.name = name
        self._data = data
        self._meta_data = meta_data

    @classmethod
    def from_path(cls, path: Path, skip_frames: bool = False) -> RunData:
        name = path.name

        data_path = path / "data.npz"
        video_path = path / "video.mp4"

        with np.load(data_path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files if not (skip_frames and k == "frames")}

        if not skip_frames:
            frames = video_to_numpy(path=video_path)
            data["frames"] = frames

        meta_path = path / "meta.json"
        if meta_path.exists():
            with open(meta_path, "r") as f:
                meta_data = json.load(fp=f)
        else:
            meta_data = None
        meta_data["path"] = str(path)

        return cls(name=name, data=data, meta_data=meta_data)

    def export_video(self, path: Path) -> None:
        fps = int(self.num_steps / (self.time[-1] - self.time[0]))
        write_video(frames=self.data["frames"], out_path=path, fps=fps)

    def update_files(self) -> None:
        data_path = Path(self.meta_data["path"]) / "data.npz"
        meta_path = Path(self.meta_data["path"]) / "meta.json"
        save_npz(data=self.data, path=data_path)

        with open(meta_path, "w") as f:
            json.dump(self._meta_data, fp=f)

    @property
    def data(self) -> dict:
        return self._data

    @property
    def meta_data(self) -> dict:
        return self._meta_data

    @property
    def frames(self) -> np.ndarray:
        return self._data["frames"]

    @property
    def time(self):
        return self._data["time"].copy()

    @property
    def step(self):
        return self._data["step"].copy()

    @property
    def joint_position(self):
        return self._data["joint_position"].copy()

    @property
    def joint_velocity(self):
        return self._data["joint_velocity"].copy()

    @property
    def actuator_force(self):
        return self._data["actuator_force"].copy()

    @property
    def disk_position(self):
        return self._data["disk_position"][:, :2].copy()

    @property
    def disk_rotation(self):
        return self._data["disk_rotation"].copy()

    @property
    def disk_angular_velocity(self):
        return self._data["disk_angular_velocity"].copy()

    @property
    def disk_velocity(self):
        return self._data["disk_linear_velocity"][:, :2].copy()

    @property
    def segment_position(self):
        # returns in plane segment position
        segment_position = self._data["segment_position"].copy()
        keep_mask = (np.arange(segment_position.shape[1]) - 2) % 3 != 0
        return segment_position[:, keep_mask]

    @property
    def segment_light_intake(self):
        return self._data["segment_light_intake"].copy()

    @property
    def segment_contact(self):
        return self._data["segment_contact"].copy()

    @property
    def segment_contact_vector(self):
        return self._data["segment_contact_vector"][..., :2].copy()

    @property
    def segment_aversive_intake(self):
        return self._data["segment_aversive_intake"].copy()

    @property
    def energy(self):
        return self._data["energy"].copy()

    @property
    def ganglion_states(self):
        return self._data["ganglion_states"].copy()

    @property
    def max_actuator_forces(self):
        return self._data["max_actuator_forces"].copy()

    @property
    def num_steps(self) -> int:
        return len(self.time)

    @property
    def cycle(self) -> RunData:
        assert self._meta_data is not None, "No meta data loaded"
        cycle_bounds = self._meta_data["cycle"]
        cycle = slice_episode_data(
            data=self, start_idx=cycle_bounds[0], end_idx=cycle_bounds[1]
        )
        return cycle

    @property
    def disk_speed(self) -> np.ndarray:
        if "disk_speed" not in self._data:
            self._data["disk_speed"] = np.linalg.norm(self.disk_velocity, axis=-1)
        return self._data["disk_speed"].copy()

    @property
    def disk_speed_bandpass(self) -> np.ndarray:
        if "disk_speed_bandpass" not in self._data:
            self._data["disk_speed_bandpass"] = bandpass_filter(signal=self.disk_speed)
        return self._data["disk_speed_bandpass"].copy()

    @property
    def disk_speed_smooth(self) -> np.ndarray:
        if "disk_speed_smooth" not in self._data:
            self._data["disk_speed_smooth"] = savgol_smooth(signal=self.disk_speed)
        return self._data["disk_speed_smooth"].copy()

    @property
    def disk_velocity_bandpass(self) -> np.ndarray:
        if "disk_velocity_bandpass" not in self._data:
            self._data["disk_velocity_bandpass"] = bandpass_filter(
                signal=self.disk_velocity
            )
        return self._data["disk_velocity_bandpass"].copy()

    @property
    def disk_velocity_smooth(self) -> np.ndarray:
        if "disk_velocity_smooth" not in self._data:
            self._data["disk_velocity_smooth"] = savgol_smooth(
                signal=self.disk_velocity
            )
        return self._data["disk_velocity_smooth"].copy()

    @property
    def arm_midpoint_angle(self) -> np.ndarray:
        if "arm_midpoint_angle" not in self._data:
            self._data["arm_midpoint_angle"] = get_arm_midpoint_angles(data=self)
        return self._data["arm_midpoint_angle"].copy()

    @property
    def arm_midpoint_angle_bandpass(self) -> np.ndarray:
        # Stored under a consistent internal key
        if "arm_midpoint_angle_bandpass" not in self._data:
            self._data["arm_midpoint_angle_bandpass"] = bandpass_filter(
                signal=self.arm_midpoint_angle
            )
        return self._data["arm_midpoint_angle_bandpass"].copy()

    @property
    def arm_midpoint_angle_vel(self) -> np.ndarray:
        if "arm_midpoint_angle_vel" not in self._data:
            self._data["arm_midpoint_angle_vel"] = np.gradient(
                self.arm_midpoint_angle_bandpass, DT, axis=0
            )
        return self._data["arm_midpoint_angle_vel"].copy()

    @property
    def ganglion_pca_embedding(self) -> np.ndarray:
        if "ganglion_pca_embedding" not in self._data:
            from brittle_star.analysis.neural.embedding import pca_embedding

            self._data["ganglion_pca_embedding"] = pca_embedding(
                ganglion_states=self.ganglion_states
            )
        return self._data["ganglion_pca_embedding"].copy()

    @property
    def ganglion_umato_embedding(self) -> np.ndarray:
        if "ganglion_umato_embedding" not in self._data:
            from brittle_star.analysis.neural.embedding import umato_embedding

            self._data["ganglion_umato_embedding"] = umato_embedding(
                ganglion_states=self.ganglion_states
            )
        return self._data["ganglion_umato_embedding"].copy()


if __name__ == "__main__":
    data = RunData.from_path(
        path=Path(
            "/Users/driesmarzougui/phd/experiments/brittle-star/brittle_star/analysis/output/aversive_spots/run_0"
        )
    )
    from brittle_star.analysis.gait.arm_motion import (
        get_arm_direction_alignment_score,
    )

    get_arm_direction_alignment_score(data=data.cycle)
