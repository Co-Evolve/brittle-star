from typing import Callable

import numpy as np
import plotly.graph_objects as go
from tqdm import tqdm

from brittle_star.analysis.data import RunData
from brittle_star.analysis.gait.arm_motion import (
    get_arm_direction_alignment_score,
    get_arm_joint_angle_variability,
    get_arm_propulsive_impulse,
    get_cost_of_transport,
)
from brittle_star.analysis.gait.plots import plot_comparison_boxplot
from brittle_star.analysis.utils import list_group_experiment_paths


def process_group_datas(
    datas: list[RunData], metric_fn: Callable[[RunData], float]
) -> np.ndarray:
    return np.asarray([metric_fn(data.cycle) for data in datas])


def leading_arm_comparison(
    aversive_datas: list[RunData], non_aversive_datas: list[RunData]
) -> go.Figure:
    metric_fn = lambda x: np.max(get_arm_direction_alignment_score(data=x))

    aversive_values = process_group_datas(datas=aversive_datas, metric_fn=metric_fn)
    non_aversive_values = process_group_datas(
        datas=non_aversive_datas, metric_fn=metric_fn
    )

    fig = plot_comparison_boxplot(
        title="Leading arm score comparison",
        metric_name="leading arm score",
        group1_name="aversive",
        group2_name="non aversive",
        group1_values=aversive_values,
        group2_values=non_aversive_values,
    )
    return fig


def number_of_rowers_comparison(
    aversive_datas: list[RunData], non_aversive_datas: list[RunData]
) -> go.Figure:
    def metric_fn(data: RunData) -> float:
        arm_propulsive_impulse = get_arm_propulsive_impulse(data=data)
        return np.sum(arm_propulsive_impulse)

    aversive_values = process_group_datas(datas=aversive_datas, metric_fn=metric_fn)
    non_aversive_values = process_group_datas(
        datas=non_aversive_datas, metric_fn=metric_fn
    )

    fig = plot_comparison_boxplot(
        title="Number of active rowers comparison",
        metric_name="summed propulsive impulse",
        group1_name="aversive",
        group2_name="non aversive",
        group1_values=aversive_values,
        group2_values=non_aversive_values,
    )
    return fig


def disk_stability_comparison(
    aversive_datas: list[RunData], non_aversive_datas: list[RunData], axes: str
) -> go.Figure:
    if axes == "full":

        def metric_fn(data: RunData) -> float:
            return np.mean(np.linalg.norm(data.disk_angular_velocity, axis=1))

    elif axes == "xy":

        def metric_fn(data: RunData) -> float:
            return np.mean(np.linalg.norm(data.disk_angular_velocity[:, :2], axis=1))

    else:
        assert False

    # def metric_fn(data: RunData) -> float:
    #     return np.mean(np.linalg.norm(data.disk_angular_velocity[:, :2], axis=1))

    aversive_values = process_group_datas(datas=aversive_datas, metric_fn=metric_fn)
    non_aversive_values = process_group_datas(
        datas=non_aversive_datas, metric_fn=metric_fn
    )
    fig = plot_comparison_boxplot(
        title=f"Disk stability comparison - {axes}",
        metric_name="disk angular velocity norm",
        group1_name="aversive",
        group2_name="non aversive",
        group1_values=aversive_values,
        group2_values=non_aversive_values,
    )
    return fig


def arm_stability_comparison(
    aversive_datas: list[RunData], non_aversive_datas: list[RunData]
) -> go.Figure:
    metric_fn = lambda x: np.mean(get_arm_joint_angle_variability(data=x))

    aversive_values = process_group_datas(datas=aversive_datas, metric_fn=metric_fn)
    non_aversive_values = process_group_datas(
        datas=non_aversive_datas, metric_fn=metric_fn
    )
    fig = plot_comparison_boxplot(
        title="Arm stability comparison",
        metric_name="joint variability",
        group1_name="aversive",
        group2_name="non aversive",
        group1_values=aversive_values,
        group2_values=non_aversive_values,
    )
    return fig


def cot_comparison(
    aversive_datas: list[RunData], non_aversive_datas: list[RunData]
) -> go.Figure:
    metric_fn = get_cost_of_transport

    aversive_values = process_group_datas(datas=aversive_datas, metric_fn=metric_fn)
    non_aversive_values = process_group_datas(
        datas=non_aversive_datas, metric_fn=metric_fn
    )
    fig = plot_comparison_boxplot(
        title="Cost of Transport comparison",
        metric_name="CoT",
        group1_name="aversive",
        group2_name="non aversive",
        group1_values=aversive_values,
        group2_values=non_aversive_values,
    )
    return fig


def linvel_comparison(
    aversive_datas: list[RunData], non_aversive_datas: list[RunData]
) -> go.Figure:
    def get_linvel(data: RunData) -> float:
        disk_pos = data.disk_position
        distance = np.linalg.norm(disk_pos[-1] - disk_pos[0])

        time = data.time[-1] - data.time[0]
        return distance / time

    metric_fn = get_linvel

    aversive_values = process_group_datas(datas=aversive_datas, metric_fn=metric_fn)
    non_aversive_values = process_group_datas(
        datas=non_aversive_datas, metric_fn=metric_fn
    )
    fig = plot_comparison_boxplot(
        title="Speed comparison",
        metric_name="speed",
        group1_name="aversive",
        group2_name="non aversive",
        group1_values=aversive_values,
        group2_values=non_aversive_values,
    )
    return fig


def load_group_data(group_name: str) -> list[RunData]:
    experiment_paths = list_group_experiment_paths(group_name)

    datas = []
    for experiment_path in tqdm(experiment_paths, desc=f"Loading {group_name}"):
        data = RunData.from_path(path=experiment_path, skip_frames=True)
        datas.append(data)

    return datas
