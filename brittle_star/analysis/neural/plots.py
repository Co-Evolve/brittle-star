import numpy as np
import plotly.graph_objects as go

from brittle_star.analysis.recreate_with_color import ARM_COLORS


def plot_2d_umato(embedding: np.ndarray, lines: bool = False) -> go.Figure:
    fig = go.Figure()

    for arm_index in range(5):
        fig.add_trace(
            go.Scattergl(
                x=embedding[:, arm_index, 0],
                y=embedding[:, arm_index, 1],
                mode="lines" if lines else "markers",
                marker=dict(size=5, color=ARM_COLORS[arm_index]),
                name=f"Arm {arm_index}",
                legendgroup=f"arm{arm_index}",
            )
        )

    fig.update_layout(
        xaxis_title="UMATO1",
        yaxis_title="UMATO2",
        width=900,
        height=600,
        template="plotly_white",
    )
    return fig
