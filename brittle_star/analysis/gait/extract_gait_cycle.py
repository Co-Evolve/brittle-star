import json
import numpy as np
from pathlib import Path
from scipy.signal import find_peaks

from brittle_star.analysis.data import RunData
from brittle_star.analysis.utils import list_group_experiment_paths


def extract_candidate_cycle(data: RunData) -> tuple[int, int] | None:
    """
    Returns (start_idx, end_idx) of the first candidate cycle strictly after t > 5.0 s,
    or None if not enough minima.
    """
    speed_filtered = np.asarray(data.disk_speed_bandpass)
    time_arr = np.asarray(data.time)

    # local minima with modest refractory; tune 'distance' to your sampling rate
    minima_indices, _ = find_peaks(-speed_filtered, distance=25)

    # Keep only minima strictly after 5 seconds
    post5 = time_arr[minima_indices] > 5.0
    minima_indices = minima_indices[post5]
    if minima_indices.size < 2:
        return None

    # Optional: drop shallow minima; keep at least two
    minima_values = speed_filtered[minima_indices]
    if minima_values.size >= 3:
        thresh = np.mean(np.sort(minima_values)[:3]) * 0.5
        keep = minima_values < thresh
        if np.count_nonzero(keep) >= 2:
            minima_indices = minima_indices[keep]

    if minima_indices.size < 2:
        return None

    best_pair = None
    best_peak_val = -np.inf

    # Iterate over consecutive minima pairs
    for k in range(len(minima_indices) - 1):
        i0, i1 = int(minima_indices[k]), int(minima_indices[k + 1])
        if i1 <= i0 + 1:
            continue  # need at least one point inside

        # Peak inside [i0, i1]; use argmax on the slice (no need to pre-find maxima)
        local_slice = speed_filtered[i0 : i1 + 1]
        peak_idx = i0 + int(np.argmax(local_slice))
        peak_val = speed_filtered[peak_idx]

        if peak_val > best_peak_val:
            best_peak_val = peak_val
            best_pair = (i0, i1)

    return best_pair
