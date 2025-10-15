import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter


def savgol_smooth(signal, window_size=11, **kwargs):
    """
    Smooth a 1D signal using the specified method.

    Args:
        signal (array-like): The signal to smooth.
        method (str): "savgol" or "moving_average".
        window_size (int): Smoothing window size (must be odd for Savitzky-Golay).
        **kwargs: Extra arguments for the specific method.

    Returns:
        np.ndarray: Smoothed signal.
    """
    signal = np.asarray(signal)

    polyorder = kwargs.get("polyorder", 3)
    if window_size % 2 == 0:
        raise ValueError("Savitzky-Golay requires an odd window_size.")
    return savgol_filter(signal, window_length=window_size, polyorder=polyorder, axis=0)


def bandpass_filter(
    signal: np.ndarray,
    fs: float = 1 / 0.02,
    lowcut: float = 0.25,
    highcut: float = 3.0,
    order=4,
) -> np.ndarray:
    """
    Applies a zero-phase Butterworth bandpass filter to the input signal.

    Args:
        signal (np.ndarray): input signal
        fs (float): sampling frequency in Hz.
        lowcut (float): low cutoff frequency in Hz.
        highcut (float): high cutoff frequency in Hz.
        order (int): filter order.

    Returns:
        np.ndarray: filtered signal of shape (T, N).
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq

    b, a = butter(order, [low, high], btype="band")
    filtered = filtfilt(b, a, signal, axis=0)
    return filtered
