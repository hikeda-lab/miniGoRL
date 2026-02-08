"""Device detection for Apple Silicon MPS support."""

import torch


def get_device() -> torch.device:
    """Get the best available device for PyTorch.

    Returns:
        torch.device: MPS if available (Apple Silicon), otherwise CPU.
    """
    if torch.backends.mps.is_available():
        if torch.backends.mps.is_built():
            return torch.device("mps")
    return torch.device("cpu")


def print_device_info() -> None:
    """Print information about the current device setup."""
    device = get_device()
    print(f"Using device: {device}")
    if device.type == "mps":
        print("Apple Silicon GPU acceleration enabled")
    else:
        print("Running on CPU")
