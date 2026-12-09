"""Build a local surface Laplacian from the verified electrode names."""

import numpy as np
from mne.channels import make_standard_montage


def surface_reference(channel_names):
    positions = make_standard_montage('standard_1020').get_positions()['ch_pos']
    xyz = np.stack([positions[name] for name in channel_names])
    distances = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    channels = np.arange(len(channel_names))[:, None]
    neighbors = np.argsort(distances, axis=1, kind='stable')[:, :4]
    inverse_distance = distances[channels, neighbors] ** -2
    weights = inverse_distance / inverse_distance.sum(axis=1, keepdims=True)
    reference = np.eye(len(channel_names), dtype=np.float32)
    reference[channels, neighbors] = -weights
    return reference
