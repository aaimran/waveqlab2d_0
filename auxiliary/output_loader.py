#!/usr/bin/env python3
"""Load WaveQLab 2D output archives from NPZ or HDF5 files."""

import json
import os

import numpy as np


class LoadedOutput(dict):
    """Dictionary-like loaded output with a NumPy-style `files` property."""

    @property
    def files(self):
        return list(self.keys())


def load_output(path):
    """
    Load a WaveQLab output archive.

    `.npz` files are loaded with NumPy. `.h5`/`.hdf5` files are loaded with
    h5py and materialized into NumPy arrays so existing plotting scripts can
    use the same indexing code for both formats.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npz':
        return np.load(path, allow_pickle=True)
    if ext not in ('.h5', '.hdf5'):
        raise ValueError(f"unsupported output extension: {ext}")

    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "HDF5 output requires h5py. Install with "
            "`python -m pip install -e '.[hdf5]'`.") from exc

    loaded = LoadedOutput()
    with h5py.File(path, 'r') as h5:
        for key in h5.keys():
            loaded[key] = h5[key][...]
        loaded['metadata'] = h5.attrs.get('metadata', '{}')
    return loaded


def load_metadata(data):
    """Return metadata dict from either NPZ or HDF5-loaded output."""
    raw = data['metadata']
    if isinstance(raw, bytes):
        raw = raw.decode()
    return json.loads(str(raw))
