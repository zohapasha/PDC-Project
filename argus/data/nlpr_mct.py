"""NLPR_MCT (Chen et al., CASIA) ground-truth trajectories with simulated appearance.

Annotation files: the per-person .mat files from github.com/anilsh/tracking_camsel
(data/ann_MCT_dataset{1-4}_pidWise.mat). Variable `PID`: one array per person with rows
[camera (1-based), frame, x, y, w, h]. Frames of all cameras of a subset are on one clock
(every cross-camera gap is positive). Subsets 1-2: 3 cameras, 24,000 frames (20 min at
20 fps); 3: 4 cameras; 4: 5 cameras. Cameras do not overlap, so people really walk
between them.

There are no videos here, so there is no real appearance. Vectors are simulated with
the synthetic generator's model (identity + camera bias + noise, look-alike groups,
provisional vectors). Use this data for what is real: the trajectories and walking
times (constraint estimation, the margin check, corrections on real movement), not as
a re-ID accuracy benchmark.
"""
from __future__ import annotations

import os
import urllib.request

import numpy as np
import pandas as pd

FPS = 20.0
SOURCE_URL = "https://raw.githubusercontent.com/anilsh/tracking_camsel/main/data/ann_MCT_dataset{}_pidWise.mat"
SUBSETS = (1, 2, 3, 4)

# appearance settings, as the synthetic normal / hard configs
NOISE_SETTINGS = {
    "normal": dict(sigma=0.5, sigma_cam=0.3, lookalike_frac=0.1, lookalike_spread=0.35,
                   p_revise=0.1, revise_noise=2.0),
    "hard": dict(sigma=0.7, sigma_cam=0.3, lookalike_frac=0.25, lookalike_spread=0.35,
                 p_revise=0.3, revise_noise=2.0),
}


def annotation_path(root: str, subset: int, download: bool = True) -> str:
    path = os.path.join(root, f"ann_MCT_dataset{subset}_pidWise.mat")
    if download and not os.path.exists(path):
        os.makedirs(root, exist_ok=True)
        urllib.request.urlretrieve(SOURCE_URL.format(subset), path)
    return path


def load_boxes(path: str) -> pd.DataFrame:
    """Box table (camera_id 0-based, frame, person_id, x1, y1, x2, y2)."""
    import scipy.io
    people = scipy.io.loadmat(path, squeeze_me=True)["PID"]
    parts = []
    for person_id, rows in enumerate(people):
        rows = np.atleast_2d(np.asarray(rows, np.int64))
        if rows.size == 0:
            continue
        parts.append(pd.DataFrame({
            "camera_id": rows[:, 0] - 1, "frame": rows[:, 1], "person_id": person_id,
            "x1": rows[:, 2], "y1": rows[:, 3],
            "x2": rows[:, 2] + rows[:, 4], "y2": rows[:, 3] + rows[:, 5]}))
    boxes = pd.concat(parts, ignore_index=True)
    return boxes.sort_values(["frame", "camera_id", "person_id"]).reset_index(drop=True)


def simulated_vectors(tracklet_table: pd.DataFrame, n_cameras: int, seed: int, dim: int = 128,
                      sigma=0.5, sigma_cam=0.3, lookalike_frac=0.1, lookalike_spread=0.35,
                      p_revise=0.1, revise_noise=2.0):
    """(final, provisional) unit vectors per tracklet, the synthetic generator's model.
    Tracklets that are not revised get provisional == final."""
    rng = np.random.default_rng([seed, 4242])

    def gaussian(*shape):
        return rng.standard_normal(shape).astype(np.float32) / np.sqrt(dim)

    def normalize(vectors):
        return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)

    person_ids = tracklet_table.gt_person_id.to_numpy()
    camera_ids = tracklet_table.camera_id.to_numpy()
    _, person_index = np.unique(person_ids, return_inverse=True)
    n_people = int(person_index.max()) + 1
    identity = normalize(gaussian(n_people, dim) * np.sqrt(dim))
    lookalikes = rng.permutation(n_people)[:int(lookalike_frac * n_people)]
    i = 0
    while i < len(lookalikes):
        members = lookalikes[i:i + int(rng.integers(2, 5))]
        center = identity[members[0]].copy()
        for member in members:
            identity[member] = normalize(center + lookalike_spread * gaussian(dim))
        i += len(members)
    camera_bias = sigma_cam * gaussian(n_cameras, dim)
    n_tracklets = len(tracklet_table)
    final = normalize(identity[person_index] + camera_bias[camera_ids]
                      + sigma * gaussian(n_tracklets, dim)).astype(np.float32)
    provisional = final.copy()
    revised = rng.random(n_tracklets) < p_revise
    if revised.any():
        provisional[revised] = normalize(identity[person_index[revised]] + camera_bias[camera_ids[revised]]
                                         + sigma * revise_noise * gaussian(int(revised.sum()), dim))
    return final, provisional
