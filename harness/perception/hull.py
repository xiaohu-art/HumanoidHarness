"""Visual hulls from simultaneous, calibrated object silhouettes."""

from dataclasses import dataclass

import numpy as np

from .mask import Mask


# Torso XYZ in metres, from the lower to the upper corner of the search region.
WORKSPACE = ((0.0, -0.8, -0.8), (1.6, 0.8, 0.8))


@dataclass(eq=False)
class Hull:
    """Tightly cropped XYZ occupancy grid. The origin is its lower corner."""

    occupied: np.ndarray
    origin: np.ndarray
    voxel: float
    clipped: bool

    @property
    def size(self):
        return np.asarray(self.occupied.shape) * self.voxel

    @property
    def center(self):
        return self.origin + self.size / 2

    @property
    def volume(self):
        return np.count_nonzero(self.occupied) * self.voxel**3

    @property
    def points(self):
        """Return the torso XYZ centres of all occupied voxels."""
        return self.origin + (np.argwhere(self.occupied) + 0.5) * self.voxel

    @property
    def surface(self):
        """Return occupied voxel centres adjacent to empty space along any axis."""
        grid = np.pad(self.occupied, 1)
        interior = self.occupied.copy()
        for axis in range(3):
            for neighbor in (slice(None, -2), slice(2, None)):
                indices = [slice(1, -1)] * 3
                indices[axis] = neighbor
                interior &= grid[tuple(indices)]
        boundary = self.occupied & ~interior
        return self.origin + (np.argwhere(boundary) + 0.5) * self.voxel

    def __repr__(self):
        return (
            f"Hull(center={self.center.round(4)}, size={self.size.round(4)}, "
            f"volume={self.volume:.6g}, voxel={self.voxel}, clipped={self.clipped})"
        )


def inside(points, masks):
    """Classify torso points (3, N) by silhouette agreement in all in-frame views."""
    support = np.zeros(points.shape[1], dtype=np.uint8)
    rejected = np.zeros(points.shape[1], dtype=bool)
    for mask in masks:
        pose = mask.camera_to_torso
        projection = mask.intrinsics @ pose[:3, :3].T
        u, v, z = projection @ (points - pose[:3, 3:4])
        # Shift pixel centres by half a pixel before converting to array indices.
        with np.errstate(divide="ignore", invalid="ignore"):
            u = u / z + 0.5
            v = v / z + 0.5
        h, w = mask.pixels.shape
        visible = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        foreground = mask.pixels[v[visible].astype(int), u[visible].astype(int)]
        support[visible] += foreground
        rejected[visible] |= ~foreground
    return (support >= 2) & ~rejected


def visual_hull(masks: list[Mask], *, voxel=0.01, bounds=WORKSPACE) -> Hull | None:
    """Intersect silhouettes on a torso-frame grid, returning None for no overlap.

    Supply a synchronized mask per view and two XYZ corners in metres. Only
    complete voxels within the bounds are sampled, starting at the lower corner.
    """
    if len(masks) < 2 or len({m.cam for m in masks}) != len(masks):
        raise ValueError("Use one mask per camera from at least two cameras")
    if len({m.sim_time for m in masks}) != 1:
        raise ValueError("Use masks from the same observation")

    lower, upper = np.asarray(bounds, dtype=float)
    if voxel <= 0 or np.any(upper <= lower):
        raise ValueError("Use a positive voxel size and increasing XYZ bounds")
    # Round the span in voxel units so aligned bounds survive floating-point error.
    shape = np.round((upper - lower) / voxel, 10).astype(int)
    x, y, z = [lo + (np.arange(n) + 0.5) * voxel for lo, n in zip(lower, shape)]
    occupied = np.empty(shape, dtype=bool)
    # Project one YZ slice at a time to keep intermediate arrays small.
    points = np.empty((3, len(y) * len(z)))
    points[1:] = np.array(np.meshgrid(y, z, indexing="ij")).reshape(2, -1)
    for i, position in enumerate(x):
        points[0] = position
        occupied[i] = inside(points, masks).reshape(len(y), len(z))

    if not occupied.any():
        return None
    crop = []
    clipped = False
    for axis, length in enumerate(occupied.shape):
        other = tuple(i for i in range(3) if i != axis)
        active = np.flatnonzero(occupied.any(axis=other))
        start, stop = int(active[0]), int(active[-1]) + 1
        clipped |= start == 0 or stop == length
        crop.append(slice(start, stop))
    origin = lower + np.array([s.start for s in crop]) * voxel
    return Hull(occupied[tuple(crop)].copy(), origin, voxel, clipped)
