"""Vectorize an ordered, open contour using local headings and signed curvature."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


HEADING_SCALE = 2 * np.sin(np.deg2rad(25) / 2)
CURVATURE_SCALE = .06


def smoothed_chain_samples(points):
    """Return the 65 smoothed positions and the original length in pixels."""
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return np.empty((0, 2)), 0.
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected a finite array of (x, y) coordinates")
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    length = np.r_[0., np.cumsum(step)]
    keep = np.r_[True, step > 0]
    points, length = points[keep], length[keep]
    if len(points) < 2:
        return np.empty((0, 2)), 0.

    # Sample by distance walked. Smooth the staircase of a pixel outline over
    # 1.25 pixels at most. Odd reflection preserves the two endpoint positions.
    sample = np.linspace(0, length[-1], 65)
    xy = np.column_stack([np.interp(sample, length, axis) for axis in points.T])
    sigma = min(1.25, length[-1] / 8) / (length[-1] / 64)
    padded = np.pad(xy, ((32, 32), (0, 0)), mode="reflect", reflect_type="odd")
    return gaussian_filter1d(padded, sigma, axis=0)[32:-32], length[-1]


def local_curve_features(points):
    """Seven measurements along an (x, y) chain. An empty or point chain has no direction."""
    samples, length = smoothed_chain_samples(points)
    if not length:
        return np.empty((0, 3))
    centers = samples[::8]
    segments = np.diff(centers, axis=0)
    directions = segments / np.maximum(np.linalg.norm(segments, axis=1, keepdims=True), 1e-12)
    before, after = directions[:-1], directions[1:]
    turn = np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0],
                      np.sum(before * after, axis=1))
    heading = before + after
    heading /= np.maximum(np.linalg.norm(heading, axis=1, keepdims=True), 1e-12)
    # Scales in the similarity function: a 25-degree heading change and a
    # curvature difference of 0.06 radians per pixel each contribute one unit.
    return np.column_stack((heading / HEADING_SCALE, turn / (length / 8) / CURVATURE_SCALE))


def reverse_features(features):
    """Reversing traversal reverses both heading and signed turn at each location."""
    return -features[::-1]


def direct_curve_error(reference, candidate):
    """Uncompressed comparison of the same measurements, allowing either traversal."""
    if not len(reference) or not len(candidate):
        return float(bool(len(reference)) != bool(len(candidate)))

    def similarity(ordered):
        squared_difference = np.square(reference - ordered).sum(axis=1)
        return np.exp(-.5 * squared_difference).mean()

    return 2 * (1 - max(similarity(candidate), similarity(reverse_features(candidate))))


def soft_curve_similarity(reference, candidate, position_width):
    """Normalized Gaussian similarity over all position pairs, in tracing order.

    The position width is in units of the spacing between adjacent measurements.
    """
    if not np.isfinite(position_width) or position_width <= 0:
        raise ValueError("position_width must be finite and positive")
    if not len(reference) or not len(candidate):
        return 0.

    def kernel_sum(a, b):
        delta = a[:, None, :] - b[None, :, :]
        slot_delta = (np.arange(len(a))[:, None] - np.arange(len(b))) / position_width
        return np.exp(-.5 * (np.square(delta).sum(axis=-1) + np.square(slot_delta))).sum()

    return kernel_sum(reference, candidate) / np.sqrt(kernel_sum(reference, reference) *
                                                      kernel_sum(candidate, candidate))


class LocalCurveVSA:
    """Bind each local curve measurement to its position along the chain, then sum."""

    def __init__(self, dim=512, seed=0, *, position_width=None):
        if not isinstance(dim, (int, np.integer)) or dim < 1:
            raise ValueError("dim must be a positive integer")
        if position_width is not None and (not np.isfinite(position_width) or position_width <= 0):
            raise ValueError("position_width must be finite and positive")
        rng = np.random.default_rng(seed)
        self.projection = rng.normal(size=(3, dim))
        self.phase = rng.uniform(0, 2 * np.pi, size=dim)
        self.position_width = position_width
        if position_width is None:
            self.positions = rng.choice([-1., 1.], size=(7, dim))
        else:
            self.projection = np.vstack((self.projection, rng.normal(size=dim)))

    def encode_features(self, features):
        if not len(features):
            return np.zeros_like(self.phase)
        if self.position_width is None:
            # Independent signs bind each measurement to its exact position.
            local = np.cos(features @ self.projection + self.phase)
            bundle = (self.positions * local).sum(axis=0)
        else:
            # Project the position with the geometry to give neighboring slots graded overlap.
            positions = np.arange(len(features)) / self.position_width
            inputs = np.column_stack((features, positions))
            bundle = np.cos(inputs @ self.projection + self.phase).sum(axis=0)
        return bundle / np.linalg.norm(bundle)

    def encode(self, points):
        return self.encode_features(local_curve_features(points))

    def error(self, reference_points, candidate_points):
        """Compare two ordered (x, y) chains, in either tracing direction."""
        return self.errors_from_features(local_curve_features(reference_points),
                                         [local_curve_features(candidate_points)])[0]

    def errors_from_features(self, reference, candidates):
        """Squared vector distances for precomputed features in either tracing direction."""
        # Compare in the same two directions on both sides so reversing either
        # input cannot change the score even for a finite random vector assignment.
        ref = np.stack([self.encode_features(f) for f in (reference, reverse_features(reference))])
        errors = []
        for features in candidates:
            if not len(reference) or not len(features):
                errors.append(float(bool(len(reference)) != bool(len(features))))
                continue
            codes = np.stack([self.encode_features(f) for f in (features, reverse_features(features))])
            forward = np.square(ref - codes).sum(axis=1).mean()
            backward = np.square(ref - codes[::-1]).sum(axis=1).mean()
            errors.append(min(forward, backward))
        return np.asarray(errors)
