"""CPU grayscale fusion metrics, without per-image intensity normalization.

Reference protocol: CDDFuse Evaluator.py at commit
73681d28f6100461f1b214ecf77a93b495be227b:
https://raw.githubusercontent.com/Zhaozixiang1228/MMIF-CDDFuse/73681d28f6100461f1b214ecf77a93b495be227b/utils/Evaluator.py

EN uses nearest-even rounding and 256 bins; SD is population standard
 deviation; SF uses means over horizontal and vertical neighbor differences.
SCD sums Pearson correlations of each source with the opposite-source
 difference. VIF sums four-scale VIFp with noise variance 2, valid Gaussian
 convolutions and decimation; an image too small for all scales yields NaN.
Qabf uses zero-padded Sobel convolution and gradient-magnitude weights.
For reproducibility, its equal-gradient branch matches the reference's
unusual ratio = fused gradient magnitude (rather than the usual ratio 1).
This can change results for equal gradients, including identical images.
Unlike the reference, undefined divisions yield NaN, never a fabricated 1.
Nonfinite, out-of-range, empty, mismatched or non-2D inputs are rejected.
"""

import numpy as np
from scipy.signal import convolve2d
from scipy.ndimage import correlate1d
from scipy.special import expit
from skimage.metrics import structural_similarity


def _gaussian_valid(image, kernel):
    radius = len(kernel) // 2
    filtered = correlate1d(image, kernel, axis=1, mode='constant')
    filtered = correlate1d(filtered, kernel, axis=0, mode='constant')
    return filtered[radius:-radius, radius:-radius]


def _correlation(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / den) if den > 0 else float('nan')


def _vif(ref, dist):
    if np.ptp(ref) == 0:
        return float('nan')
    numerator = denominator = 0.0
    eps = 1e-10
    for scale in range(1, 5):
        size = 2 ** (5 - scale) + 1
        coords = np.arange(size, dtype=float) - (size - 1) / 2
        kernel = np.exp(-coords ** 2 / (2 * (size / 5.0) ** 2))
        kernel /= kernel.sum()
        if scale > 1:
            if min(ref.shape) < size:
                return float('nan')
            ref = _gaussian_valid(ref, kernel)[::2, ::2]
            dist = _gaussian_valid(dist, kernel)[::2, ::2]
        if min(ref.shape) < size:
            return float('nan')
        m1 = _gaussian_valid(ref, kernel)
        m2 = _gaussian_valid(dist, kernel)
        v1 = np.maximum(_gaussian_valid(ref * ref, kernel) - m1 * m1, 0)
        v2 = np.maximum(_gaussian_valid(dist * dist, kernel) - m2 * m2, 0)
        cov = _gaussian_valid(ref * dist, kernel) - m1 * m2
        gain = cov / (v1 + eps)
        residual = v2 - gain * cov
        low1 = v1 < eps
        gain[low1] = 0
        residual[low1] = v2[low1]
        v1[low1] = 0
        low2 = v2 < eps
        gain[low2] = 0
        residual[low2] = 0
        negative = gain < 0
        residual[negative] = v2[negative]
        gain[negative] = 0
        residual = np.maximum(residual, eps)
        numerator += np.log1p(gain * gain * v1 / (residual + 2)).sum()
        denominator += np.log1p(v1 / 2).sum()
    return float(numerator / denominator) if denominator > 0 else float('nan')


def _qabf(a, b, fused):
    sx = np.array([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
    sy = np.array([[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]])

    def gradient(image):
        x = convolve2d(image, sx, mode='same', boundary='fill')
        y = convolve2d(image, sy, mode='same', boundary='fill')
        angle = np.full_like(x, np.pi / 2)
        np.arctan(np.divide(y, x, out=np.zeros_like(x), where=x != 0), out=angle, where=x != 0)
        return np.hypot(x, y), angle

    gf, af = gradient(fused)
    ga, aa = gradient(a)
    gb, ab = gradient(b)

    def quality(g, angle):
        maximum = np.maximum(g, gf)
        ratio = np.divide(np.minimum(g, gf), maximum, out=np.zeros_like(g), where=maximum != 0)
        ratio[g == gf] = gf[g == gf]
        angular = 1 - np.abs(angle - af) / (np.pi / 2)
        return 0.9994 * expit(15 * (ratio - 0.5)) * 0.9879 * expit(22 * (angular - 0.8))

    den = np.sum(ga + gb)
    return float(np.sum(quality(ga, aa) * ga + quality(gb, ab) * gb) / den) if den > 0 else float('nan')


def evaluate_metrics(infrared, visible, fused):
    """Return Qabf, VIF, SCD, EN, SD, SF for three 2-D 0..255 arrays."""
    arrays = []
    for image in (infrared, visible, fused):
        if not isinstance(image, np.ndarray) or image.ndim != 2 or not image.size or np.iscomplexobj(image):
            raise ValueError('images must be nonempty two-dimensional real ndarrays')
        try:
            value = np.asarray(image, dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ValueError('images must contain real numbers') from exc
        if not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 255):
            raise ValueError('images must contain finite values in [0, 255]')
        arrays.append(value)
    a, b, f = arrays
    if a.shape != b.shape or a.shape != f.shape:
        raise ValueError('image shapes must match')
    hist = np.bincount(np.rint(f).astype(np.uint8).ravel(), minlength=256) / f.size
    probabilities = hist[hist > 0]
    sf = (float(np.sqrt(np.mean(np.diff(f, axis=1) ** 2) + np.mean(np.diff(f, axis=0) ** 2)))
          if min(f.shape) >= 2 else float('nan'))
    return {'Qabf': _qabf(a, b, f), 'VIF': _vif(a, f) + _vif(b, f),
            'SCD': _correlation(a, f - b) + _correlation(b, f - a),
            'EN': float(-np.sum(probabilities * np.log2(probabilities))),
            'SD': float(np.std(f)), 'SF': sf}


QUALITY = ('AG', 'EN', 'SF', 'SCD', 'Qabf', 'SSIM_src')


def quality(ir, vis, y):
    values = evaluate_metrics(ir, vis, y)
    yf = y.astype(np.float64)
    values['AG'] = (np.abs(np.diff(yf, axis=0)).mean() + np.abs(np.diff(yf, axis=1)).mean()) / 2
    values['SSIM_src'] = (structural_similarity(y, ir, data_range=255)
                          + structural_similarity(y, vis, data_range=255)) / 2
    result = {key: float(values[key]) for key in QUALITY}
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError('Undefined quality on original-image input')
    return result
