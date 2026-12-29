"""Oscillation of the stripe errors with the tile size (section 4.4 of the article): dominant period, comparison with the guided
waves, random assignment test and the fit of equation (9) with fixed propagation constants."""

import itertools

import numpy as np

LIGHT_LINE = 0.042  # half of the resolution of the transform; peaks closer to beta = k are not used


def dominant_period(values, p, padding=64):
    """lambda/T (with its sign) of the largest peak of the transform of a series sampled with the step p, and its share."""
    n = len(values)
    k = values - np.mean(values)
    f = np.fft.fftfreq(padding * n, p)
    e = abs(np.fft.fft(k, padding * n)) ** 2 / (n * np.sum(abs(k) ** 2))
    i = np.argmax(e)
    return f[i], e[i]


def random_assignment(hits_x, hits_y, trials=10000, seed=20261229):
    """hits[i, j]: does the series of family i agree with a guided wave of family j.  The families are permuted, the two directions
    of a family stay together.  Returns the total number of agreements of every trial."""
    g = np.random.default_rng(seed)
    n = len(hits_x)
    i = np.arange(n)
    out = np.empty(trials, int)
    for b in range(trials):
        t = g.permutation(n)
        out[b] = hits_x[i, t].sum() + hits_y[i, t].sum()
    return out


def combined_frequencies(waves, order=4):
    """l1 beta1 + l2 beta2 + ... with non-negative integers whose sum is between 1 and the order."""
    return sorted(
        {sum(c * k for c, k in zip(cc, waves)) for cc in itertools.product(range(0, order + 1), repeat=len(waves)) if 1 <= sum(cc) <= order}
    )


def explained(a, z, frequencies, p):
    """Fit z(a) = constant + sum c_m exp(2 pi i f_m a) with fixed frequencies (in units of k).  Returns the explained share of the
    variation, the same share when every point is predicted from the other ones, and the number of terms.  Frequencies which are
    equal after the folding by the sampling step p are used once."""
    kept = []
    folded = []
    for f in frequencies:
        g = np.mod(f, 1 / p)
        if all(min(abs(g - h), 1 / p - abs(g - h)) > 0.5 / (a[-1] - a[0]) for h in folded + [0.0]):
            folded.append(g)
            kept.append(f)
    M = np.column_stack([np.ones(len(a))] + [np.exp(2j * np.pi * f * a) for f in kept])
    Q, _ = np.linalg.qr(M)
    h = (abs(Q) ** 2).sum(1)
    e = z - Q @ (Q.conj().T @ z)
    v = (abs(z - z.mean()) ** 2).sum()
    n = len(a)
    return 1 - (abs(e) ** 2).sum() / v, 1 - (abs(e / (1 - h)) ** 2).sum() / (v * (n / (n - 1)) ** 2), len(kept)
