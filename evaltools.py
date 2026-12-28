"""Quality metrics, adaptive baselines, and steganalyzers."""
import numpy as np
from scipy.ndimage import convolve, correlate, gaussian_filter, uniform_filter
from scipy.signal import fftconvolve


# ---------------------------------------------------------------- quality
def psnr(c, s):
    e = np.mean((c.astype(float) - s.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / e) if e else np.inf


def ssim(c, s):
    c, s = c.astype(float), s.astype(float)
    g = lambda a: gaussian_filter(a, 1.5, truncate=3.5)      # 11x11 window
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mc, ms = g(c), g(s)
    vc, vs, cv = g(c * c) - mc * mc, g(s * s) - ms * ms, g(c * s) - mc * ms
    m = (2 * mc * ms + C1) * (2 * cv + C2) / ((mc * mc + ms * ms + C1) * (vc + vs + C2))
    return m[5:-5, 5:-5].mean()


def vifp(ref, dist, sn=2.0):
    """Pixel-domain multi-scale VIF."""
    ref, dist = ref.astype(float), dist.astype(float); num = den = 0.0
    for scale in range(4):
        N = 2 ** (4 - scale) + 1; r = N // 2
        g = lambda a: gaussian_filter(a, N / 5.0, radius=r)[r:-r, r:-r]
        if scale:
            ref, dist = g(ref)[::2, ::2], g(dist)[::2, ::2]
        m1, m2 = g(ref), g(dist)
        s1 = np.maximum(g(ref * ref) - m1 * m1, 0); s2 = np.maximum(g(dist * dist) - m2 * m2, 0)
        s12 = g(ref * dist) - m1 * m2
        k = s12 / (s1 + 1e-10); sv = s2 - k * s12
        k = np.where(s1 < 1e-10, 0, k); sv = np.where(s1 < 1e-10, s2, sv); s1 = np.where(s1 < 1e-10, 0, s1)
        k = np.where(s2 < 1e-10, 0, k); sv = np.where(s2 < 1e-10, 0, sv)
        sv = np.where(k < 0, s2, sv); k = np.maximum(k, 0); sv = np.maximum(sv, 1e-10)
        num += np.log10(1 + k * k * s1 / (sv + sn)).sum(); den += np.log10(1 + s1 / sn).sum()
    return num / den if den else 1.0


# ---------------------------------------------------------------- adaptive baselines (optimal simulator)
_H = np.array([-0.0544158422, 0.3128715909, -0.6756307363, 0.5853546837, 0.0158291053, -0.2840155430,
               -0.0004724846, 0.1287474266, 0.0173693010, -0.0440882539, -0.0139810279, 0.0087460940,
               0.0048703530, -0.0003917404, -0.0006754494, -0.0001174768])        # Daubechies-8 high pass
_L = (-1.0) ** np.arange(16) * _H[::-1]
_BANK = [np.outer(_L, _H), np.outer(_H, _L), np.outer(_H, _H)]
_KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], float)


def _wavelet_cost(img, combine):
    """Residual with each filter, then correlation with |filter|; full convolutions keep it centred."""
    x = np.pad(img.astype(float), 16, mode='symmetric'); rho = 0
    for F in _BANK:
        R = np.abs(fftconvolve(x, F))
        rho = rho + combine(lambda A: fftconvolve(A, np.abs(F)[::-1, ::-1])[31:-31, 31:-31], R)
    return rho


def cost_suniward(img):
    return _wavelet_cost(img, lambda corr, R: corr(1 / (R + 1)))


def cost_wow(img):
    return _wavelet_cost(img, lambda corr, R: 1 / np.maximum(corr(R), 1e-10))


def cost_hill(img):
    R = np.abs(convolve(img.astype(float), _KB, mode='reflect'))
    return uniform_filter(1 / (uniform_filter(R, 3, mode='reflect') + 1e-10), 15, mode='reflect')


COSTS = {'WOW': cost_wow, 'S-UNIWARD': cost_suniward, 'HILL': cost_hill}


def simulate(img, rho, rate, rng):
    """Ternary +-1 embedding at the rate-distortion bound (payload in bits = rate * pixels)."""
    rho = np.minimum(np.nan_to_num(rho, nan=1e10, posinf=1e10), 1e10)
    target = rate * img.size
    # wet costs for changes leaving [0,255]
    rp, rm = np.where(img == 255, 1e10, rho), np.where(img == 0, 1e10, rho)

    def probs(l):
        a, b = np.exp(-l * rp), np.exp(-l * rm); z = 1 + a + b
        return a / z, b / z

    def H(l):
        a, b = probs(l); c = 1 - a - b
        return -sum((q * np.log2(np.maximum(q, 1e-300))).sum() for q in (a, b, c))

    lo, hi = 0.0, 1.0 / np.median(rho)
    while H(hi) > target:
        lo, hi = hi, hi * 2
    for _ in range(40):
        m = (lo + hi) / 2
        if H(m) > target: lo = m
        else: hi = m
    a, b = probs(hi); u = rng.random(img.shape)
    return (img.astype(int) + (u < a) - ((u >= a) & (u < a + b))).astype(np.uint8)


# ---------------------------------------------------------------- SPAM-686
def _markov(D, T, dy, dx):
    """Second-order Markov transition matrix of clipped differences D along (dy, dx)."""
    H, W = D.shape; B = 2 * T + 1
    y0, y1, x0, x1 = max(0, -2 * dy), min(H, H - 2 * dy), max(0, -2 * dx), min(W, W - 2 * dx)
    a, b, c = (D[y0 + k * dy:y1 + k * dy, x0 + k * dx:x1 + k * dx] for k in range(3))
    C = np.bincount(((a * B + b) * B + c).ravel(), minlength=B ** 3).reshape(B, B, B).astype(float)
    return C / np.maximum(C.sum(2, keepdims=True), 1)


def spam(img, T=3):
    x = img.astype(np.int64); B = 2 * T + 1; out = []
    for dirs in (((0, 1), (0, -1), (1, 0), (-1, 0)), ((1, 1), (-1, -1), (1, -1), (-1, 1))):
        F = np.zeros((B, B, B))
        for dy, dx in dirs:
            H, W = x.shape
            ys, ye, xs, xe = max(0, -dy), min(H, H - dy), max(0, -dx), min(W, W - dx)
            D = np.clip(x[ys:ye, xs:xe] - x[ys + dy:ye + dy, xs + dx:xe + dx], -T, T) + T
            F += _markov(D, T, dy, dx)
        out.append(F.ravel() / 4)
    return np.concatenate(out).astype(np.float32)


# ---------------------------------------------------------------- structural detectors (estimated rate)
def spa(img):
    """Sample pair analysis (Dumitrescu et al.) on horizontal and vertical pairs."""
    x = img.astype(int)
    u = np.concatenate([x[:, :-1].ravel(), x[:-1].ravel()]); v = np.concatenate([x[:, 1:].ravel(), x[1:].ravel()])
    X = np.sum(((v % 2 == 0) & (u < v)) | ((v % 2 == 1) & (u > v)))
    Y = np.sum(((v % 2 == 0) & (u > v)) | ((v % 2 == 1) & (u < v)))
    Z = np.sum(u == v); W = np.sum((u // 2 == v // 2) & (u != v)); V = Y - W; P = u.size
    a, b, c = (W + Z) / 2, 2 * X - P, Y - X
    if a == 0: return 0.0
    disc = b * b - 4 * a * c
    r = np.array([(-b + np.sqrt(max(disc, 0))) / (2 * a), (-b - np.sqrt(max(disc, 0))) / (2 * a)])
    return float(r[np.argmin(np.abs(r))])


def ws(img):
    """Weighted stego-image estimator with the 3x3 KB predictor and variance weights (Ker & Boehme)."""
    s = img.astype(float); sb = (img ^ 1).astype(float)
    K = np.array([[-1, 2, -1], [2, 0, 2], [-1, 2, -1]], float) / 4
    pred = correlate(s, K, mode='reflect')
    N8 = np.ones((3, 3)); N8[1, 1] = 0
    m = correlate(s, N8, mode='reflect') / 8; var = correlate(s * s, N8, mode='reflect') / 8 - m * m
    w = 1 / (5 + np.maximum(var, 0)); w /= w.sum()
    return float(2 * np.sum(w * (s - sb) * (s - pred)))


# ---------------------------------------------------------------- classifiers
def pe_threshold(c, s):
    """Minimum average error of a single threshold on a scalar statistic (stego larger)."""
    v = np.concatenate([c, s]); y = np.r_[np.zeros(len(c)), np.ones(len(s))]
    o = np.argsort(v, kind='stable'); v, y = v[o], y[o]
    fa = 1 - np.cumsum(1 - y) / len(c); md = np.cumsum(y) / len(s)
    ok = np.r_[v[1:] != v[:-1], True]
    return float(min(0.5, ((fa + md) / 2)[ok].min()))


def ensemble_pe(C, S, tr, te, rng, L=101, dsub=200):
    """FLD ensemble (Kodovsky et al.): random subspaces, bootstrap, majority vote; PE on the test pairs."""
    X = np.vstack([C[tr], S[tr]]).astype(np.float64); mu, sd = X.mean(0), X.std(0)
    keep = np.flatnonzero(sd > 1e-9)
    z = lambda A: (A[:, keep] - mu[keep]) / sd[keep]
    c, s, ct, st = z(C[tr]), z(S[tr]), z(C[te]), z(S[te]); n = len(tr)
    dsub = min(dsub, keep.size); vc = np.zeros(len(te)); vs = np.zeros(len(te))
    for _ in range(L):
        f = rng.choice(keep.size, dsub, replace=False); b = rng.integers(0, n, n)
        a0, a1 = c[b][:, f], s[b][:, f]; m0, m1 = a0.mean(0), a1.mean(0)
        Sw = np.cov(a0.T, bias=True) + np.cov(a1.T, bias=True)
        w = np.linalg.solve(Sw + 1e-3 * np.trace(Sw) / dsub * np.eye(dsub), m1 - m0)
        p0, p1 = a0 @ w, a1 @ w
        v = np.concatenate([p0, p1]); y = np.r_[np.zeros(n), np.ones(n)]; o = np.argsort(v); yo = y[o]
        k = np.argmin((1 - np.cumsum(1 - yo) / n) + np.cumsum(yo) / n); t = v[o][k]
        vc += ct[:, f] @ w > t; vs += st[:, f] @ w > t
    return pe_threshold(vc, vs)
