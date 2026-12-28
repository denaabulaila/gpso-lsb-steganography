"""GPSO + hybrid AES-256-GCM / RSA-2048-OAEP LSB steganography.

Reference implementation. Design choices are marked CHOICE.
"""
import hashlib
import hmac
import os
import struct

import numpy as np
from numba import njit
from scipy.ndimage import sobel, uniform_filter
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

HEADER_BYTES = 256 + 12 + 16 + 4            # C_K, IV, T, |C_M|
HEADER_BITS = 8 * HEADER_BYTES              # 2304
OAEP = padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
PARTICLES, GENERATIONS = 30, 50
WEIGHTS = (1 / 3, 1 / 3, 1 / 3)             # CHOICE: equal, not tuned
C2 = (0.03 * 255) ** 2                      # SSIM constant


# ---------------------------------------------------------------- crypto
def encrypt(message, public_key):
    key, iv = AESGCM.generate_key(256), os.urandom(12)
    ct = AESGCM(key).encrypt(iv, message, None)
    cm, tag = ct[:-16], ct[-16:]
    return public_key.encrypt(key, OAEP) + iv + tag + struct.pack('>I', len(cm)), cm


def decrypt(header, cm, private_key):
    key = private_key.decrypt(header[:256], OAEP)
    return AESGCM(key).decrypt(header[256:268], cm + header[268:284], None)


# ---------------------------------------------------------------- key-driven generator
def make_rng(stego_key, msb, label):
    """Seed bound to the key AND the 7 MSB planes, so each image gets its own stream."""
    d = hmac.new(stego_key, label + msb.tobytes(), hashlib.sha256).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(d, 'big')))


# ---------------------------------------------------------------- maps on the 7 MSB planes
def pixel_maps(m):
    """Return (imp, rob) per-pixel maps in [0,1], computed from the 7 MSB planes only.

    imp: C2/(2 var + C2), the relative expected SSIM loss of a unit change (3x3 variance).
    rob: (E + T)/2 with E = Sobel magnitude, T = 3x3 standard deviation, each divided by its maximum.
    """
    m = m.astype(np.float64)
    V = np.maximum(uniform_filter(m * m, 3, mode='nearest') - uniform_filter(m, 3, mode='nearest') ** 2, 0)
    E = np.hypot(sobel(m, 0, mode='nearest'), sobel(m, 1, mode='nearest')); T = np.sqrt(V)
    rob = 0.5 * (E / max(E.max(), 1e-12) + T / max(T.max(), 1e-12))
    return (C2 / (2 * V + C2)).ravel(), rob.ravel()


# ---------------------------------------------------------------- decoding and fitness
def decode(x, n):
    """Round to indices in the list of n free pixels and repair duplicates.

    The first component using an index keeps it. The others, in increasing index order, move to
    the next unused index (cyclic). Returns (positions, number of moved components)."""
    d = x.size
    idx = np.rint(x).astype(np.int64)
    first = np.full(n, -1, np.int64); first[idx[::-1]] = np.arange(d - 1, -1, -1)
    dup = np.flatnonzero(first[idx] != np.arange(d)); k = dup.size
    if k:
        unused = np.flatnonzero(first < 0)
        dup = dup[np.argsort(idx[dup], kind='stable')]
        o = np.arange(k)
        r = o + np.maximum.accumulate(np.searchsorted(unused, idx[dup]) - o)
        over = r >= unused.size
        if over.any():                      # wrap around to the smallest indices still unused
            left = np.ones(unused.size, bool); left[r[~over]] = False
            r[over] = np.flatnonzero(left)[:over.sum()]
        idx[dup] = unused[r]
    return idx, k


@njit(cache=True)
def evaluate(x, cost, cnt):
    """Sum of cost over the pixels decode(x) would select, and the number of moved components.

    Duplicate repair is a queue running along the index axis, so the selected SET follows from one
    pass over the occupancy counts; it equals set(decode(x, n)[0]) exactly. cnt is a work buffer."""
    n = cost.size
    cnt[:] = 0
    for j in range(x.size):
        cnt[int(np.rint(x[j]))] += 1
    q = 0; moved = x.size; s = 0.0
    for i in range(n):
        if cnt[i]:
            moved -= 1
        q += cnt[i]
        if q:
            q -= 1; s += cost[i]; cnt[i] = 1
    i = 0
    while q:                                # waiting components wrap to the smallest unused indices
        if cnt[i] == 0:
            q -= 1; s += cost[i]
        i += 1
    return s, moved


@njit(cache=True)
def _pso_update(x, v, p, g, r1, r2, hi):
    """Eq. (8) and (9) with clipping; a component that hits the boundary loses its velocity."""
    for j in range(x.size):
        u = np.float32(0.729) * v[j] + np.float32(1.494) * r1[j] * (p[j] - x[j]) + np.float32(1.494) * r2[j] * (g[j] - x[j])
        y = x[j] + u
        if y < 0:
            y = np.float32(0); u = np.float32(0)
        elif y > hi:
            y = hi; u = np.float32(0)
        x[j] = y; v[j] = u


def gpso(imp, rob, d, w, rng, P, G, use_ga, use_pso):
    """Algorithm 1. Returns decoded positions (indices into the free list) and best fitness per generation."""
    n = imp.size; hi = np.float32(n - 1); f32 = np.float32
    cost = w[0] * imp + w[1] * rob; cnt = np.empty(n, np.int32)
    X = rng.random((P, d), f32) * hi; V = np.zeros((P, d), f32)
    B = X.copy(); fb = np.full(P, np.inf); g = X[0].copy(); fg = np.inf
    r, r2 = np.empty(d, f32), np.empty(d, f32); hist = np.empty(G)
    for t in range(1, G + 1):
        for i in range(P):
            f, moved = evaluate(X[i], cost, cnt)
            f = (f + w[2] * moved) / d
            if f < fb[i]:
                fb[i] = f; B[i] = X[i]
            if f < fg:
                fg = f; g[:] = X[i]
        hist[t - 1] = fg
        if t == G:
            break
        if use_pso:
            for i in range(P):              # Eq. (8), (9); r1, r2 drawn per component
                rng.random(d, f32, r); rng.random(d, f32, r2)
                _pso_update(X[i], V[i], B[i], g, r, r2, hi)
        if use_ga and (t % 10 == 0 or not use_pso):
            # CHOICE: tournaments of size 2 on personal bests, uniform crossover,
            # offspring replace the worst half of the swarm.
            order = np.argsort(fb, kind='stable'); half = P // 2; Z = np.empty((half, d), f32)
            for k in range(half):
                a = rng.integers(0, P, 4)
                p1 = a[0] if fb[a[0]] <= fb[a[1]] else a[1]
                p2 = a[2] if fb[a[2]] <= fb[a[3]] else a[3]
                Z[k] = np.where(rng.random(d, f32) < 0.5, B[p1], B[p2]) if rng.random() < 0.8 else B[p1]
                mut = np.flatnonzero(rng.random(d, f32) < 0.1)
                Z[k, mut] = rng.random(mut.size, f32) * hi
            worst = order[::-1][:half]
            X[worst] = Z; V[worst] = 0
    return decode(g, n)[0], hist


# ---------------------------------------------------------------- layout, embed, extract
def layout(img, stego_key):
    msb = img & 254
    head = make_rng(stego_key, msb, b'header').permutation(img.size)[:HEADER_BITS]
    free = np.ones(img.size, bool); free[head] = False
    return msb, head, np.flatnonzero(free)


def body_positions(msb, free, d, stego_key, method='gpso', w=WEIGHTS, P=PARTICLES, G=GENERATIONS):
    """method: gpso, pso, ga or random (keyed random selection without a search)."""
    rng = make_rng(stego_key, msb, b'gpso')
    if method == 'random':
        return rng.permutation(free)[:d], None
    imp, rob = pixel_maps(msb)
    pos, hist = gpso(imp[free], rob[free], d, w, rng, P, G,
                     method in ('gpso', 'ga'), method in ('gpso', 'pso'))
    return free[pos], hist


def _bits(b):
    return np.unpackbits(np.frombuffer(b, np.uint8))


def embed(img, message, public_key, stego_key, **kw):
    header, cm = encrypt(message, public_key)
    msb, head, free = layout(img, stego_key)
    if 8 * len(cm) > free.size:
        raise ValueError('message too long')
    pos, hist = body_positions(msb, free, 8 * len(cm), stego_key, **kw)
    out = img.ravel().copy()
    out[head] = (out[head] & 254) | _bits(header)
    out[pos] = (out[pos] & 254) | _bits(cm)
    return out.reshape(img.shape), hist


def extract(stego, private_key, stego_key, **kw):
    msb, head, free = layout(stego, stego_key)
    flat = stego.ravel()
    header = np.packbits(flat[head] & 1).tobytes()
    n = struct.unpack('>I', header[284:])[0]
    if 8 * n > free.size:
        raise ValueError('no valid header')
    pos, _ = body_positions(msb, free, 8 * n, stego_key, **kw)
    return decrypt(header, np.packbits(flat[pos] & 1).tobytes(), private_key)


def message_bytes(rate, n_pixels):
    """Message length giving a TOTAL payload (header included) of `rate` bpp."""
    return int(rate * n_pixels) // 8 - HEADER_BYTES


def new_keypair():
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return k, k.public_key()
