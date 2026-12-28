"""Generate stego images and per-image measurements (resumable, one .npz per image).

python run_experiments.py IMAGE_DIR OUT_DIR [--limit N] [--workers W] [--ablation N]
"""
import argparse, glob, os, sys, time, zlib
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
from PIL import Image
from multiprocessing import Pool
import gpso_stego as g
import evaltools as e

KS = bytes(range(32))                       # one shared stego key; the seed also depends on the image
RATES = (0.1, 0.2, 0.3, 0.4, 0.5)
ABL = {'no-imp': (0, .5, .5), 'no-rob': (.5, 0, .5), 'no-cap': (.5, .5, 0)}


def lsb(img, d, method, w=g.WEIGHTS):
    """Embed uniformly random bits exactly as embed() places encrypted ones (timing excluded from RSA/AES)."""
    msb, head, free = g.layout(img, KS)
    pos, hist = g.body_positions(msb, free, d - g.HEADER_BITS, KS, method=method, w=w)
    p = np.concatenate([head, pos])
    rng = np.random.default_rng(zlib.crc32(img.tobytes()) + d)
    out = img.ravel().copy(); out[p] = (out[p] & 254) | rng.integers(0, 2, d, dtype=np.uint8)
    return out.reshape(img.shape), hist, pos


def measure(img, st):
    return [e.psnr(img, st), e.ssim(img, st), e.vifp(img, st), e.spa(st), e.ws(st)]


def job(a):
    f, out, full = a
    o = os.path.join(out, os.path.basename(f)[:-4] + '.npz')
    if os.path.exists(o): return 0
    img = np.array(Image.open(f)); r = {}; t0 = time.time()
    r['spam/cover'] = e.spam(img); r['m/cover'] = [np.inf, 1, 1, e.spa(img), e.ws(img)]
    imp, rob = g.pixel_maps(img & 254); r['maps'] = [imp.mean(), rob.mean()]

    def add(name, st, dt, pos=None):
        r['spam/' + name] = e.spam(st); r['m/' + name] = measure(img, st) + [dt]
        if pos is not None: r['t/' + name] = [imp[pos].mean(), rob[pos].mean()]

    for q in RATES if full else (0.1, 0.2, 0.4):    # 0.3 and 0.5 bpp only on the ablation subset
        d = int(q * img.size) // 8 * 8
        t = time.perf_counter(); st, h, pos = lsb(img, d, 'gpso'); add(f'gpso/{q}', st, time.perf_counter() - t, pos)
        r[f'h/gpso/{q}'] = h
        t = time.perf_counter(); st, _, pos = lsb(img, d, 'random'); add(f'random/{q}', st, time.perf_counter() - t, pos)
    rng = np.random.default_rng(zlib.crc32(img.tobytes()))
    for n, c in e.COSTS.items():
        for q in (0.1, 0.2, 0.4):
            t = time.perf_counter(); st = e.simulate(img, c(img), q, rng); add(f'{n}/{q}', st, time.perf_counter() - t)
    if full:                                # ablation subset
        d = int(0.4 * img.size) // 8 * 8
        for n, w in ABL.items():
            st, h, pos = lsb(img, d, 'gpso', w); add(n + '/0.4', st, 0, pos)
        for n in ('pso', 'ga'):
            st, h, pos = lsb(img, d, n); add(n + '/0.4', st, 0, pos); r[f'h/{n}/0.4'] = h
    np.savez_compressed(o + '.tmp.npz', **{k: np.asarray(v) for k, v in r.items()})
    os.replace(o + '.tmp.npz', o)
    return time.time() - t0


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('images'); p.add_argument('out')
    p.add_argument('--limit', type=int); p.add_argument('--workers', type=int, default=8); p.add_argument('--ablation', type=int, default=110)
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(a.images, '*.pgm')))[:a.limit]
    t = time.time()
    with Pool(a.workers) as pool:
        for k, dt in enumerate(pool.imap_unordered(job, [(f, a.out, i < a.ablation) for i, f in enumerate(fs)]), 1):
            if k % 20 == 0 or k == len(fs): print(k, '/', len(fs), f'{time.time() - t:.0f}s, last {dt:.1f}s', flush=True)
