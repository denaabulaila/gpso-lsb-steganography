"""Correctness checks. Usage: python test_all.py [folder of PGM images [image number]]"""
import glob, os, sys, time
import numpy as np
from PIL import Image
from cryptography.exceptions import InvalidTag
import gpso_stego as g
import evaltools as e

files = sorted(glob.glob(os.path.join(sys.argv[1], '*.pgm'))) if len(sys.argv) > 1 else []
k0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
files = files[k0:k0 + 1]
if files:
    imgs = [np.array(Image.open(f)) for f in files]
else:
    r = np.random.default_rng(0)
    from scipy.ndimage import gaussian_filter
    imgs = [np.clip(128 + 900 * gaussian_filter(r.normal(size=(512, 512)), 8) + r.normal(0, 2, (512, 512)), 0, 255).astype(np.uint8)]
sk, pk = g.new_keypair(); KS = b'k' * 32
N = imgs[0].size

# db8 bank is orthonormal
assert abs(e._H.sum()) < 1e-6 and abs((e._H ** 2).sum() - 1) < 1e-6
assert all(abs(np.dot(e._H[2 * k:], e._H[:16 - 2 * k])) < 1e-6 for k in range(1, 8))
print('filters ok', flush=True)

# duplicate repair: always distinct, and identical to a slow sequential version
rr = np.random.default_rng(3)
for n, d in ((10, 10), (50, 40), (1000, 700)):
    for _ in range(200):
        x = rr.random(d) ** 2 * (n - 1); pos, k = g.decode(x, n)
        i = np.rint(x).astype(int); first = {}
        for j, v in enumerate(i): first.setdefault(int(v), j)
        used = set(first); ref = {j: v for v, j in first.items()}; over = []
        for j in sorted((j for j in range(d) if j not in ref), key=lambda j: i[j]):
            q = i[j]
            while q in used and q < n: q += 1
            if q >= n: over.append(j); continue
            used.add(int(q)); ref[j] = int(q)
        for j in over:
            q = min(set(range(n)) - used); used.add(q); ref[j] = q
        w = rr.random(n); s, k2 = g.evaluate(x, w, np.empty(n, np.int32))
        assert k2 == k and abs(s - w[pos].sum()) < 1e-9
        assert len(set(pos)) == d and [ref[j] for j in range(d)] == list(pos) and k == d - len(first)
print('duplicate repair ok', flush=True)
g.embed(imgs[0], b'x' * 100, pk, KS, G=2)       # compile
for im in imgs:
    for rate in (0.1, 0.5):
        msg = os.urandom(g.message_bytes(rate, N)); t = time.time()
        st, h = g.embed(im, msg, pk, KS); t1 = time.time() - t
        assert g.extract(st, sk, KS) == msg
        assert abs(int(st.max()) - int(im.max())) <= 1 and np.abs(st.astype(int) - im).max() == 1
        ch = np.mean(st != im)
        assert abs(ch - rate / 2) < 0.02 * rate + 0.001, ch
        try:
            g.extract(st, sk, b'z' * 32); raise SystemExit('wrong key accepted')
        except (ValueError, InvalidTag):
            pass
        print(f'rate {rate}: roundtrip ok, wrong key rejected, change rate {ch:.4f}, psnr {e.psnr(im, st):.2f} '
              f'(theory {48.1308 - 10 * np.log10(rate / 2):.2f}), ssim {e.ssim(im, st):.5f} vif {e.vifp(im, st):.4f} '
              f'time {t1:.2f}s fitness {h[0]:.5f}->{h[-1]:.5f}  spa {e.spa(im):.3f}->{e.spa(st):.3f} ws {e.ws(im):.3f}->{e.ws(st):.3f}')

rng = np.random.default_rng(1)
for n, f in e.COSTS.items():
    im = imgs[0]; rho = f(im); assert rho.shape == im.shape and (rho > 0).all()
    fl = f(im[::-1, ::-1])[::-1, ::-1]          # alignment: costs must rotate with the image
    st = e.simulate(im, rho, 0.4, rng)
    print(n, 'change rate %.4f' % np.mean(st != im), 'psnr %.2f' % e.psnr(im, st),
          'rotation error %.1e' % np.median(np.abs(fl / rho - 1)))
F = e.spam(imgs[0]); assert F.shape == (686,)
a = e.simulate(imgs[0], np.ones(imgs[0].shape), 1.0, rng)
print('uniform-cost change rate at 1 bpp %.4f (theory 0.2271)' % np.mean(a != imgs[0]))
print('ALL OK')
