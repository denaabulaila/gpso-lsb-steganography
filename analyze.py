"""Turn per-image measurements into LaTeX tables, figures and results.json.

python analyze.py RESULT_DIR FIGDATA.npz OUT_DIR
"""
import glob, json, os, sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
from multiprocessing import Pool
import evaltools as e

NAMES = {'WOW': 'WOW', 'S-UNIWARD': 'S-UNIWARD', 'HILL': 'HILL', 'random': 'Random LSB', 'gpso': 'Proposed'}
SPLITS = 10
_D = {}


def init(res):
    fs = sorted([f for f in glob.glob(os.path.join(res, '*.npz')) if '.tmp' not in f])
    Z = [np.load(f) for f in fs]
    for k in Z[0].files:
        if k.startswith(('spam/', 'm/')):
            r = [z[k] for z in Z if k in z.files]
            if len(r) == len(Z): _D[k] = np.array(r)


def pe(a):
    det, name, seed = a
    n = len(_D['m/cover']); p = np.random.default_rng(1000 + seed).permutation(n); tr, te = p[:n // 2], p[n // 2:]
    if det == 'SPAM':
        v = e.ensemble_pe(_D['spam/cover'], _D['spam/' + name], tr, te, np.random.default_rng(seed))
    else:                                   # threshold fixed on the training half
        j = 3 if det == 'SPA' else 4
        c, s = _D['m/cover'][:, j], _D['m/' + name][:, j]
        th = np.unique(np.r_[c[tr], s[tr]])
        err = [(np.mean(c[tr] > t) + np.mean(s[tr] <= t)) / 2 for t in th]
        t = th[int(np.argmin(err))]; v = (np.mean(c[te] > t) + np.mean(s[te] <= t)) / 2
    return a, float(v)


if __name__ == '__main__':
    res, _, out = sys.argv[1:4]; os.makedirs(out + '/figures', exist_ok=True)
    init(res); fs = sorted([f for f in glob.glob(os.path.join(res, '*.npz')) if '.tmp' not in f]); n = len(fs); R = {'images': n}
    print('images', n)
    M = lambda k: _D['m/' + k].mean(0)
    pm = lambda v: f'{np.mean(v):.3f} $\\pm$ {np.std(v, ddof=1):.3f}'

    jobs = [(d, f'{m}/{q}', s) for d in ('SPAM', 'SPA', 'WS') for m in NAMES for q in (0.1, 0.2, 0.4) for s in range(SPLITS)]
    P = {}
    with Pool(8, init, (res,)) as pool:
        for (d, k, s), v in pool.imap_unordered(pe, jobs, 4): P.setdefault((d, k), []).append(v)
    R['pe'] = {f'{d} {k}': [float(np.mean(v)), float(np.std(v, ddof=1))] for (d, k), v in P.items()}

    with open(out + '/tab_security.tex', 'w') as f:
        for d in ('SPAM', 'SPA', 'WS'):
            for q in (0.1, 0.2, 0.4):
                f.write(' & '.join([d if q == 0.1 else '', str(q)] + [pm(P[d, f'{m}/{q}']) for m in NAMES]) + ' \\\\\n')
            if d != 'WS': f.write('\\midrule\n')
    with open(out + '/tab_compare.tex', 'w') as f:
        for m, nm in NAMES.items():
            a = M(m + '/0.4'); R['compare ' + m] = a.tolist()
            f.write(f'{nm} & {a[0]:.2f} & {a[1]:.5f} & {a[2]:.4f} & {pm(P["SPAM", m + "/0.4"])} & {pm(P["SPA", m + "/0.4"])} \\\\\n')

    # ablation subset
    A = [np.load(f) for f in fs]; A = [z for z in A if 't/pso/0.4' in z.files]; R['ablation images'] = len(A)
    with open(out + '/tab_quality.tex', 'w') as f:
        for q in (0.1, 0.2, 0.3, 0.4, 0.5):
            a, b = (np.mean([z[f'm/{k}/{q}'] for z in A], 0) for k in ('gpso', 'random'))
            f.write(f'{q} & {48.1308 - 10 * np.log10(q / 2):.2f} & {a[0]:.2f} & {b[0]:.2f} & {a[1]:.5f} & {b[1]:.5f} & {a[2]:.4f} & {b[2]:.4f} \\\\\n')
            R[f'quality {q}'] = dict(gpso=a.tolist(), random=b.tolist())
    base = np.mean([z['maps'] for z in A], 0)
    with open(out + '/tab_ablation.tex', 'w') as f:
        for k, nm in (('random', 'Random positions (no search)'), ('pso', 'PSO only'), ('ga', 'GA only'), ('gpso', 'GPSO, equal weights'),
                      ('no-imp', r'GPSO, $w_1=0$'), ('no-rob', r'GPSO, $w_2=0$'), ('no-cap', r'GPSO, $w_3=0$')):
            t = np.array([z[f't/{k}/0.4'] for z in A]); m = np.array([z[f'm/{k}/0.4'] for z in A]).mean(0)
            R['ablation ' + k] = dict(terms=t.mean(0).tolist(), m=m.tolist())
            f.write(f'{nm} & {t[:, 0].mean():.4f} & {t[:, 1].mean():.4f} & {m[0]:.2f} & {m[1]:.5f} & {m[3]:.3f} \\\\\n')
    R['map means'] = base.tolist()

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'serif'})
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    for k, nm, ls, col in (('gpso', 'GPSO', '-', '#2a5caa'), ('pso', 'PSO only', '--', '#c8553d'), ('ga', 'GA only', ':', '#3c8d5a')):
        h = np.array([z[f'h/{k}/0.4'] for z in A]).mean(0); R['conv ' + k] = [h[0], h[9], h[-1]]
        ax.plot(range(1, 51), h, ls, label=nm, color=col, lw=1.6)
    ax.set_xlabel('Generation'); ax.set_ylabel('Mean best fitness'); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out + '/figures/convergence.pdf'); plt.close(fig)

    z = np.load(sys.argv[2]); img, st = z['cover'], z['stego']; R['example'] = str(z['name']); R['bands'] = z['bands'].tolist()
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.9))
    ax[0].imshow(img, cmap='gray', vmin=0, vmax=255); ax[1].imshow(img != st, cmap='gray', interpolation='nearest')
    ax[2].stairs(np.bincount(img.ravel(), minlength=256), color='#2a5caa', lw=.8, label='cover')
    ax[2].stairs(np.bincount(st.ravel(), minlength=256), color='#c8553d', lw=.8, ls='--', label='stego')
    ax[2].legend(frameon=False, fontsize=6); ax[2].set_yticks([]); ax[2].set_xlabel('Gray level', fontsize=7); ax[2].tick_params(labelsize=6)
    for a, t in zip(ax, '(a) (b) (c)'.split()): a.set_title(t, fontsize=8)
    for a in ax[:2]: a.axis('off')
    fig.tight_layout(); fig.savefig(out + '/figures/visual.pdf', dpi=300); plt.close(fig)
    json.dump(R, open(out + '/results.json', 'w'), indent=1); print(json.dumps(R, indent=1))
