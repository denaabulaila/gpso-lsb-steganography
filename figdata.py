"""Positions chosen by GPSO: one example image and the spread over image bands for 40 images.

python figdata.py IMAGE_DIR OUT.npz
"""
import glob, os, sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
from PIL import Image
from multiprocessing import Pool
import run_experiments as rx


def one(f):
    im = np.array(Image.open(f)); st, _, p = rx.lsb(im, int(.4 * im.size) // 8 * 8, 'gpso')
    return im, st, np.bincount(p // im.shape[1] * 8 // im.shape[0], minlength=8) / p.size


if __name__ == '__main__':
    fs = sorted(glob.glob(os.path.join(sys.argv[1], '*.pgm')))[:40]
    with Pool(4) as pool: r = pool.map(one, fs, 1)
    np.savez_compressed(sys.argv[2], cover=r[0][0], stego=r[0][1], name=os.path.basename(fs[0])[:-4], bands=np.mean([x[2] for x in r], 0))
    print(np.round(np.mean([x[2] for x in r], 0), 4))
