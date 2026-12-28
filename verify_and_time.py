"""Full-pipeline extraction check (real AES/RSA) and single-process timing.

python verify_and_time.py IMAGE_DIR OUT.json [n_images]
"""
import glob, json, os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
from PIL import Image
from multiprocessing import Pool
from cryptography.exceptions import InvalidTag
import gpso_stego as g
import evaltools as e

KS = bytes(range(32)); SK, PK = g.new_keypair()     # shared with workers by fork


def check(f):
    im = np.array(Image.open(f)); msg = os.urandom(g.message_bytes(0.4, im.size))
    st, _ = g.embed(im, msg, PK, KS)
    ok = g.extract(st, SK, KS) == msg
    try: g.extract(st, SK, b'\1' * 32); rejected = False
    except (ValueError, InvalidTag): rejected = True
    return ok, rejected


def ms(f, k):
    f(); t = []
    for _ in range(k):
        a = time.perf_counter(); f(); t.append((time.perf_counter() - a) * 1e3)
    return float(np.median(t))


if __name__ == '__main__':
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    fs = sorted(glob.glob(os.path.join(sys.argv[1], '*.pgm')))[:n]; R = {}
    im = np.array(Image.open(fs[0])); msg = os.urandom(g.message_bytes(0.4, im.size)); key, iv = os.urandom(32), os.urandom(12)
    header, cm = g.encrypt(msg, PK); msb, head, free = g.layout(im, KS); pos, _ = g.body_positions(msb, free, 8 * len(cm), KS)
    bits = np.unpackbits(np.frombuffer(cm, np.uint8))
    def put():
        o = im.ravel().copy(); o[pos] = (o[pos] & 254) | bits; return o
    st = put().reshape(im.shape)
    R['aes'] = ms(lambda: g.AESGCM(key).encrypt(iv, msg, None), 200)
    R['rsa_enc'] = ms(lambda: PK.encrypt(key, g.OAEP), 200)
    R['rsa_dec'] = ms(lambda: SK.decrypt(header[:256], g.OAEP), 50)
    R['layout'] = ms(lambda: g.layout(im, KS), 10)
    R['gpso'] = ms(lambda: g.body_positions(msb, free, 8 * len(cm), KS), 5)
    R['random'] = ms(lambda: g.body_positions(msb, free, 8 * len(cm), KS, method='random'), 20)
    R['lsb'] = ms(put, 50)
    R['quality'] = ms(lambda: (e.psnr(im, st), e.ssim(im, st), e.vifp(im, st)), 5)
    with Pool(8) as p: r = p.map(check, fs, 1)
    R['checked'] = len(r); R['extracted'] = sum(a for a, _ in r); R['wrong_key_rejected'] = sum(b for _, b in r)
    json.dump(R, open(sys.argv[2], 'w'), indent=1); print(json.dumps(R, indent=1))
