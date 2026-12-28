"""Fetch a seeded random sample of BOSSbase 1.01 images by HTTP range requests. Resumable.

python download_sample.py OUT_DIR [N]
"""
import io, os, random, struct, sys, time, zipfile, zlib, urllib.request as u
from concurrent.futures import ThreadPoolExecutor, as_completed
URL = 'https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip'
out, N, WORK = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1000, 4
os.makedirs(out, exist_ok=True)

def rng(a, b, tries=30):
    for t in range(tries):
        try:
            r = u.urlopen(u.Request(URL, headers={'Range': f'bytes={a}-{b}'}), timeout=60)
            if r.status != 206: raise IOError(f'status {r.status}')
            d = r.read()
            if len(d) == b - a + 1: return d
        except Exception as e:
            err = e
        time.sleep(min(20, 1 + 2 * t))
    raise IOError(f'range {a}-{b}: {err}')

class Remote(io.RawIOBase):
    def __init__(s):
        s.n = 1671626159; s.p = 0
        s.t0 = s.n - 1500000; s.tail = b''.join(rng(a, min(a + 131071, s.n - 1)) for a in range(s.t0, s.n, 131072)); print('directory ok', flush=True)
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0):
        s.p = o if w == 0 else s.p + o if w == 1 else s.n + o; return s.p
    def read(s, k=-1):
        k = s.n - s.p if k < 0 else min(k, s.n - s.p)
        d = s.tail[s.p - s.t0:s.p - s.t0 + k] if s.p >= s.t0 else rng(s.p, s.p + k - 1)
        s.p += len(d); return d

z = zipfile.ZipFile(Remote())
infos = sorted((i for i in z.infolist() if i.filename.lower().endswith('.pgm')), key=lambda i: i.filename)
print('images in archive', len(infos), flush=True)
random.Random(2026).shuffle(infos)
pick = infos[:N]

def one(i):
    f = os.path.join(out, os.path.basename(i.filename))
    if os.path.exists(f): return 0
    d = rng(i.header_offset, i.header_offset + 30 + len(i.filename) + 200 + i.compress_size)
    nl, xl = struct.unpack('<HH', d[26:30]); s = 30 + nl + xl
    raw = d[s:s + i.compress_size]
    raw = zlib.decompress(raw, -15) if i.compress_type == 8 else raw
    if zlib.crc32(raw) != i.CRC: raise IOError('crc ' + i.filename)
    with open(f + '.part', 'wb') as h: h.write(raw)
    os.replace(f + '.part', f); return i.compress_size

t = time.time(); b = k = bad = 0
with ThreadPoolExecutor(WORK) as ex:
    for f in as_completed([ex.submit(one, i) for i in pick]):
        try: b += f.result(); k += 1
        except Exception as e: bad += 1; print('bad', e, flush=True)
        if k % 50 == 0: print(k, f'{b/1e6:.0f} MB {b/1e6/(time.time()-t):.2f} MB/s', flush=True)
print('done', k, 'bad', bad, flush=True)
