# GPSO pixel selection for encrypted LSB steganography

The message is encrypted with AES-256-GCM, and the session key with RSA-2048-OAEP. The result is hidden by LSB replacement at pixels chosen by a hybrid genetic / particle swarm search (GPSO). The receiver repeats the search from the stego image and a shared key, so no positions are transmitted.

LSB replacement is easy to detect with structural steganalysis. **Do not use this code to protect real secrets.**

## Files

| File | Purpose |
|---|---|
| `gpso_stego.py` | Encryption, GPSO search, embedding, extraction |
| `evaltools.py` | PSNR, SSIM, VIF; WOW, S-UNIWARD and HILL simulators; SPAM, SPA and WS detectors |
| `test_all.py` | Correctness checks |
| `download_sample.py` | Downloads the 1,000-image sample from the BOSSbase server |
| `run_experiments.py` | Embeds and measures every image; can be stopped and resumed |
| `figdata.py`, `verify_and_time.py` | Figure data; extraction check and timing |
| `analyze.py` | Builds the tables and figures |

## Run

Numba is required. The experiments were run with Python 3.14 on Linux (WSL 2).

```
pip install -r requirements.txt
python test_all.py
python download_sample.py images 1000
python run_experiments.py images out --workers 8
python figdata.py images figdata.npz
python verify_and_time.py images timing.json 100
python analyze.py out figdata.npz tables
```

The full run takes several hours on a laptop. Payloads of 0.3 and 0.5 bpp and the ablation use the first 110 images.

## Notes

- The adaptive baselines are independent implementations with simulated optimal coding, not the authors' original code.
- Sender and receiver must use the same software versions, because the search uses floating-point arithmetic.
- The experiment scripts use a fixed demonstration key.
- BOSSbase images are not included. See Bas, Filler and Pevny, "Break our steganographic system: the ins and outs of organizing BOSS", 2011.
