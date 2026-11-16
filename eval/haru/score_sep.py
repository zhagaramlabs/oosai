"""Score check 3 (after separate.py), then run eval/run_asr.py on the two manifests it writes.

    models/haru/.venv/bin/python eval/haru/score_sep.py

Synthetic dialogues: how well each separated track's loudness over time follows the true speaker's (correlation
of 50 ms RMS envelopes, best of the two pairings; waveform SI-SDR doesn't apply, since the model regenerates the
speech rather than filtering it), and
manifests of the true and the separated tracks with each speaker's text, for a word/character error check.
Real windows: how often both tracks are active at once, and how much each track speaks. A listening file of
4 real windows: 20 s of the mix, then each separated track.
"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

WORK = Path(__file__).resolve().parents[2] / "models/haru/work"
OUT = WORK / "out"
read = lambda p: sf.read(p, dtype="float32")[0]
to16 = lambda y: resample_poly(y, 2, 3).astype(np.float32)


def envelope(y, sr=16000, hop=0.05):
    h = int(sr * hop)
    return np.sqrt(np.mean(y[: len(y) // h * h].reshape(-1, h) ** 2, 1))


def corr(est, ref):
    a, b = envelope(est), envelope(ref); n = min(len(a), len(b))
    return float(np.corrcoef(a[:n], b[:n])[0, 1])


def manifest(name, rows):
    d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    with open(d / "test.tsv", "w") as f:
        for uid, y, ref in rows:
            sf.write(d / f"{uid}.wav", y, 16000, subtype="PCM_16")
            f.write(f"{uid}\t{(d / f'{uid}.wav').resolve()}\t{ref}\n")


refs = json.load(open(WORK / "sep/synth/refs.json"))
truth_rows, sep_rows, scores = [], [], {}
for d, text in refs.items():
    if not (WORK / f"sep/synth/sep_out/{d}_0.wav").exists():
        continue  # over the 120 s window
    true = {s: read(WORK / f"sep/synth/{d}_{s}.wav") for s in "AB"}
    est = [to16(read(WORK / f"sep/synth/sep_out/{d}_{i}.wav")) for i in (0, 1)]
    straight = corr(est[0], true["A"]) + corr(est[1], true["B"])
    crossed = corr(est[1], true["A"]) + corr(est[0], true["B"])
    pair = {"A": est[0], "B": est[1]} if straight >= crossed else {"A": est[1], "B": est[0]}
    scores[d] = {s: round(corr(pair[s], true[s]), 2) for s in "AB"} | {"leak": round(corr(pair["A"], true["B"]), 2)}
    for s in "AB":
        truth_rows.append((f"{d}_{s}", true[s], text[s])); sep_rows.append((f"{d}_{s}", pair[s], text[s]))
manifest("sep_synth_truth", truth_rows); manifest("sep_synth_sep", sep_rows)
vals = [x[s] for x in scores.values() for s in "AB"]
print("synthetic: envelope correlation with the right speaker (A, B) and with the wrong one (leak):", scores)
print(f"synthetic: right speaker median {np.median(vals):.2f}, worst {min(vals):.2f} over {len(vals)} tracks; "
      f"wrong speaker median {np.median([x['leak'] for x in scores.values()]):.2f}")


def activity(y, sr=24000, hop=0.1):
    frames = len(y) // int(sr * hop)
    e = np.array([np.mean(y[i * int(sr * hop) : (i + 1) * int(sr * hop)] ** 2) for i in range(frames)])
    return e > max(e.max(), 1e-12) * 10 ** (-35 / 10)  # active: within 35 dB of the track's loudest 100 ms


listen = []
for k, f in enumerate(sorted((WORK / "sep/real").glob("*.wav"))):
    t = [read(WORK / f"sep/real/sep_out/{f.stem}_{i}.wav") for i in (0, 1)]
    a = [activity(x) for x in t]
    n = min(map(len, a)); a0, a1 = a[0][:n], a[1][:n]
    either = (a0 | a1).sum()
    print(f"real {f.stem}: track 0 active {a0.mean():.0%}, track 1 {a1.mean():.0%}, "
          f"both at once {(a0 & a1).sum() / max(either, 1):.0%} of speech")
    if k % 3 == 0 and len(listen) < 12:
        mix = resample_poly(read(f), 3, 2)[: 20 * 24000]
        listen += [mix, np.zeros(12000), t[0][: 20 * 24000], np.zeros(12000), t[1][: 20 * 24000], np.zeros(24000)]
sf.write(OUT / "listen_separation.wav", np.concatenate(listen), 24000, subtype="PCM_16")
print("listening file:", OUT / "listen_separation.wav")
