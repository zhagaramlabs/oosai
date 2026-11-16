"""Inputs for the three Haru checks (lab notes 2026-11-13), written to oosai/models/haru/work/.

    cd ../kuyil && uv run python ../oosai/eval/haru/prep.py      # needs kuyil's venv: pyarrow and Kuyil's synth

codec/indictts/   the 125 held-out IndicTTS sentences at 24 kHz, from the 48 kHz originals, with refs.tsv
codec/podcast/    40 podcast clips (20 Tamil, 20 Tanglish), 16 kHz as stored
sep/synth/        10 two-speaker dialogues built from those sentences, with the true track of each speaker
sep/real/         10 contiguous 60 s windows from 10 podcast conversations
chat/             Tamil questions spoken by Kuyil (then 12 s of silence), an English control, and a voice clip
"""
import csv, json, random, subprocess, sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

KUYIL = Path(__file__).resolve().parents[3] / "kuyil"
PODCAST = Path.home() / "Downloads/tamil-audio"
OUT = Path(__file__).resolve().parents[2] / "models/haru/work"
sys.path.insert(0, str(KUYIL))
random.seed(0)


def originals(ids):
    """id -> 48 kHz float audio from the IndicTTS parquet, via Kuyil's manifest."""
    src = {}
    for line in open(KUYIL / "data/indictts/manifest.jsonl"):
        r = json.loads(line)
        if r["id"] in ids:
            shard, row = r["source"].split(" ")[0].split("#")
            src.setdefault(shard, {})[int(row)] = r["id"]
    out = {}
    for shard, rows in src.items():
        table = pq.read_table(KUYIL / "data/indictts_ta/data" / shard).to_pylist()
        for row, uid in rows.items():
            y, sr = sf.read(__import__("io").BytesIO(table[row]["audio"]["bytes"]))
            assert sr == 48000, sr
            out[uid] = y if y.ndim == 1 else y.mean(1)
    return out


def rms(y, level=0.05):
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * level


test = [r for r in csv.reader(open(KUYIL / "data/eval/5m-s42/orig/test.tsv"), delimiter="\t")]  # id, wav, text
voice = {r[0]: ("female" if "/female-" in r[1] else "male") for r in test}
audio48 = originals({r[0] for r in test})

# Check 1: codec round trip.
d = OUT / "codec/indictts"; d.mkdir(parents=True, exist_ok=True)
with open(d / "refs.tsv", "w") as f:
    for uid, _, text in test:
        sf.write(d / f"{uid}.wav", resample_poly(audio48[uid], 1, 2), 24000, subtype="PCM_16")
        f.write(f"{uid}\t{text}\n")
tags = {r["source_id"]: r["language_style"] for r in csv.DictReader(open(PODCAST / "clean_speech_dataset/source_tags.csv"))}
chunks = list(csv.DictReader(open(PODCAST / "clean_speech_dataset/segments_manifest.csv")))
d = OUT / "codec/podcast"; d.mkdir(parents=True, exist_ok=True)
for style in ("tamil", "tanglish"):
    pool = [c for c in chunks if tags.get(c["source_id"]) == style and 5 <= float(c["duration_sec"]) <= 12]
    for c in random.sample(pool, 20):
        (d / f"{style}-{c['chunk_id']}.wav").write_bytes((PODCAST / c["file_path"]).read_bytes())

# Check 3a: synthetic dialogues with known tracks (female = A, male = B), turns overlapping or gapping by up to 0.6 s.
d = OUT / "sep/synth"; d.mkdir(parents=True, exist_ok=True)
by = {v: [r for r in test if voice[r[0]] == v] for v in ("female", "male")}
refs = {}
for k in range(10):
    turns, t, tracks, text = [], 0.0, {"A": [], "B": []}, {"A": [], "B": []}
    fem, mal = random.sample(by["female"], 4), random.sample(by["male"], 4)
    for i in range(8):
        uid, _, txt = (fem if i % 2 == 0 else mal)[i // 2]
        side = "A" if i % 2 == 0 else "B"
        y = rms(resample_poly(audio48[uid], 1, 3))
        start = max(0.0, t + random.uniform(-0.6, 0.6)) if i else 0.0
        tracks[side].append((int(start * 16000), y)); text[side].append(txt)
        t = start + len(y) / 16000
    n = int(t * 16000) + 1
    truth = {s: np.zeros(n) for s in "AB"}
    for s in "AB":
        for at, y in tracks[s]:
            truth[s][at : at + len(y)] += y
    sf.write(d / f"d{k:02d}.wav", truth["A"] + truth["B"], 16000, subtype="PCM_16")
    for s in "AB":
        sf.write(d / f"d{k:02d}_{s}.wav", truth[s], 16000, subtype="PCM_16")
    refs[f"d{k:02d}"] = {s: " ".join(text[s]) for s in "AB"}
json.dump(refs, open(d / "refs.json", "w"), ensure_ascii=False, indent=1)

# Check 3b: real conversation, the first 60 s run of back-to-back clips after the first 5 minutes.
d = OUT / "sep/real"; d.mkdir(parents=True, exist_ok=True)
per = {}
for c in chunks:
    per.setdefault(c["source_id"], []).append(c)
picked = {"tamil": 0, "tanglish": 0}
for sid in random.sample(sorted(per), len(per)):
    style = tags.get(sid)
    if style not in picked or picked[style] == 5:
        continue
    run = []
    for c in per[sid]:
        if float(c["start_sec"]) < 300:
            continue
        run = run if run and abs(float(run[-1]["end_sec"]) - float(c["start_sec"])) < 1e-3 else []
        run.append(c)
        if sum(float(x["duration_sec"]) for x in run) >= 60:
            y = np.concatenate([sf.read(PODCAST / x["file_path"])[0] for x in run])[: 60 * 16000]
            sf.write(d / f"{style}-{sid}.wav", y, 16000, subtype="PCM_16")
            picked[style] += 1
            break

# Check 2: Tamil questions in Kuyil's male voice, then 12 s for Haru to answer; an English control; a voice clip.
from synth import load
speak, _ = load(KUYIL / "data/runs/5m-s42/best.pt")
d = OUT / "chat"; d.mkdir(parents=True, exist_ok=True)
questions = {
    "q1": "வணக்கம்! நீங்க எப்படி இருக்கீங்க?",
    "q2": "உங்க பேர் என்ன? நீங்க எந்த ஊரு?",
    "q3": "இன்னைக்கு சென்னையில ரொம்ப மழை. உங்க ஊர்ல எப்படி இருக்கு?",
    "q4": "எனக்கு ஒரு நல்ல தமிழ் படம் சொல்லுங்க.",
    "q5": "நேத்து நான் ஒரு புது வேலைக்கு சேர்ந்தேன்.",
    "q6": "Weekend-ல என்ன plan பண்ணியிருக்கீங்க?",
}
silence = np.zeros(12 * 24000)
for name, text in questions.items():
    sf.write(d / f"{name}.wav", np.concatenate([resample_poly(speak(text, "male"), 3, 2), silence]), 24000, subtype="PCM_16")
json.dump(questions, open(d / "questions.json", "w"), ensure_ascii=False, indent=1)
subprocess.run(["say", "-o", str(d / "en.aiff"), "Hi! How are you doing today? What did you do this weekend?"], check=True)
y, sr = sf.read(d / "en.aiff")
sf.write(d / "en.wav", np.concatenate([resample_poly(y, 24000, sr), silence]), 24000, subtype="PCM_16")
(d / "en.aiff").unlink()
fem = [r[0] for r in by["female"]][:3]  # the IndicTTS female speaker, about 15-25 s: a licensed test voice, never shipped
sf.write(d / "voice.wav", np.concatenate([resample_poly(audio48[u], 1, 2) for u in fem]), 24000, subtype="PCM_16")
print({p.name: len(list(p.rglob("*.wav"))) for p in OUT.iterdir()}, picked)
