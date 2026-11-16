"""Checks 1 and 2 on a Mac (MLX): Haru's codec round trip on Tamil, and Haru-4B answering Tamil questions.

    models/haru/.venv/bin/python eval/haru/run_mac.py

Writes 16 kHz audio and run_asr.py manifests (id, wav, reference) to models/haru/work/out/:
codec_{indictts,podcast}_{orig,codec}/test.tsv, and chat_{en,ta}card/test.tsv with Haru's replies.
"""
import csv, json, time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from haru_mlx.audio import load_audio, prepare_reference
from haru_mlx.models import load_model
from haru_mlx.prompt import card_templates, render_card
from haru_mlx.session import DuplexConfig, DuplexSession

HARU = Path(__file__).resolve().parents[2] / "models/haru"
WORK, OUT = HARU / "work", HARU / "work/out"
model = load_model(str(HARU / "Haru-4B"))
to16 = lambda y: resample_poly(y, 2, 3).astype(np.float32)


def manifest(name, rows):
    d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    with open(d / "test.tsv", "w") as f:
        for uid, y, ref in rows:
            sf.write(d / f"{uid}.wav", y, 16000, subtype="PCM_16")
            f.write(f"{uid}\t{(d / f'{uid}.wav').resolve()}\t{ref}\n")


# Check 1: codec round trip, whole clip in, whole clip out.
refs = dict(r for r in csv.reader(open(WORK / "codec/indictts/refs.tsv"), delimiter="\t"))
for name, files in (("indictts", sorted((WORK / "codec/indictts").glob("*.wav"))),
                    ("podcast", sorted((WORK / "codec/podcast").glob("*.wav")))):
    orig, back = [], []
    for f in files:
        y = load_audio(f)  # 24 kHz mono float32
        z = model.codec.encode(mx.array(y))
        r = np.array(model.codec.decode(z))[0][: len(y)]
        orig.append((f.stem, to16(y), refs.get(f.stem, "-")))
        back.append((f.stem, to16(r), refs.get(f.stem, "-")))
    manifest(f"codec_{name}_orig", orig); manifest(f"codec_{name}_codec", back)
    print(name, len(files), "clips round-tripped", flush=True)

# Check 2: does it understand and answer Tamil? Same voice and questions, a card in English and one in Tamil.
template = card_templates()["templates"]["en"]
cards = {
    "en": dict(persona="Kavya is 28, a software engineer from Chennai. She speaks Tamil with friends and family, "
                       "mixing in English words the way people in Chennai do. Warm, chatty and curious.",
               name="Kavya", gender="female", backchannel="mid", other_name="Arun",
               relationship="Old friends from college.", situation="A phone call in Tamil to catch up after a long time."),
    "ta": dict(persona="காவ்யாவுக்கு 28 வயது. சென்னையில் மென்பொருள் பொறியாளர். நண்பர்களிடமும் வீட்டிலும் தமிழில் பேசுவார், "
                       "சென்னைக்காரர்கள் போல இடையிடையே ஆங்கிலச் சொற்களும் கலந்து. அன்பானவர், கலகலப்பானவர்.",
               name="காவ்யா", gender="female", backchannel="mid", other_name="அருண்",
               relationship="கல்லூரி நண்பர்கள்.", situation="நீண்ட நாட்களுக்குப் பிறகு தமிழில் ஒரு தொலைபேசி உரையாடல்."),
}
voice = prepare_reference(load_audio(WORK / "chat/voice.wav"))
questions = json.load(open(WORK / "chat/questions.json")) | {"en": "Hi! How are you doing today? What did you do this weekend?"}
log = []
for card_name, card in cards.items():
    rows = []
    for q, text in questions.items():
        user = load_audio(WORK / "chat" / f"{q}.wav")
        n = model.config.frame_samples
        count = -(-len(user) // n); user = np.pad(user, (0, count * n - len(user)))
        session = DuplexSession(model, render_card(card, template), voice, DuplexConfig(max_frames=count + 1, seed=0))
        frames, t0 = [session.start()], time.time()
        for i in range(count - 1):
            frames.append(session.step(user[i * n : (i + 1) * n]))
        reply = np.concatenate([f.audio for f in frames])
        said = "".join(f.text for f in frames).strip()
        ms = 1000 * float(np.median([f.seconds for f in frames[1:]]))
        sf.write(OUT / f"chat_{card_name}card_{q}_stereo.wav", np.stack([user, reply], 1), 24000, subtype="PCM_16")
        rows.append((q, to16(reply), "-"))
        log.append({"card": card_name, "q": q, "asked": text, "haru_text": said, "ms_per_frame": round(ms, 1)})
        print(card_name, q, f"{ms:.0f} ms/frame |", said[:120], flush=True)
    manifest(f"chat_{card_name}card", rows)
json.dump(log, open(OUT / "chat_log.json", "w"), ensure_ascii=False, indent=1)
