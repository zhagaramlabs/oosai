"""Check 3: FastDialogueSidon's fp32 PyTorch reference on CPU (no NVIDIA needed), one window per file.

    ../models/haru/.venv/bin/python eval/haru/separate.py models/haru/work/sep/synth models/haru/work/sep/real

Each <name>.wav (16 kHz mono, at most 120 s) -> sep_out/<name>_0.wav and _1.wav (24 kHz) and <name>_stereo.wav.
"""
import sys, time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HARU = Path(__file__).resolve().parents[2] / "models/haru"
sys.path.insert(0, str(HARU / "fds-src/triton/src"))
from fds_triton.reference.fbank_export import SeamlessFbankFrontend  # noqa: E402
from fds_triton.reference.modeling import load_bundle  # noqa: E402

torch.manual_seed(0)
bundle = load_bundle(HARU / "fds-weights", device="cpu")
front = SeamlessFbankFrontend().eval()
for folder in map(Path, sys.argv[1:]):
    out = folder / "sep_out"; out.mkdir(exist_ok=True)
    for wav in sorted(folder.glob("*.wav")):
        if wav.stem[-2:] in ("_A", "_B"):  # true tracks of the synthetic dialogues
            continue
        y, sr = sf.read(wav, dtype="float32")
        assert sr == 16000 and y.ndim == 1, (wav, sr)
        if len(y) > 120 * 16000:
            print(f"{wav.name}: skipped, {len(y) / 16000:.0f} s is over the model's 120 s window"); continue
        seq = -(-len(y) // 320)
        x = torch.from_numpy(np.pad(y, (0, seq * 320 - len(y)))).view(1, -1)
        t0 = time.time()
        with torch.inference_mode():
            cond = bundle.encoder(front(x), None).float()
            audio = bundle.decoder(bundle.ctm(cond, torch.randn(1, seq, 64)).float()).float()  # [2, 1, seq*480]
        tracks = audio[:, 0, : len(y) * 3 // 2].numpy()
        for i in (0, 1):
            sf.write(out / f"{wav.stem}_{i}.wav", tracks[i], 24000, subtype="PCM_16")
        sf.write(out / f"{wav.stem}_stereo.wav", tracks.T, 24000, subtype="PCM_16")
        print(f"{wav.name}: {len(y) / 16000:.0f} s in {time.time() - t0:.0f} s", flush=True)
