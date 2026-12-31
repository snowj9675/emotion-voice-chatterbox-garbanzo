"""Read one passage in several voices and check each result with Whisper."""
import difflib
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel

from chatterbox.tts_turbo import ChatterboxTurboTTS

BASE = "http://festvox.org/cmu_arctic"
# CMU ARCTIC speakers: recordings made for speech synthesis research.
VOICES = [
    ("male", "us", "bdl"), ("male", "us", "rms"),
    ("male", "scottish", "awb"), ("male", "indian", "ksp"),
    ("female", "us", "slt"), ("female", "us", "clb"),
    ("female", "us", "ljm"), ("female", "us", "eey"),
]
OUT = Path("output")


def fetch(code, work):
    """Download one speaker and join utterances into a ~15 s reference clip."""
    archive = work / f"{code}.tar.bz2"
    for url in (f"{BASE}/packed/cmu_us_{code}_arctic-0.95-release.tar.bz2",
                f"{BASE}/packed/cmu_us_{code}_arctic.tar.bz2"):
        ok = subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "600",
                             "-o", str(archive), url]).returncode == 0
        if ok:
            break
    else:
        raise RuntimeError("download failed")
    dest = work / code
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")
    wavs = sorted(dest.rglob("wav/*.wav"))
    for notice in dest.rglob("COPYING"):
        shutil.copy(notice, OUT / f"license_{code}.txt")
    parts, seconds, sr = [], 0.0, None
    for w in wavs:
        audio, sr = sf.read(w, dtype="float32")
        parts.append(audio[:, 0] if audio.ndim > 1 else audio)
        seconds += len(audio) / sr
        if seconds >= 15:
            break
    if seconds < 6:
        raise RuntimeError("not enough reference audio")
    ref = work / f"{code}_ref.wav"
    sf.write(ref, np.concatenate(parts), sr)
    return ref


def words(text):
    text = re.sub(r"\[[a-z ]+\]", " ", text.lower())
    return re.findall(r"[a-z']+", text)


OUT.mkdir(exist_ok=True)
lines = [l.strip() for l in Path("scripts/voice_sample.txt").read_text().splitlines()]
lines = [l for l in lines if l and not l.startswith("#")]
expected = words(" ".join(lines))

model = ChatterboxTurboTTS.from_pretrained(device="cpu", nano=True)
default_conds = model.conds
whisper = WhisperModel("small.en", device="cpu", compute_type="int8")

rows, failed = [], []
todo = [("default", "builtin", None)] + VOICES
with tempfile.TemporaryDirectory() as tmp:
    for number, (gender, accent, code) in enumerate(todo, 1):
        name = f"{number:02d}_{gender}_{accent}" + (f"_{code}" if code else "")
        try:
            if code:
                model.prepare_conditionals(str(fetch(code, Path(tmp))))
            else:
                model.conds = default_conds
            torch.manual_seed(42)
            pause = np.zeros(int(model.sr * 0.5), dtype=np.float32)
            parts = []
            for line in lines:
                parts += [model.generate(line).squeeze(0).numpy().astype(np.float32), pause]
            audio = np.concatenate(parts[:-1])
            path = OUT / f"{name}.mp3"
            sf.write(path, audio, model.sr)
            segments, _ = whisper.transcribe(str(path), language="en")
            heard = words(" ".join(s.text for s in segments))
            diff = difflib.SequenceMatcher(None, expected, heard, autojunk=False)
            issues = [f"'{' '.join(expected[a:b])}' -> '{' '.join(heard[c:d])}'"
                      for op, a, b, c, d in diff.get_opcodes() if op != "equal"]
            match = sum(m.size for m in diff.get_matching_blocks()) / len(expected)
            row = (f"| {name} | {len(audio) / model.sr:.0f} | {match:.0%} | "
                   f"{'; '.join(issues) or 'none'} |")
            rows.append(row)
            print(row, flush=True)
        except Exception as e:  # keep the other voices if one fails
            failed.append(f"{name}: {type(e).__name__}: {e}")
            print("FAILED", failed[-1], flush=True)

report = "\n".join(["## Voice audition", "",
                    "| File | Seconds | Words matched | Differences |",
                    "|---|---|---|---|", *rows, "",
                    "Failed: " + ("; ".join(failed) or "none")])
(OUT / "report.md").write_text(report + "\n")
print(report)
if failed:
    raise SystemExit(f"{len(failed)} voice(s) failed")
