"""Generate speech from a script file with Chatterbox Nano on CPU."""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download

from chatterbox.tts_turbo import REPO_ID, ChatterboxTurboTTS, Conditionals

p = argparse.ArgumentParser()
p.add_argument("script", type=Path)
p.add_argument("--out", type=Path, default=Path("output"))
p.add_argument("--voice", type=Path, help="reference clip longer than 5 s")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

torch.manual_seed(args.seed)
torch.set_num_threads(os.cpu_count())
args.out.mkdir(parents=True, exist_ok=True)

started = time.time()
model = ChatterboxTurboTTS.from_pretrained(device="cpu", nano=True)
load_s = time.time() - started

if args.voice:
    model.prepare_conditionals(str(args.voice))
elif model.conds is None:
    # Nano has no built-in voice in this case: borrow Turbo's default one.
    print("No built-in Nano voice, using Turbo's conds.pt")
    path = hf_hub_download(REPO_ID, "conds.pt")
    model.conds = Conditionals.load(path, map_location="cpu")

lines = [l.strip() for l in args.script.read_text(encoding="utf-8").splitlines()]
lines = [l for l in lines if l and not l.startswith("#")]
if not lines:
    raise SystemExit("Script file has no spoken lines")

pause = np.zeros(int(model.sr * 0.6), dtype=np.float32)
parts, rows, suspects, gen_total, audio_total = [], [], [], 0.0, 0.0
for i, line in enumerate(lines, 1):
    t = time.time()
    wav = model.generate(line).squeeze(0).numpy().astype(np.float32)
    took = time.time() - t
    dur = len(wav) / model.sr
    if dur < 1.0:
        raise SystemExit(f"Line {i} produced only {dur:.2f}s of audio")
    # Flag likely skipped or repeated words for a manual listen.
    rate = len(line) / dur
    if not 8 <= rate <= 22:
        suspects.append(f"line {i} ({rate:.0f} chars/s)")
    sf.write(args.out / f"line_{i:03d}.wav", wav, model.sr)
    parts += [wav, pause]
    gen_total += took
    audio_total += dur
    rows.append(f"| {i} | {dur:.1f} | {took:.1f} |")
    print(f"line {i}: {dur:.1f}s audio in {took:.1f}s", flush=True)

full = np.concatenate(parts[:-1])
sf.write(args.out / "full.wav", full, model.sr)
sf.write(args.out / "full.mp3", full, model.sr)

report = "\n".join([
    "## Chatterbox Nano timing",
    f"CPU cores: {os.cpu_count()}, model load: {load_s:.0f}s",
    "",
    "| Line | Audio (s) | Generation (s) |",
    "|---|---|---|",
    *rows,
    "",
    f"Total: {audio_total:.1f}s of audio in {gen_total:.1f}s "
    f"({audio_total / gen_total:.2f}x realtime)",
    "",
    "Lines to check by ear: " + (", ".join(suspects) or "none flagged"),
])
print(report)
(args.out / "report.md").write_text(report + "\n", encoding="utf-8")
