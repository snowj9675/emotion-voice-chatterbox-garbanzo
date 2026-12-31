# Emotion voice with Chatterbox Nano

Generates English speech with [Chatterbox Nano](https://github.com/resemble-ai/chatterbox) on a free GitHub Actions runner.

- Edit `scripts/schopenhauer.txt` and push, or run **Actions → TTS test → Run workflow**.
- Download the `tts-audio` artifact from the finished run (`full.mp3`, `full.wav` plus one file per line).
- Tags such as `[laugh]`, `[sigh]` and `[gasp]` add sounds; they do not set the mood of a whole sentence.

Generated audio carries Resemble's inaudible Perth watermark.
