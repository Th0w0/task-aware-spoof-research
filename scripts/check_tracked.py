"""Reject local notes, dataset bytes, credentials and binary checkpoints in Git."""
from pathlib import Path
import subprocess

paths = subprocess.check_output(["git", "ls-files", "-z"], text=True).split("\0")
blocked = []
for name in filter(None, paths):
    path = Path(name)
    if (path.suffix.lower() in {".md", ".log", ".wav", ".flac", ".mp3", ".pt", ".pth", ".ckpt", ".pem", ".key"}
        or any(part in {"data", "datasets", "checkpoints", ".aws", ".codex", ".agents"} for part in path.parts)
        or path.name.startswith(".env")):
        blocked.append(name)
if blocked:
    raise SystemExit("Forbidden tracked files: " + ", ".join(blocked))
print("Tracked file policy passed")
