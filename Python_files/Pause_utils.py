import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PAUSE_FILES = (SCRIPT_DIR / "PAUSE", SCRIPT_DIR / "PAUSE.txt")


def wait_if_paused():
    if any(p.exists() for p in PAUSE_FILES):
        print("[PAUSED] Delete the PAUSE file in your code folder to resume...", flush=True)
        while any(p.exists() for p in PAUSE_FILES):
            time.sleep(5)
        print("[RESUMING]", flush=True)