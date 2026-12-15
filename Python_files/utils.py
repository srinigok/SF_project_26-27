import os
import sys
import time
from pathlib import Path
import numpy as np
from tqdm import tqdm

from Paths import SEED_FIELDS_DIR, MRI_DYNAMO_DIR
from Params import M1D, a_star, iterations, biermann_iterations, resolution, eps_CP

SCRIPT_DIR = Path(__file__).resolve().parent
PAUSE_FILES = (SCRIPT_DIR / "PAUSE", SCRIPT_DIR / "PAUSE.txt")
STOP_FILES = (SCRIPT_DIR / "STOP", SCRIPT_DIR / "STOP.txt")


def wait_if_paused():
    if any(p.exists() for p in STOP_FILES):
        tqdm.write("STOP file found. Exiting at checkpoint.")
        sys.exit(130)
    if any(p.exists() for p in PAUSE_FILES):
        t_pause = time.perf_counter()
        tqdm.write("Paused. Delete the PAUSE file to resume.")
        while any(p.exists() for p in PAUSE_FILES):
            if any(p.exists() for p in STOP_FILES):
                tqdm.write("STOP file found. Exiting at checkpoint.")
                sys.exit(130)
            time.sleep(5)
        tqdm.write("Resuming")
        return time.perf_counter() - t_pause
    return 0.0


def save_npz_atomic(final_path, **arrays):
    tmp_path = f"{final_path}.tmp"
    try:
        with open(tmp_path, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, final_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def fmt_elapsed(seconds):
    mins, secs = divmod(int(seconds), 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m {secs:02d}s" if hrs else f"{mins}m {secs:02d}s"


def _grid_tag():
    return f"{M1D[0]:.1e}_{M1D[-1]:.1e}_{len(M1D)}_{a_star[0]:.2f}_{a_star[-1]:.2f}_{len(a_star)}"


def get_seed_dir():
    return os.path.join(str(SEED_FIELDS_DIR), f"Seed_{_grid_tag()}_{biermann_iterations}_{resolution}")


def get_amp_dir():
    eps_tag = "" if eps_CP == 0.05 else f"_eps{eps_CP:g}"
    return os.path.join(str(MRI_DYNAMO_DIR), f"Amp_{_grid_tag()}_{iterations}_{resolution}{eps_tag}")


def seed_path(M_grams, a_val):
    return os.path.join(get_seed_dir(), f"Seed_mag_field_M{float(M_grams):.1e}_a{float(a_val):.2f}_{biermann_iterations}_{resolution}.npz")


def amp_path(M_grams, a_val):
    return os.path.join(get_amp_dir(), f"Amp_M{float(M_grams):.1e}_a{float(a_val):.2f}_{iterations}_{resolution}.npz")
