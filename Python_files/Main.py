"""Run the full simulation pipeline in a fixed order."""
import subprocess
import sys
import time
import ctypes
from pathlib import Path
from utils import (
    wait_if_paused,
    fmt_elapsed,
)
from Params import (
    M1D,
    a_star,
    resolution,
    iterations,
    biermann_iterations,
    warmup_iterations,
    eps_CP,
    plot_theme,
    beep,
    keep_awake
)

t_all = time.perf_counter()

SCRIPT_DIR = Path(__file__).resolve().parent

def set_keep_awake(enable):
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if enable else 0x80000000)

def run_script(script_name):
    t0 = time.perf_counter()
    wait_if_paused()
    print(f"[{script_name}] wait_if_paused: {fmt_elapsed(time.perf_counter() - t0)}")

    t0 = time.perf_counter()
    subprocess.run([sys.executable, script_name], check=True, cwd=SCRIPT_DIR)
    print(f"[{script_name}] subprocess.run: {fmt_elapsed(time.perf_counter() - t0)}")

def main():
    print(
        f"This is a summary of your chosen parameters:\n"
        f"  Mass: M={M1D[0]:.1e} to {M1D[-1]:.1e} spaced logarithmically for n = {len(M1D)} masses.\n"
        f"  Spin: a* = {a_star[0]:.3f} to {a_star[-1]:.3f} spaced linearly for n = {len(a_star)} spins.\n"
        f"  Resolution = {resolution} | Biermann steps = {biermann_iterations}, warmup steps = {warmup_iterations}, and main mechanism iterations = {iterations}\n"
        f"  Epsilon_CP (CP-violation parameter): eps_CP = {eps_CP} | Plot theme = {plot_theme}\n"
    ) 

    if keep_awake:
        set_keep_awake(True)

    post_only = "--post-only" in sys.argv
    viz_only = "--viz-only" in sys.argv
    try:
        if not post_only and not viz_only:
            print("The calculations for the seed field generated through the Biermann battery mechanism are starting.")
            run_script("Biermann_Battery.py")
            print("The Biermann battery calculations are finished, and no errors have occurred.")

            print("The calculations for the amplification of the seed field through the alpha-Omega dynamo mechanism are starting.")
            run_script("MRI_amplification.py")
            print("The MRI amplification calculations are finished, and no errors have occurred.")
        
        if not viz_only:
            print("The chiral postprocessing and final calculations are starting.")
            run_script("Photon_decay_chiral.py")
            print("The simulation is complete. The closest mass and spin combination to the current asymmetry ratio has been printed above, and the final results have been saved to both .npz files in the Results folder, as well as baryogenesis_results.csv.")

        print("The construction of graphs showing the properties of the simulation is starting.")
        run_script("Visualize_results.py")
        print("The visualizations are finished.")
        print(f"Total elapsed time: {fmt_elapsed(time.perf_counter() - t_all)}")
        if beep and sys.platform == "win32":
            import winsound
            winsound.Beep(880, 300)
    except KeyboardInterrupt:
        print("Stopped, rerun Main.py to resume.")
        sys.exit(130)
    except subprocess.CalledProcessError as err:
        if err.returncode == 130:
            print("Exited through checkpoint, rerun Main.py to resume.")
            sys.exit(130)
        print(f"{err.cmd[1]} failed with exit code {err.returncode}.")
        sys.exit(err.returncode)
    finally:
        if keep_awake:
            set_keep_awake(False)

if __name__ == "__main__":
    main()
