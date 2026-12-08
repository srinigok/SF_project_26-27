"""Run the full simulation pipeline in a fixed order."""

import subprocess
import sys
import time
from pathlib import Path
from Pause_utils import wait_if_paused

SCRIPT_DIR = Path(__file__).resolve().parent
PAUSE_FILES = (SCRIPT_DIR / "PAUSE", SCRIPT_DIR / "PAUSE.txt")




def run_script(script_name):
    wait_if_paused()
    subprocess.run([sys.executable, script_name], check=True, cwd=SCRIPT_DIR)


def main():
    print("The calculations for the seed field generated through the Biermann battery mechanism are starting.")
    run_script("Biermann_Battery.py")
    print("The Biermann battery calculations are finished, and no errors have occurred.")

    print("The calculations for the amplification of the seed field through the alpha-Omega dynamo mechanism are starting.")
    run_script("MRI_amplification.py")
    print("The MRI amplification calculations are finished, and no errors have occurred.")

    print("The chiral postprocessing and final calculations are starting.")
    run_script("Photon_decay_chiral.py")
    print("The simulation is complete. The closest mass and spin combination to the current asymmetry ratio has been printed above, and the final results have been saved to a .npz file in the Results folder.")

    print("The construction of 6 graphs showing the properties of the simulation is starting.")
    run_script("Visualize_results.py")
    print("The visualizations are finished.")


if __name__ == "__main__":
    main()