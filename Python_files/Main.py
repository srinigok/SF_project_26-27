#------------------------------------------------------------------------------
# Runs everything

import subprocess

print("started biermann battery")
subprocess.run(["python", "Biermann_Battery.py"], check=True)
print("finished biermann")

print("started MRI")
subprocess.run(["python", "MRI_amplification.py"], check=True)
print("finished MRI")

print("started visualization")
subprocess.run(["python", "Visualize_MRI.py"], check=True)
print("finished visualization")

