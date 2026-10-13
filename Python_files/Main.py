import subprocess

print("started biermann battery")
subprocess.run(["python", "Biermann_Battery.py"], check=True)

print("finished biermann")
subprocess.run(["python", "MRI_amplification.py"], check=True)
subprocess.run(["python", "Visualize_MRI.py"], check=True)