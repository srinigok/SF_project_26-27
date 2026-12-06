#------------------------------------------------------------------------------
# Runs everything

import subprocess

print("The calculations for the seed field generated through the Biermann battery mechanism are starting.")
subprocess.run(["python", "Biermann_Battery.py"], check=True)
print("The Biermann battery calculatuions are finished, no errors have occurred.")

print("The calculations for the amplification of the seed field through the alpha-Omega dynamo mechanism are starting.")
subprocess.run(["python", "MRI_amplification.py"], check=True)
print("The MRI amplification calculations are finished, no errors have occurred.")


print("The chiral postprocessing and final calculations are starting.")
subprocess.run(["python", "Photon_decay_chiral.py"], check=True)
print("The simulation is complete, the closest mass and spin combination to the current asymmetry ratio has been printed above, and the final results have been saved to a .npz file in the Results folder.")

print("The construction of 6 graphs showing the properties of the simulation is starting.")
subprocess.run(["python", "Visualize_results.py"], check=True)
print("The visualizations are finished.")