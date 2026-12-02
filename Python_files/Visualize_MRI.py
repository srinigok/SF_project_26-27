import numpy as np
import matplotlib.pyplot as plt
import glob
import os
from Params import (
    M1D,
    a_star,
    iterations,    
    resolution,
)

overall_path = "C:/SF/SF_project_26-27/Results/MRI_dynamo_amps"
folder_name = f"Amp_{M1D[0] :.1e}_{M1D[-1] :.1e}_{len(M1D)}_{a_star[0] :.2f}_{a_star[-1] :.2f}_{len(a_star)}_{iterations}_{resolution}"
file_dir = os.path.join(overall_path, folder_name)
file_format = os.path.join(file_dir, "*.npz")
file_name = glob.glob(file_format)


schwinger_limit = 4.41e13
plt.figure(figsize=(10,6))

cmap = plt.get_cmap('inferno')
colors = iter(cmap(np.linspace(0.1, 0.85, len(M1D))))
label_colors = {}

for file in file_name:
    data = np.load(file)

    B_max_history = data['B_max_history']

    M_C_grams = data['M_C_grams']



    label = f'M = {float(M_C_grams):.1e} g'

    if label not in label_colors:
        label_colors[label] = next(colors)
        plt.plot(B_max_history, color=label_colors[label], alpha=0.6, label=label)
    else:
        plt.plot(B_max_history, color=label_colors[label], alpha=0.6)

    

plt.axhline(y=schwinger_limit, color='cyan', linestyle='--', linewidth=2, label='Schwinger Limit')


plt.yscale('log')
plt.title('Maximum magnetic field evolution')
plt.xlabel('time step (iterations in code)')
plt.ylabel('Max field strength in Gauss')
plt.legend(loc = 'upper left')
plt.grid(True, which = "both", ls = "-", alpha = 0.2)


save_path = os.path.join(file_dir, f"B_max_evolution_{M1D[0]:.1e}_{M1D[-1]:.1e}_{iterations}_{resolution}.png")

plt.tight_layout()
plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')

