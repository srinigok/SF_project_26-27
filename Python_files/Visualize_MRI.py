import numpy as np
import matplotlib.pyplot as plt
import glob
import os
from Params import (
    M1D,
    iterations,    
    resolution,
)
overall_path = "C:/SF/SF_project_26-27/Results/MRI_dynamo_amps"
folder_name = f"Test_{M1D[0]}_{M1D[-1]}_{iterations}_{resolution}"
file_dir = os.path.join(overall_path, folder_name)
file_format = os.path.join(file_dir, "*.npz")
file_name = glob.glob(file_format)


schwinger_limit = 4.41e13
plt.figure(figsize=(10,6))

labels_added = set()

for file in file_name:
    data = np.load(file)
    print("loading{file}")

    B_max_history = data['B_max_history']
    print(B_max_history[:5])
    M_C_grams = data['M_C_grams']


    color = 'gray'
    label = f'M = {float(M_C_grams):.1e} g'

    if label not in labels_added:
        plt.plot(B_max_history, color=color, alpha = 0.6, label=label)
        labels_added.add(label)
    else:
        plt.plot(B_max_history, color=color, alpha = 0.6)
plt.axhline(y=schwinger_limit, color='red', linestyle = '-', linewidth=2, label='Schwinger Limit')

plt.yscale('log')
plt.title('Maximum magnetic field evolution')
plt.xlabel('time step (iterations in code)')
plt.ylabel('Max field strength in Gauss')
plt.legend(loc = 'upper left')
plt.grid(True, which="both", ls="-", alpha = 0.2)

plt.tight_layout()
plt.show()
np.savez()