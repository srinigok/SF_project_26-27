import numpy as np
import matplotlib.pyplot as plt
import glob
import os


file_list = glob.glob('C:/Users/srini/OneDrive/SF_project_26-27/Results/MRI_dynamo_amps/Test_masses_1e13_1e14_1e15/MRI_dynamo_amp_M*.npz')

schwinger_limit = 4.41e13
plt.figure(figsize=(10,6))

labels_added = set()

for file in file_list:
    data = np.load(file)
    print("loading{file}")

    B_max_history = data['B_max_history']
    print(B_max_history[:5])
    M_C_grams = data['M_C_grams']

    if M_C_grams == 5.0:
        color = 'blue'
        label = 'M = 5g'
    elif M_C_grams == 10.0:
        color = 'green'
        label = 'M = 10g'
    elif M_C_grams == 15.0:
        color = 'purple'
        label = 'M = 15g'
    else:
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