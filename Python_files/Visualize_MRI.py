import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import itertools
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

label_colors = {}
colors = [
    "#3CB44B", "#FFE119", "#4363D8", "#F58231", "#911EB4", "#42D4F4", "#F032E6", 
    "#BFEF45", "#FABED4", "#469990", "#DCBEFF", "#9A6324", "#800000", "#000075", 
    "#AAFFC3", "#808000", "#FFD8B1", "#A9A9A9", "#2F4F4F", "#008080", "#4B0082", 
    "#FF69B4", "#D2691E", "#1E90FF", "#228B22", "#DAA520", "#6A5ACD", "#40E0D0", 
    "#20B2AA", "#000000", "#F20C59", "#0C0CF2", "#0CF20C", "#7FF20C", "#A66C75", 
    "#0CF27F", "#083DA6", "#590CF2", "#A60857", "#6FF255", "#F20CA6", "#593D04", 
    "#9D9DF2", "#94A63A", "#59043D", "#A455F2", "#A60CF2", "#045904", "#F2BE55", 
    "#0CF2F2", "#0C59F2", "#75A66C", "#4C3AA6", "#F29D9D", "#55F289", "#9DD6F2", 
    "#57A608", "#6E6E6E", "#CCF20C", "#08A657", "#042F59", "#2308A6", "#A6A608", 
    "#896CA6", "#D6F29D", "#F2F255", "#55A4F2", "#A63A82", "#593A3A", "#A6088C", 
    "#2F0459", "#33591F", "#F25589", "#A6A66C", "#A63D08", "#3A70A6", "#04593D", 
    "#6CA6A6", "#08A608", "#D855F2", "#D7D7D7", "#9DF29D", "#591304", "#F29DF2", 
    "#0871A6", "#7108A6", "#C89DF2", "#323232", "#5EA63A", "#08A68C", "#F2590C", 
    "#501F59", "#F20CF2", "#A6823A", "#0CF2A6", "#59591F", "#A6F20C", "#59F20C"
]
color_cycle = itertools.cycle(colors)



for file in file_name:
    data = np.load(file)

    B_max_history = data['B_max_history']

    M_C_grams = data['M_C_grams']



    label = f'M = {float(M_C_grams):.1e} g'

    if label not in label_colors:
        label_colors[label] = next(color_cycle)
        plt.plot(B_max_history, color=label_colors[label], alpha=0.6, label=label)
    else:
        plt.plot(B_max_history, color=label_colors[label], alpha=0.6)

plt.axhline(y=schwinger_limit, color = 'red', ls = '--', lw = 2, label = 'Schwinger Limit')

plt.yscale('log')
plt.title('Maximum magnetic field evolution')
plt.xlabel('time step (iterations in code)')
plt.ylabel('Max field strength in Gauss')
plt.legend(loc = 'upper left')
plt.grid(True, which = "both", ls = "-", alpha = 0.2)

plt.tight_layout()
plt.show()

