import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Cmap with only blue and deacreasig alpha
blue_cmap = plt.cm.Blues
blue_cmap = blue_cmap(np.arange(blue_cmap.N))
# blue_cmap[:, -1] = np.linspace(0, 1, blue_cmap.shape[0])*0.8
blue_cmap[:, -1] = np.concatenate([np.linspace(0, 0.01, 10), np.linspace(0.01, 1, 246)])
blue_cmap[:, :3] = np.array([31.0, 119.0, 180.0]) / 256
blue_cmap = ListedColormap(blue_cmap)

red_cmap = plt.cm.Reds
red_cmap = red_cmap(np.arange(red_cmap.N))
red_cmap[:, -1] = np.concatenate([np.linspace(0, 0.01, 10), np.linspace(0.01, 1, 246)])
red_cmap[:, :3] = np.array([214.0, 39.0, 40.0]) / 256
red_cmap = ListedColormap(red_cmap)