"Functions to find the frontiers of the map for the explorer"
import numpy as np
from scipy.ndimage import binary_dilation, label


def find_frontiers (grid, free_thresh, min_size):


    free = (grid >= 0) & (grid < free_thresh)
    unknown = grid == -1

    grown = binary_dilation(unknown, structure=np.ones((3, 3)))

    frontiers = grown & free

    labels, n = label(frontiers, structure=np.ones((3, 3)))

    clusters = [] 
    for k in range(1, n + 1):
        cells = np.argwhere(labels == k)
        if len(cells) >= min_size:
            clusters.append(cells)

    return clusters