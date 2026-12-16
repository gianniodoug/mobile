"Functions to find the frontiers of the map for the explorer"
import numpy as np
from scipy.ndimage import binary_dilation, label
from collections import deque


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



def reach_dist (passable, start):
    length, height = passable.shape
    dist = np.full((length, height), np.inf)

    if passable[start] != True:
        return dist

    dist[start] = 0

    wave = deque([start])


    while wave:
        iy, ix = wave.popleft()
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if (dy == 0) & (dx == 0):
                    continue
                neighbor = (iy + dy, ix + dx)

                if (iy + dy < 0 
                    or ix + dx < 0 
                    or iy + dy >= length 
                    or ix + dx >= height
                    or not passable[iy + dy, ix + dx]
                    or dist[iy + dy, ix + dx] != np.inf):
                    continue

                dist[neighbor] = dist[iy, ix] + 1
                wave.append(neighbor)

    return dist