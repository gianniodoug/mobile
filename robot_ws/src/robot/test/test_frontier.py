# kalimera
import numpy as np
from robot.frontier import find_frontiers

def test_free_next_to_unknown ():
    grid = np.zeros((10, 10), dtype=np.int8)
    grid[:, 7:] = -1

    clusters = find_frontiers (grid, 35, 3)

    assert len(clusters) == 1
    assert np.all(clusters[0][:, 1] == 6)


def test_cut_by_min_size():
    grid = np.zeros((10, 10), dtype=np.int8)
    grid [-2:, -1:] = -1

    clusters1 = find_frontiers (grid, 35, 5)
    clusters2 = find_frontiers (grid, 35, 4)


    assert len(clusters1) == 0
    assert len(clusters2) == 1


def test_wall_before():
    grid = np.zeros((10, 10), dtype=np.int8)
    grid[:, 7:] = -1
    grid[:, 6] = 100

    clusters = find_frontiers(grid, 35, 3)

    assert len(clusters) == 0