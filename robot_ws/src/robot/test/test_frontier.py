# kalimera
import numpy as np
from robot.frontier import find_frontiers, reach_dist
from pathlib import Path

DATA = Path(__file__).parent / "data"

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



#----------------written by claude---------------------------------------------------------
def load_npz_map (path):
    # the savemap file has the whole 800x800 grid in log-odds
    # we turn it into what /robot/map sends: -1 unknown, 0..100 occupancy in %
    z = np.load(path)
    prob = np.rint(100.0 / (1.0 + np.exp(-z["logodds"])))
    grid = np.where(z["observed"], prob, -1).astype(np.int8)

    # keep only the explored part, like the topic does
    rows = np.flatnonzero(z["observed"].any(axis=1))
    cols = np.flatnonzero(z["observed"].any(axis=0))
    return grid[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def test_real_map_2511 ():
    # the room mapped by the robot on 25/11
    grid = load_npz_map (DATA / "map_20261125_220116.npz")    
    # without size filter: 17 clusters, most of them holes of 1-3 cells in the walls
    assert len(find_frontiers (grid, 35, 1)) == 17
    # min_size 8 keeps the 5 big ones (the leaked rays), the reachability check will remove them later
    assert len(find_frontiers (grid, 35, 8)) == 5

#-----------------------------------------------------------------------------------------------------------



def test_empty_grid():
    grid = np.full((12, 12), True)

    distances = reach_dist(grid, (0, 0))

    assert distances[9, 9] == 9
    assert distances[0, 0] == 0
    assert np.all(np.isfinite(distances))