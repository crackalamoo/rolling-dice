"""
Dice animation using `matplotlib`
"""

import numpy as np
from simulation import *

DICE_SPOTS = np.array([
    [0.5,0.5,1], # 1
    [0,0.2,0.2],[0,0.8,0.8], # 2
    [0.5,0,0.5],[0.2,0,0.2],[0.8,0,0.8], # 3
    [0.2,1,0.2],[0.8,1,0.8],[0.2,1,0.8],[0.8,1,0.2], # 4
    [1,0.5,0.5],[1,0.8,0.8],[1,0.2,0.2],[1,0.2,0.8],[1,0.8,0.2], # 5
    [0.5,0.8,0],[0.5,0.2,0],[0.8,0.8,0],[0.8,0.2,0],[0.2,0.8,0],[0.2,0.2,0] # 6
])-0.5

def draw_dice_coordinates(x_com, rot):
    points = DICE_SIZE*(np.array([
            [0,0,0],[1,0,0],[1,1,0],[0,1,0],
            [0,0,0],
            [0,0,1],[1,0,1],[1,1,1],[0,1,1],
            [0,1,0],[1,1,0],[1,1,1],[1,0,1],
            [1,0,0],[0,0,0],[0,0,1],[0,1,1]
        ])-0.5)
    coords = []
    for point in points:
        coords.append(x_com + rot @ point.T)
    coords = np.array(coords)
    return coords

def spot_coordinates(x_com, rot):
    points = DICE_SIZE*DICE_SPOTS
    coords = []
    for point in points:
        coords.append(x_com + rot @ point.T)
    coords = np.array(coords)
    return coords

def draw_dice(num_steps, num_dice):
    steps = dice_steps(num_steps, num_dice)
    drawings = []
    scatters = []
    raw_points = []

    for die in range(num_dice):
        die_drawing, die_scatter, die_raw = [], [], []
        for step in steps:
            x0 = step[die][0][:3]
            rot = quat_to_matrix(step[die][1])
            die_drawing.append(draw_dice_coordinates(x0, rot).T)
            die_scatter.append(spot_coordinates(x0, rot).T)
            die_raw.append(dice_coordinates(x0, rot).T)
        drawings.append(np.array(die_drawing))
        scatters.append(np.array(die_scatter))
        raw_points.append(np.array(die_raw))

    return drawings, scatters, raw_points
