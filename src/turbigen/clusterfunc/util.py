import numpy as np


def ER(x):
    dx = np.diff(x)
    ER = dx[1:] / dx[:-1]
    ER[ER < 1.0] = 1.0 / ER[ER < 1.0]
    return ER
