from typing import List, Tuple
import numpy as np

def rochester_normal_equation(
    points: List[Tuple[float, float]], queries: List[float]
) -> Tuple[float, float, List[float]]:
    """
    points: list of (x, y) pairs.
    queries: x values to predict at.

    x_mean, y_mean are the means of the x's and y's.
    w1 = sum((x-x_mean)*(y-y_mean)) / sum((x-x_mean)**2), or 0 if that
    denominator is 0.
    w0 = y_mean - w1*x_mean.
    Return (w0, w1, [w0 + w1*q for q in queries]).
    """
    # TODO: compute centered sums, handle the all-x-equal case, then predict.
    x, y = zip(*points)
    x, y = np.asarray(x), np.asarray(y)
    w1_num = np.sum( (x - x.mean()) * (y - y.mean()) )
    w1_denom = np.sum( (x - x.mean()) ** 2 )

    if w1_denom == 0:
        w1 = 0
    else:
        w1 = w1_num / w1_denom

    w0 = y.mean() - w1 * x.mean()

    return (w0, w1, (w0 + w1 * np.asarray(queries)).tolist())
