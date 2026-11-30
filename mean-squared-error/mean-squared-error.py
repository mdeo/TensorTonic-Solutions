import numpy as np

def mean_squared_error(y_pred: list, y_true: list) -> float:
    """
    Returns the error as a float.
    """
    y_p = np.asarray(y_pred)
    y_tr = np.asarray (y_true)

    return np.mean((y_p - y_tr) ** 2)
    # Write code here
    pass