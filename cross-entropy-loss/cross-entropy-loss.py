import numpy as np

import numpy as np

def cross_entropy_loss(y_true: list[int],
                       y_pred: list[list[float]]) -> float:

    y = np.asarray(y_true, dtype=np.int64)      # [N,]
    P = np.asarray(y_pred, dtype=np.float64)   # [N,C]

    N = len(y)

    # Extract probability of the correct class
    probs = P[np.arange(N), y]                 # [N,]

    # Compute loss
    loss = -np.log(probs)                      # [N,]

    return float(np.mean(loss))                # Scalar