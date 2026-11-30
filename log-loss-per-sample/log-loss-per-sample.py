import math
import numpy as np 
import numpy as np

def log_loss(y_true: list, y_pred: list,
             eps: float = 1e-15) -> list:

    pred = np.asarray(y_pred, dtype=np.float64)  # [N,]
    out = np.asarray(y_true, dtype=np.float64)   # [N,]

    pred = np.clip(pred, eps, 1 - eps)           # [N,]

    loss = -(out * np.log(pred) +
             (1 - out) * np.log(1 - pred))       # [N,]

    return loss.tolist()