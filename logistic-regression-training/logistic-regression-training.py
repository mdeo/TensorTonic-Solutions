import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    N, D = X.shape

    w = np.zeros(D)            # [D,]
    b = 0.0                   # scalar
    
    for _ in range(steps):
    
        # Forward pass
        z = X @ w + b         # [N,]
        p = _sigmoid(z)       # [N,]
    
        # Backward pass
        error = p - y         # [N,]
    
        dw = X.T @ error / N  # [D,]
        db = np.mean(error)   # scalar
    
        # Gradient descent
        w -= lr * dw
        b -= lr * db

    return w, b