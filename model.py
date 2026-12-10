"""
Saturation and Normalized Initialization (Glorot and Bengio, 2010) from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - activation
import numpy as np

def activation(s, kind):
    """Apply a supported activation function elementwise.

    Parameters
    ----------
    s : scalar or array-like
        Weighted sums arriving at the hidden units.
    kind : str
        Activation function: 'sigmoid', 'tanh', or 'softsign'.

    Returns
    -------
    numpy.ndarray
        Float64 array containing the activated values, with the same
        shape as the input.
    """
    s = np.asarray(s, dtype=np.float64)

    if kind == "sigmoid":
        # Numerically stable sigmoid implementation.
        result = np.exp(-np.logaddexp(0.0, -s))

    elif kind == "tanh":
        result = np.tanh(s)

    elif kind == "softsign":
        result = s / (1.0 + np.abs(s))

    else:
        raise ValueError(
            "kind must be one of 'sigmoid', 'tanh', or 'softsign'"
        )

    return np.asarray(result, dtype=np.float64)


def activation_prime(s, kind):
    """Compute the elementwise derivative of an activation function.

    Parameters
    ----------
    s : scalar or array-like
        Weighted sums arriving at the hidden units.
    kind : str
        Activation function: 'sigmoid', 'tanh', or 'softsign'.

    Returns
    -------
    numpy.ndarray
        Float64 array containing the activation derivatives, with the
        same shape as the input.
    """
    s = np.asarray(s, dtype=np.float64)

    if kind == "sigmoid":
        # Derivative: sigmoid(s) * (1 - sigmoid(s)).
        sig = activation(s, "sigmoid")
        result = sig * (1.0 - sig)

    elif kind == "tanh":
        # Derivative: 1 - tanh(s)^2.
        tanh = np.tanh(s)
        result = 1.0 - tanh * tanh

    elif kind == "softsign":
        # Derivative: 1 / (1 + |s|)^2.
        # Computing the reciprocal first improves numerical stability.
        reciprocal = 1.0 / (1.0 + np.abs(s))
        result = reciprocal * reciprocal

    else:
        raise ValueError(
            "kind must be one of 'sigmoid', 'tanh', or 'softsign'"
        )

    return np.asarray(result, dtype=np.float64)

# Step 2 - init_network
def init_network(sizes, scheme, rng):
    """Initialize a fully connected neural network.

    Parameters
    ----------
    sizes : list or tuple of int
        Number of units in each layer, from input to output.
        Example: [784, 100, 100, 10].
    scheme : str
        Weight initialization strategy:
        - 'standard': Uniform(-1/sqrt(n_in), 1/sqrt(n_in))
        - 'normalized': Uniform(-sqrt(6/(n_in+n_out)),
                                 sqrt(6/(n_in+n_out)))
    rng : numpy.random.Generator
        Random number generator used to initialize the weights.

    Returns
    -------
    list of tuple
        A list of (W, b) pairs, one for each network layer.
        W has shape (n_in, n_out), and b has shape (n_out,).
        All biases are initialized to zero.
    """
    if scheme not in ("standard", "normalized"):
        raise ValueError(
            "scheme must be either 'standard' or 'normalized'"
        )

    params = []

    # Initialize each layer from input to output.
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):

        if scheme == "standard":
            # Standard initialization: a = 1 / sqrt(n_in).
            a = 1.0 / np.sqrt(n_in)

        elif scheme == "normalized":
            # Glorot normalized initialization.
            # a = sqrt(6 / (n_in + n_out)).
            a = np.sqrt(6.0 / (n_in + n_out))

        # Draw weights uniformly from [-a, a].
        W = rng.uniform(
            -a,
            a,
            size=(n_in, n_out)
        )

        # Initialize all biases to zero.
        b = np.zeros(n_out, dtype=np.float64)

        params.append((W, b))

    return params

