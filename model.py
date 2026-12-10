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

# Step 3 - forward
def forward(params, x, kind):
    """Perform forward propagation through a fully connected neural network.

    Parameters
    ----------
    params : list of tuple
        Network parameters as (W, b) pairs, where W is the weight
        matrix and b is the bias vector for each layer.
    x : array-like
        Input batch of shape (B, n_0), where B is the batch size.
    kind : str
        Hidden-layer activation function: 'sigmoid', 'tanh',
        or 'softsign'.

    Returns
    -------
    tuple
        zs : list of numpy.ndarray
            Layer activations, including the original input.
            zs[0] is the input, and subsequent entries are the
            outputs of the hidden layers.
        ss : list of numpy.ndarray
            Weighted sums before activation for every hidden layer.
        logits : numpy.ndarray
            Raw output scores from the final layer, without applying
            any activation function.
    """
    # Convert input to a float64 NumPy array.
    x = np.asarray(x, dtype=np.float64)

    # Store activations and weighted sums for each hidden layer.
    zs = [x]
    ss = []

    # Forward propagation through all hidden layers.
    for W, b in params[:-1]:

        # Compute the weighted sum.
        s = zs[-1] @ W + b

        # Store the pre-activation values.
        ss.append(s)

        # Apply the selected activation function.
        z = activation(s, kind)

        # Store the hidden-layer activations.
        zs.append(z)

    # Compute output logits using the final layer.
    # No activation function is applied to the output layer.
    W_out, b_out = params[-1]
    logits = zs[-1] @ W_out + b_out

    return zs, ss, logits

# Step 4 - softmax_nll
def softmax_nll(logits, y):
    """Compute the mean softmax negative log-likelihood loss and gradient.

    Parameters
    ----------
    logits : numpy.ndarray
        Raw class scores with shape (B, K), where B is the batch
        size and K is the number of classes.
    y : array-like
        Integer class labels with shape (B,), ranging from 0 to K-1.

    Returns
    -------
    tuple
        cost : float
            Mean negative log-likelihood across the batch.
        dlogits : numpy.ndarray
            Gradient of the mean loss with respect to logits,
            with shape (B, K).
    """
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y)

    batch_size = logits.shape[0]

    # Subtract the maximum score from each row for numerical stability.
    shifted_logits = logits - np.max(logits, axis=1, keepdims=True)

    # Compute log-softmax values using the log-sum-exp trick.
    log_probs = shifted_logits - np.log(
        np.sum(np.exp(shifted_logits), axis=1, keepdims=True)
    )

    # Convert log probabilities into probabilities.
    probs = np.exp(log_probs)

    # Calculate the mean negative log-likelihood.
    correct_log_probs = log_probs[np.arange(batch_size), y]
    cost = float(-np.mean(correct_log_probs))

    # Compute the gradient of the mean loss with respect to logits.
    dlogits = probs.copy()
    dlogits[np.arange(batch_size), y] -= 1.0
    dlogits /= batch_size

    return cost, dlogits

# Step 5 - backward
def backward(params, zs, ss, dlogits, kind):
    """Perform backpropagation through a fully connected neural network.

    Parameters
    ----------
    params : list of tuple
        Network parameters as (W, b) pairs for every layer.
    zs : list of numpy.ndarray
        Activations from the forward pass, including the input.
    ss : list of numpy.ndarray
        Pre-activation weighted sums for all hidden layers.
    dlogits : numpy.ndarray
        Gradient of the cost with respect to the output logits,
        having shape (B, n_out).
    kind : str
        Hidden-layer activation function: 'sigmoid', 'tanh',
        or 'softsign'.

    Returns
    -------
    tuple
        grads : list of tuple
            Weight and bias gradients (dW, db) for every layer,
            including the output layer.
        deltas : list of numpy.ndarray
            Back-propagated gradients with respect to the weighted
            sums of each hidden layer, in input-to-output order.
    """
    # Convert the output gradient to a float64 NumPy array.
    dlogits = np.asarray(dlogits, dtype=np.float64)

    num_hidden = len(ss)

    # Initialize lists to store gradients and hidden-layer deltas.
    grads = [None] * len(params)
    deltas = [None] * num_hidden

    # ---------------------------------------------------------
    # Step 1: Compute gradients for the output layer.
    # ---------------------------------------------------------

    W_out, b_out = params[-1]

    # Gradient with respect to output weights and biases.
    dW_out = zs[-1].T @ dlogits
    db_out = np.sum(dlogits, axis=0)

    grads[-1] = (dW_out, db_out)

    # ---------------------------------------------------------
    # Step 2: Backpropagate through the hidden layers.
    # ---------------------------------------------------------

    upstream = dlogits

    # Traverse hidden layers in reverse order.
    for i in range(num_hidden - 1, -1, -1):

        # Propagate the gradient through the next layer's weights.
        d_activation = upstream @ params[i + 1][0].T

        # Apply the derivative of the hidden activation function.
        delta = d_activation * activation_prime(ss[i], kind)

        # Store the back-propagated delta for this hidden layer.
        deltas[i] = delta

        # Calculate gradients with respect to weights and biases.
        dW = zs[i].T @ delta
        db = np.sum(delta, axis=0)

        grads[i] = (dW, db)

        # Pass this layer's delta to the preceding hidden layer.
        upstream = delta

    return grads, deltas

# Step 6 - sgd_train
def sgd_train(params, x, y, kind, lr, n_updates, rng, batch_size=10):
    """Train a neural network using plain mini-batch stochastic gradient descent.

    Parameters
    ----------
    params : list of tuple
        Network parameters as (W, b) pairs. These are updated in place.
    x : numpy.ndarray
        Training inputs with shape (N, n_features).
    y : numpy.ndarray
        Integer class labels with shape (N,).
    kind : str
        Hidden-layer activation function: 'sigmoid', 'tanh',
        or 'softsign'.
    lr : float
        Learning rate.
    n_updates : int
        Number of SGD updates to perform.
    rng : numpy.random.Generator
        Random number generator used for mini-batch sampling.
    batch_size : int, default=10
        Number of examples in each mini-batch.

    Returns
    -------
    numpy.ndarray
        Float64 array containing the mini-batch cost measured
        immediately before each parameter update.
    """
    # Store the cost recorded before each SGD update.
    costs = np.empty(n_updates, dtype=np.float64)

    # Perform the requested number of SGD updates.
    for step in range(n_updates):

        # Randomly sample a mini-batch with replacement.
        idx = rng.integers(
            0,
            len(x),
            size=batch_size
        )

        # Select the corresponding inputs and labels.
        x_batch = x[idx]
        y_batch = y[idx]

        # Step 1: Forward propagation.
        zs, ss, logits = forward(
            params,
            x_batch,
            kind
        )

        # Step 2: Calculate softmax negative log-likelihood
        # and its gradient with respect to the output logits.
        cost, dlogits = softmax_nll(
            logits,
            y_batch
        )

        # Record the cost before updating the parameters.
        costs[step] = cost

        # Step 3: Backpropagation.
        grads, deltas = backward(
            params,
            zs,
            ss,
            dlogits,
            kind
        )

        # Step 4: Update every weight matrix and bias vector
        # in place using plain stochastic gradient descent.
        for (W, b), (dW, db) in zip(params, grads):
            W -= lr * dW
            b -= lr * db

    return costs

# Step 7 - layer_stats
def layer_stats(params, x, kind):
    """Calculate activation statistics for every hidden layer.

    Parameters
    ----------
    params : list of tuple
        Network parameters as (W, b) pairs.
    x : numpy.ndarray
        Input batch with shape (B, n_features).
    kind : str
        Hidden-layer activation function: 'sigmoid', 'tanh',
        or 'softsign'.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (L, 4), where L is the number
        of hidden layers.

        Each row contains:
        [mean, standard deviation, 2nd percentile, 98th percentile].

        Statistics are calculated over all units and examples
        within the corresponding hidden layer.
    """
    # Perform forward propagation through the network.
    zs, ss, logits = forward(params, x, kind)

    stats = []

    # Skip zs[0] (input) and exclude the output layer.
    for z in zs[1:]:

        # Flatten all activations across examples and units.
        values = z.ravel()

        # Calculate the required activation statistics.
        mean = np.mean(values)
        std = np.std(values)
        percentile_2 = np.percentile(values, 2)
        percentile_98 = np.percentile(values, 98)

        # Store statistics for the current hidden layer.
        stats.append([
            mean,
            std,
            percentile_2,
            percentile_98
        ])

    return np.asarray(stats, dtype=np.float64)

# Step 8 - watch_training
def watch_training(params, x, y, x_monitor, kind, lr, n_updates, n_checks, rng):
    """Train a network and monitor hidden-layer activation statistics.

    Parameters
    ----------
    params : list of tuple
        Network parameters (W, b), updated in place.
    x : numpy.ndarray
        Training inputs.
    y : numpy.ndarray
        Integer class labels for the training inputs.
    x_monitor : numpy.ndarray
        Fixed input batch used to monitor hidden-layer activations.
    kind : str
        Hidden-layer activation function: 'sigmoid', 'tanh',
        or 'softsign'.
    lr : float
        Learning rate for stochastic gradient descent.
    n_updates : int
        Total number of SGD updates.
    n_checks : int
        Number of monitoring checkpoints.
    rng : numpy.random.Generator
        Random number generator used for mini-batch sampling.

    Returns
    -------
    list of tuple
        A list containing (updates_done, stats) pairs.

        The first entry contains statistics before training.
        The remaining entries contain statistics after each
        checkpoint.

        Each stats array has shape (L, 4), where L is the
        number of hidden layers. Its columns are:
        mean, standard deviation, 2nd percentile, and
        98th percentile.
    """
    # Validate the number of monitoring checkpoints.
    if n_checks <= 0:
        raise ValueError("n_checks must be a positive integer")

    # Record activation statistics before training.
    history = [
        (0, layer_stats(params, x_monitor, kind))
    ]

    updates_done = 0

    # Train the network in chunks, recording statistics
    # after each checkpoint.
    for c in range(1, n_checks + 1):

        # Calculate the cumulative number of updates
        # required at the current checkpoint.
        target_updates = n_updates * c // n_checks

        # Determine how many additional updates are needed.
        chunk_updates = target_updates - updates_done

        # Train the network using the same random generator.
        if chunk_updates > 0:
            sgd_train(
                params,
                x,
                y,
                kind,
                lr,
                chunk_updates,
                rng
            )

        # Update the cumulative training count.
        updates_done = target_updates

        # Record activation statistics on the fixed monitoring set.
        stats = layer_stats(params, x_monitor, kind)

        history.append((updates_done, stats))

    return history

# Step 9 - variance_profile
def variance_profile(params, x, y, kind):
    """Measure activation and gradient variances across hidden layers.

    Parameters
    ----------
    params : list of tuple
        Network parameters as (W, b) pairs.
    x : numpy.ndarray
        Input batch with shape (B, n_features).
    y : numpy.ndarray
        Integer class labels with shape (B,).
    kind : str
        Hidden-layer activation function: 'sigmoid', 'tanh',
        or 'softsign'.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (L, 3), where L is the number
        of hidden layers.

        Each row contains:
        1. Variance of the hidden-layer activations.
        2. Variance of the back-propagated gradients (deltas).
        3. Variance of the incoming weight gradients (dW).

        Rows are ordered from the first hidden layer to the last.
    """
    # Step 1: Perform forward propagation.
    zs, ss, logits = forward(params, x, kind)

    # Step 2: Calculate the softmax negative log-likelihood
    # and its gradient with respect to the output logits.
    cost, dlogits = softmax_nll(logits, y)

    # Step 3: Perform backpropagation.
    grads, deltas = backward(
        params,
        zs,
        ss,
        dlogits,
        kind
    )

    # Number of hidden layers.
    num_hidden = len(ss)

    # Store the three variance measurements for each hidden layer.
    profile = np.empty((num_hidden, 3), dtype=np.float64)

    # Calculate variances layer by layer, from input upwards.
    for i in range(num_hidden):

        # Variance of the hidden-layer activations.
        activation_variance = np.var(zs[i + 1])

        # Variance of the back-propagated gradients.
        delta_variance = np.var(deltas[i])

        # Variance of the gradients of the incoming weights.
        weight_gradient_variance = np.var(grads[i][0])

        profile[i] = [
            activation_variance,
            delta_variance,
            weight_gradient_variance
        ]

    return profile

# Step 10 - linear_theory
def linear_theory(sizes, scheme):
    """Calculate theoretical variance multipliers for each network layer.

    Parameters
    ----------
    sizes : list or tuple of int
        Number of units in each layer, from input to output.
        Example: [784, 100, 10].
    scheme : str
        Weight initialization strategy:
        - 'standard'
        - 'normalized'

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (len(sizes) - 1, 2).

        Each row contains:
        1. n_in * Var[W]: activation variance multiplier.
        2. n_out * Var[W]: back-propagated gradient variance multiplier.
    """
    if scheme not in ("standard", "normalized"):
        raise ValueError(
            "scheme must be either 'standard' or 'normalized'"
        )

    factors = []

    # Calculate variance multipliers for every weight layer.
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):

        if scheme == "standard":
            # Standard initialization: a = 1 / sqrt(n_in).
            a = 1.0 / np.sqrt(n_in)

        else:
            # Normalized initialization:
            # a = sqrt(6 / (n_in + n_out)).
            a = np.sqrt(6.0 / (n_in + n_out))

        # Variance of a uniform distribution over [-a, a].
        var_w = (a ** 2) / 3.0

        # Forward activation and backward gradient multipliers.
        forward_factor = n_in * var_w
        backward_factor = n_out * var_w

        factors.append([
            forward_factor,
            backward_factor
        ])

    return np.asarray(factors, dtype=np.float64).reshape(-1, 2)

# Step 11 - jacobian_singular_values
def jacobian_singular_values(params, x, kind):
    """Calculate the mean singular value of each hidden-to-hidden Jacobian.

    Parameters
    ----------
    params : list of tuple
        Network parameters as (W, b) pairs.
    x : numpy.ndarray
        Input batch with shape (B, n_features).
    kind : str
        Hidden-layer activation function: 'sigmoid', 'tanh',
        or 'softsign'.

    Returns
    -------
    numpy.ndarray
        Float64 array of length L - 1, where L is the number
        of hidden layers.

        Each entry is the average of all singular values of
        the corresponding hidden-to-hidden layer's Jacobian,
        averaged over all examples in the batch.

        Results are ordered from the lowest hidden-layer
        transition upwards.
    """
    # Run the forward pass to obtain hidden-layer weighted sums.
    _, ss, _ = forward(params, x, kind)

    num_hidden = len(ss)

    # There are L - 1 hidden-to-hidden transitions.
    results = np.empty(
        max(num_hidden - 1, 0),
        dtype=np.float64
    )

    # Skip the first weight layer because its input is the
    # network input, not another hidden layer.
    for i in range(1, num_hidden):

        # Weight matrix connecting hidden layer i to hidden layer i+1.
        W = params[i][0]

        example_means = []

        # Calculate the Jacobian separately for every example.
        for sample in range(ss[i].shape[0]):

            # Derivative of the activation function for this example.
            derivative = activation_prime(ss[i][sample], kind)

            # Jacobian:
            # J = diag(f'(s)) @ W.T
            #
            # Multiplying each row of W.T by the corresponding
            # activation derivative is equivalent to the
            # diagonal matrix multiplication above.
            J = derivative[:, np.newaxis] * W.T

            # Compute all singular values of the Jacobian.
            singular_values = np.linalg.svd(
                J,
                compute_uv=False
            )

            # Calculate the mean singular value for this example.
            example_means.append(np.mean(singular_values))

        # Average the mean singular values across all examples.
        results[i - 1] = np.mean(example_means)

    return results

# Step 12 - run_configuration
def error_rate(params, x, y, kind):
    """Calculate the classification error rate of a neural network.

    Parameters
    ----------
    params : list of tuple
        Trained network parameters as (W, b) pairs.
    x : numpy.ndarray
        Input samples with shape (N, n_features).
    y : numpy.ndarray
        True integer class labels with shape (N,).
    kind : str
        Hidden-layer activation function: 'sigmoid', 'tanh',
        or 'softsign'.

    Returns
    -------
    float
        Fraction of input samples classified incorrectly.
    """
    # Obtain the network's output scores.
    _, _, logits = forward(params, x, kind)

    # Predict the class with the highest output score.
    predictions = np.argmax(logits, axis=1)

    # Calculate the fraction of incorrect predictions.
    return float(np.mean(predictions != y))


def run_configuration(data, kind, scheme, lr, n_updates,
                      seed=0, width=100, depth=5, n_checks=4):
    """Initialize, train, monitor, and evaluate one network configuration.

    Parameters
    ----------
    data : dict
        Dataset dictionary containing:
        x_train, y_train, x_val, y_val, x_test, and y_test.
    kind : str
        Hidden-layer activation function: 'sigmoid', 'tanh',
        or 'softsign'.
    scheme : str
        Weight initialization strategy: 'standard' or 'normalized'.
    lr : float
        Learning rate for stochastic gradient descent.
    n_updates : int
        Total number of SGD updates.
    seed : int, default=0
        Random seed used to initialize the random number generator.
    width : int, default=100
        Number of neurons in each hidden layer.
    depth : int, default=5
        Number of hidden layers.
    n_checks : int, default=4
        Number of activation-monitoring checkpoints.

    Returns
    -------
    dict
        Dictionary containing:
        - params: trained network parameters.
        - history: activation statistics recorded during training.
        - val_error: classification error on validation data.
        - test_error: classification error on test data.
    """
    # Create one random number generator for the entire experiment.
    rng = np.random.default_rng(seed)

    # Construct the network architecture.
    # The input and output dimensions are obtained from the dataset
    # and MNIST's 10 output classes, respectively.
    input_width = data["x_train"].shape[1]

    sizes = [input_width] + [width] * depth + [10]

    # Initialize the network using the selected initialization scheme.
    params = init_network(sizes, scheme, rng)

    # Use the first 300 test examples as a fixed monitoring dataset.
    x_monitor = data["x_test"][:300]

    # Train the network and record hidden-layer activation statistics.
    history = watch_training(
        params,
        data["x_train"],
        data["y_train"],
        x_monitor,
        kind,
        lr,
        n_updates,
        n_checks,
        rng
    )

    # Evaluate classification error on the validation dataset.
    val_error = error_rate(
        params,
        data["x_val"],
        data["y_val"],
        kind
    )

    # Evaluate classification error on the test dataset.
    test_error = error_rate(
        params,
        data["x_test"],
        data["y_test"],
        kind
    )

    # Return the trained network and evaluation results.
    return {
        "params": params,
        "history": history,
        "val_error": val_error,
        "test_error": test_error
    }

# Step 13 - compare_configurations
def compare_configurations(data, kinds, schemes, lrs, n_updates,
                           seed=0, width=100, depth=5):
    """Compare activation and initialization combinations.

    For each activation-initialization pair, train one network
    for every candidate learning rate and select the learning
    rate that produces the lowest validation error.

    Parameters
    ----------
    data : dict
        Dataset dictionary containing training, validation,
        and test inputs and labels.
    kinds : list of str
        Activation functions to compare:
        'sigmoid', 'tanh', and 'softsign'.
    schemes : list of str
        Weight initialization strategies:
        'standard' and 'normalized'.
    lrs : list of float
        Candidate learning rates.
    n_updates : int
        Number of SGD updates for each experiment.
    seed : int, default=0
        Random seed used for every learning-rate experiment.
    width : int, default=100
        Number of neurons in each hidden layer.
    depth : int, default=5
        Number of hidden layers.

    Returns
    -------
    list of dict
        One dictionary for each activation-initialization pair,
        in the original loop order.

        Each dictionary contains:
        - kind: selected activation function.
        - scheme: selected initialization strategy.
        - lr: learning rate with the lowest validation error.
        - val_error: validation error of the selected run.
        - test_error: test error of the selected run.
        - result: complete result dictionary from run_configuration.

        Ties in validation error are resolved by selecting
        the earliest learning rate in lrs.
    """
    results = []

    # Iterate over activation functions first, then initialization schemes.
    for kind in kinds:
        for scheme in schemes:

            best_lr = None
            best_result = None
            best_val_error = float("inf")

            # Evaluate every candidate learning rate.
            for lr in lrs:

                # Run the experiment using the same seed for each
                # learning rate to ensure consistent initialization
                # and random mini-batch sampling.
                result = run_configuration(
                    data=data,
                    kind=kind,
                    scheme=scheme,
                    lr=lr,
                    n_updates=n_updates,
                    seed=seed,
                    width=width,
                    depth=depth
                )

                # Select the run with the lowest validation error.
                # Using < instead of <= preserves the earliest
                # learning rate when validation errors are tied.
                if best_result is None or result["val_error"] < best_val_error:
                    best_val_error = result["val_error"]
                    best_lr = lr
                    best_result = result

            # Ensure that at least one learning rate was evaluated.
            if best_result is None:
                raise ValueError("lrs must contain at least one learning rate")

            # Store the selected configuration and its results.
            results.append({
                "kind": kind,
                "scheme": scheme,
                "lr": best_lr,
                "val_error": best_result["val_error"],
                "test_error": best_result["test_error"],
                "result": best_result
            })

    return results

