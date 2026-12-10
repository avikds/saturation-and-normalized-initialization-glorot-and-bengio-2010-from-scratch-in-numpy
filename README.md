# Saturation and Normalized Initialization (Glorot and Bengio, 2010) from Scratch in NumPy

Understanding the Difficulty of Training Deep Feedforward Neural Networks (Glorot and Bengio, 2010), rebuilt in NumPy with every gradient written by hand. Build the paper's deep networks: five hidden layers of sigmoid, hyperbolic tangent or softsign units, a softmax output trained on the negative log-likelihood, and plain stochastic gradient descent on mini-batches of ten. Write the paper's two initializations, the standard U[-1/sqrt(n), 1/sqrt(n)] heuristic and the normalized initialization with variance 2/(n_in + n_out). Then use the paper's investigative tools on real MNIST digits: watch the mean, spread and percentiles of every hidden layer while the network trains, and see the top sigmoid layer driven to 0 within a few hundred updates while the layers below it sit above 0.5; measure the variance of the activations and of the back-propagated gradients layer by layer at initialization and compare them with the paper's linear theory; compute the average singular value of every layer's Jacobian, about 0.5 with the standard initialization and 0.8 with the normalized one, as the paper reports. Finally train all six combinations of activation and initialization, pick each learning rate on validation digits as the paper does, and compare their test errors with the paper's.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** activation
- [x] **2.** init_network
- [x] **3.** forward
- [x] **4.** softmax_nll
- [x] **5.** backward
- [x] **6.** sgd_train
- [x] **7.** layer_stats
- [x] **8.** watch_training
- [x] **9.** variance_profile
- [x] **10.** linear_theory
- [x] **11.** jacobian_singular_values
- [x] **12.** run_configuration
- [x] **13.** compare_configurations

---

Built on Deep-ML.
