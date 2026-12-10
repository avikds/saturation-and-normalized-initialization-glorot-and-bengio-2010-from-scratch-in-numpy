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

## Results

```
[1] MNIST subsets: 10000 training, 2000 validation, 2000 test digits; 300 test digits to monitor
    network: 784 -> 5 hidden layers of 100 -> softmax over 10 classes, biases 0
    paper:   5 hidden layers of 1000 units, 50000 training digits, learning rate chosen on validation
             error after 5 million updates. Here: 100 units, 5000 updates of 10 digits, rate chosen
             from 0.03, 0.1, 0.3. Plain SGD on mini-batches of 10 and the negative log-likelihood, as in the paper.

[2] Just after initialization, tanh network, 300 test digits (layer 1 is the lowest hidden layer)
    standard initialization, layers 1..5
      Var[activations] / Var[layer 1]          1.000   0.370   0.113   0.039   0.013
      Var[dCost/ds] / Var[at layer 5]          0.010   0.034   0.108   0.330   1.000
      Var[dCost/dW] / Var[at layer 1]          1.000   0.940   1.016   0.987   1.005
      measured shrink of Var[dCost/ds] per layer going down (layers 5 -> 1): 0.315; linear theory n_out Var[W] = 0.333
    normalized initialization, layers 1..5
      Var[activations] / Var[layer 1]          1.000   0.858   0.648   0.559   0.486
      Var[dCost/ds] / Var[at layer 5]          0.369   0.517   0.691   0.838   1.000
      Var[dCost/dW] / Var[at layer 1]          1.000   1.761   1.819   1.698   1.785
      measured shrink of Var[dCost/ds] per layer going down (layers 5 -> 1): 0.780; linear theory n_out Var[W] = 1.000
    the paper: with the standard heuristic the back-propagated gradients shrink going down while the
    weight gradients keep the same variance in every layer; the normalized initialization keeps both level.

    average singular value of the Jacobian dz(i+1)/dz(i), hidden layers 1->2 .. 4->5, 300 test digits
      sigmoid  standard     0.121   0.121   0.119   0.120
      sigmoid  normalized   0.204   0.204   0.199   0.200
      tanh     standard     0.483   0.491   0.487   0.491
      tanh     normalized   0.738   0.771   0.773   0.788
      softsign standard     0.427   0.460   0.469   0.481
      softsign normalized   0.588   0.657   0.684   0.713
    the paper (tanh): about 0.8 with the normalized initialization, 0.5 with the standard one.

[3] training 5-hidden-layer nets, 5000 updates each, for every learning rate in [0.03, 0.1, 0.3]
    activation  initialization  chosen rate  validation error  test error   paper's MNIST test error
    sigmoid     standard               0.03            90.40%      89.80%   2.21%
    sigmoid     normalized             0.03            90.40%      89.80%   not run in the paper
    tanh        standard               0.10             6.75%       6.60%   1.76%
    tanh        normalized             0.10             6.25%       5.45%   1.64%
    softsign    standard               0.10             7.70%       7.75%   1.64%
    softsign    normalized             0.10             6.30%       5.40%   1.72%
    the paper on its harder synthetic shape images: tanh 27.15%, tanh normalized 15.60%, softsign 16.27%,
    softsign normalized 16.06%, sigmoid 82.61%. Every sigmoid net here still predicts almost one class.

[4] sigmoid, standard initialization, rate 0.3: mean activation of each hidden layer, 300 monitored digits
    updates    layer 1  layer 2  layer 3  layer 4  layer 5 (top)   top-layer std
          0     0.502   0.492   0.499   0.495   0.497      0.074
        500     0.502   0.494   0.525   0.653   0.075      0.004
       1000     0.502   0.496   0.536   0.690   0.047      0.002
       1500     0.502   0.497   0.543   0.710   0.036      0.001
       2000     0.502   0.498   0.548   0.724   0.030      0.001
       2500     0.502   0.498   0.552   0.733   0.026      0.001
       3000     0.502   0.499   0.556   0.741   0.023      0.001
       3500     0.502   0.499   0.558   0.747   0.021      0.001
       4000     0.502   0.500   0.560   0.752   0.020      0.000
       4500     0.502   0.500   0.562   0.757   0.018      0.000
       5000     0.502   0.500   0.564   0.761   0.017      0.000
    the top layer is driven to its saturation value 0 while the others stay at or above 0.5, larger nearer the top,
    as in the paper; the five-layer net does not escape within this budget (the paper's never escaped).

    with four hidden layers and a rate of 1.0, mean activation every 500 updates:
    updates    layer 1  layer 2  layer 3  layer 4 (top)   top-layer std
          0     0.502   0.492   0.499   0.495      0.070
        500     0.516   0.560   0.759   0.015      0.001
       1000     0.507   0.531   0.738   0.018      0.002
       1500     0.307   0.429   0.510   0.084      0.074
       2000     0.197   0.384   0.376   0.121      0.098
       2500     0.167   0.354   0.348   0.132      0.113
       3000     0.147   0.311   0.395   0.102      0.136
       3500     0.156   0.255   0.354   0.107      0.146
       4000     0.165   0.222   0.300   0.123      0.158
       4500     0.173   0.194   0.268   0.130      0.165
       5000     0.158   0.193   0.277   0.114      0.156
       5500     0.164   0.195   0.278   0.106      0.165
       6000     0.148   0.197   0.258   0.110      0.153
    test error after 6000 updates: 9.20%. The top layer leaves 0 after a long
    plateau and, at the same time, the first layer moves toward its own saturation, as the paper describes.

[5] 98th percentile of each hidden layer during training (standard initialization)
    tanh: updates, then layers 1..5
            0   0.397  0.232  0.135  0.081  0.048
         1250   0.984  0.959  0.952  0.946  0.963
         2500   0.997  0.983  0.975  0.974  0.981
         3750   0.999  0.991  0.986  0.985  0.986
         5000   0.999  0.994  0.991  0.989  0.991
    softsign: updates, then layers 1..5
            0   0.296  0.156  0.086  0.051  0.029
         1250   0.703  0.569  0.538  0.558  0.606
         2500   0.768  0.622  0.580  0.585  0.625
         3750   0.795  0.644  0.605  0.601  0.637
         5000   0.814  0.662  0.630  0.623  0.659

    at the end of training: share of activation values near the asymptotes (|z| > 0.95) and in the
    knees (0.6 <= |z| <= 0.9), layers 1..5, on the 300 monitored digits
      tanh     standard   near asymptotes  0.27  0.21  0.20  0.18  0.17   in the knees  0.29  0.33  0.35  0.38  0.35
      tanh     normalized near asymptotes  0.27  0.29  0.26  0.23  0.22   in the knees  0.30  0.30  0.32  0.34  0.34
      softsign standard   near asymptotes  0.00  0.00  0.00  0.00  0.00   in the knees  0.42  0.14  0.08  0.07  0.12
      softsign normalized near asymptotes  0.00  0.00  0.00  0.00  0.00   in the knees  0.37  0.17  0.10  0.08  0.11
    the paper: with the standard heuristic tanh saturates its lowest layer first, then the next one up;
    softsign layers saturate less and together. After long training the paper finds most softsign values in
    the knees. After 5000 updates no softsign value here is near its asymptotes, while a large share of the
    tanh values already is, more of them in the lower layers when the standard heuristic is used.

[6] back-propagated gradient variance after training, relative to layer 5 (tanh)
    standard     4.801   2.768   1.617   1.101   1.000
    normalized   4.271   2.538   1.656   1.157   1.000
    the paper found that the shrinking with depth seen at initialization reverses quickly during learning.
```
