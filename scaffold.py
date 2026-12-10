"""
Saturation and Normalized Initialization (Glorot and Bengio, 2010) from Scratch in NumPy scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Saturation and Normalized Initialization (Glorot and Bengio, 2010) from Scratch in NumPy.

Story: build deep networks of sigmoid, tanh and softsign units, look inside them
just after the standard and the normalized initialization (activation and
gradient variances layer by layer, the paper's linear theory, Jacobian singular
values), then train all six combinations on MNIST digits while watching every
hidden layer: the top sigmoid layer falls to 0 at once, a four-layer sigmoid net
slowly escapes, tanh saturates from the bottom layer up, softsign saturates
far less. Each learning rate is chosen on validation digits and the test
errors are printed next to the paper's. Takes about two minutes on a CPU.
"""
import numpy as np


def load_mnist(n_train, n_val, n_test, seed=0):
    """Random subsets of MNIST as a dict of flat arrays. "x_train", "x_val", "x_test" are float64 arrays of shape
    (n, 784) with grey levels scaled to 0..1 (0 = background, 1 = full ink); "y_train", "y_val", "y_test" are int64
    digit labels 0-9. The validation digits come from the MNIST training set and never overlap the training digits,
    the test digits come from the MNIST test set. The same seed always gives the same subsets."""
    import dml_data
    ds = dml_data.load("mnist")
    rng = np.random.default_rng(seed)
    tr = rng.permutation(len(ds.y_train))
    te = rng.permutation(len(ds.y_test))[:n_test]
    a, b = tr[:n_train], tr[n_train:n_train + n_val]
    flat = lambda v: v.reshape(len(v), 784).astype(np.float64) / 255.0
    return {"x_train": flat(ds.x_train[a]), "y_train": ds.y_train[a].astype(np.int64),
            "x_val": flat(ds.x_train[b]), "y_val": ds.y_train[b].astype(np.int64),
            "x_test": flat(ds.x_test[te]), "y_test": ds.y_test[te].astype(np.int64)}


def fmt(values, width=7, digits=3):
    return " ".join(f"{v:{width}.{digits}f}" for v in values)


def main():
    N_TRAIN, N_VAL, N_TEST = 10000, 2000, 2000
    WIDTH, DEPTH = 100, 5
    N_UPDATES = 5000
    LRS = [0.03, 0.1, 0.3]
    KINDS = ["sigmoid", "tanh", "softsign"]
    SCHEMES = ["standard", "normalized"]
    sizes = [784] + [WIDTH] * DEPTH + [10]

    # ---- 1. Setup ----
    data = load_mnist(N_TRAIN, N_VAL, N_TEST, seed=0)
    x_mon, y_mon = data["x_test"][:300], data["y_test"][:300]
    print("[1] MNIST subsets: 10000 training, 2000 validation, 2000 test digits; 300 test digits to monitor")
    print("    network: 784 -> 5 hidden layers of 100 -> softmax over 10 classes, biases 0")
    print("    paper:   5 hidden layers of 1000 units, 50000 training digits, learning rate chosen on validation")
    print("             error after 5 million updates. Here: 100 units, 5000 updates of 10 digits, rate chosen")
    print("             from 0.03, 0.1, 0.3. Plain SGD on mini-batches of 10 and the negative log-likelihood, as in the paper.")

    # ---- 2. At initialization ----
    print("\n[2] Just after initialization, tanh network, 300 test digits (layer 1 is the lowest hidden layer)")
    for scheme in SCHEMES:
        params = init_network(sizes, scheme, np.random.default_rng(0))
        v = variance_profile(params, x_mon, y_mon, "tanh")
        theory = linear_theory(sizes, scheme)
        print(f"    {scheme} initialization, layers 1..5")
        print(f"      Var[activations] / Var[layer 1]        {fmt(v[:, 0] / v[0, 0])}")
        print(f"      Var[dCost/ds] / Var[at layer 5]        {fmt(v[:, 1] / v[4, 1])}")
        print(f"      Var[dCost/dW] / Var[at layer 1]        {fmt(v[:, 2] / v[0, 2])}")
        print(f"      measured shrink of Var[dCost/ds] per layer going down (layers 5 -> 1): "
              f"{(v[0, 1] / v[4, 1]) ** 0.25:.3f}; linear theory n_out Var[W] = {theory[2, 1]:.3f}")
    print("    the paper: with the standard heuristic the back-propagated gradients shrink going down while the")
    print("    weight gradients keep the same variance in every layer; the normalized initialization keeps both level.")

    print("\n    average singular value of the Jacobian dz(i+1)/dz(i), hidden layers 1->2 .. 4->5, 300 test digits")
    for kind in KINDS:
        for scheme in SCHEMES:
            sv = jacobian_singular_values(init_network(sizes, scheme, np.random.default_rng(0)), x_mon, kind)
            print(f"      {kind:8s} {scheme:10s} {fmt(sv)}")
    print("    the paper (tanh): about 0.8 with the normalized initialization, 0.5 with the standard one.")

    # ---- 3. Training all six configurations ----
    print(f"\n[3] training 5-hidden-layer nets, {N_UPDATES} updates each, for every learning rate in {LRS}")
    rows = compare_configurations(data, KINDS, SCHEMES, LRS, N_UPDATES, seed=0, width=WIDTH, depth=DEPTH)
    paper = {("softsign", "standard"): 1.64, ("softsign", "normalized"): 1.72, ("tanh", "standard"): 1.76,
             ("tanh", "normalized"): 1.64, ("sigmoid", "standard"): 2.21}
    print("    activation  initialization  chosen rate  validation error  test error   paper's MNIST test error")
    for r in rows:
        ref = paper.get((r["kind"], r["scheme"]))
        ref_text = f"{ref:.2f}%" if ref is not None else "not run in the paper"
        print(f"    {r['kind']:10s}  {r['scheme']:14s}  {r['lr']:11.2f}  {100 * r['val_error']:15.2f}%  "
              f"{100 * r['test_error']:9.2f}%   {ref_text}")
    print("    the paper on its harder synthetic shape images: tanh 27.15%, tanh normalized 15.60%, softsign 16.27%,")
    print("    softsign normalized 16.06%, sigmoid 82.61%. Every sigmoid net here still predicts almost one class.")
    by = {(r["kind"], r["scheme"]): r for r in rows}

    # ---- 4. The sigmoid's top layer ----
    sig = run_configuration(data, "sigmoid", "standard", 0.3, N_UPDATES, seed=0, width=WIDTH, depth=DEPTH, n_checks=10)
    print("\n[4] sigmoid, standard initialization, rate 0.3: mean activation of each hidden layer, 300 monitored digits")
    print("    updates    layer 1  layer 2  layer 3  layer 4  layer 5 (top)   top-layer std")
    for t, st in sig["history"]:
        print(f"    {t:7d}   {fmt(st[:, 0], 7, 3)}   {st[4, 1]:8.3f}")
    print("    the top layer is driven to its saturation value 0 while the others stay at or above 0.5, larger nearer the top,")
    print("    as in the paper; the five-layer net does not escape within this budget (the paper's never escaped).")
    print("\n    with four hidden layers and a rate of 1.0, mean activation every 500 updates:")
    four = run_configuration(data, "sigmoid", "standard", 1.0, 6000, seed=0, width=WIDTH, depth=4, n_checks=12)
    print("    updates    layer 1  layer 2  layer 3  layer 4 (top)   top-layer std")
    for t, st in four["history"]:
        print(f"    {t:7d}   {fmt(st[:, 0], 7, 3)}   {st[3, 1]:8.3f}")
    print(f"    test error after 6000 updates: {100 * four['test_error']:.2f}%. The top layer leaves 0 after a long")
    print("    plateau and, at the same time, the first layer moves toward its own saturation, as the paper describes.")

    # ---- 5. tanh and softsign during and after training ----
    print("\n[5] 98th percentile of each hidden layer during training (standard initialization)")
    for kind in ("tanh", "softsign"):
        print(f"    {kind}: updates, then layers 1..5")
        for t, st in by[(kind, "standard")]["result"]["history"]:
            print(f"      {t:7d}  {fmt(st[:, 3], 6, 3)}")
    print("\n    at the end of training: share of activation values near the asymptotes (|z| > 0.95) and in the")
    print("    knees (0.6 <= |z| <= 0.9), layers 1..5, on the 300 monitored digits")
    for kind in ("tanh", "softsign"):
        for scheme in SCHEMES:
            zs = forward(by[(kind, scheme)]["result"]["params"], x_mon, kind)[0][1:]
            near = [float((np.abs(z) > 0.95).mean()) for z in zs]
            knee = [float(((np.abs(z) >= 0.6) & (np.abs(z) <= 0.9)).mean()) for z in zs]
            print(f"      {kind:8s} {scheme:10s} near asymptotes {fmt(near, 5, 2)}   in the knees {fmt(knee, 5, 2)}")
    print("    the paper: with the standard heuristic tanh saturates its lowest layer first, then the next one up;")
    print("    softsign layers saturate less and together. After long training the paper finds most softsign values in")
    print("    the knees. After 5000 updates no softsign value here is near its asymptotes, while a large share of the")
    print("    tanh values already is, more of them in the lower layers when the standard heuristic is used.")

    # ---- 6. Back-propagated gradients after training ----
    print("\n[6] back-propagated gradient variance after training, relative to layer 5 (tanh)")
    for scheme in SCHEMES:
        v = variance_profile(by[("tanh", scheme)]["result"]["params"], x_mon, y_mon, "tanh")
        print(f"    {scheme:10s} {fmt(v[:, 1] / v[4, 1])}")
    print("    the paper found that the shrinking with depth seen at initialization reverses quickly during learning.")


if __name__ == "__main__":
    main()

