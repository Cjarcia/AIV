"""
train_model.py
Trains the AMV autopilot from recorded driving (behavior cloning).

Input:  drive_*.csv files from robot_link_3d.py (time, command, d0..d71)
Output: autopilot_model.npz, loaded by robot_link_3d.py (press P for autopilot)

The network copies your steering: 72 lidar distances in, FORWARD / LEFT / RIGHT out.
Only numpy is needed. Training takes a few seconds on any CPU.

Usage:
    py train_model.py data
    py train_model.py data --epochs 60 --hidden 32

What it does:
  1. Loads every CSV in the folder.
  2. Removes bad frames: lidar restarts (time gaps), frames with too many empty
     readings, and STOP / BACKWARD rows (the autopilot only steers).
  3. Tests the model honestly: each recording is held out once and the model is
     trained on the others ("leave one recording out").
  4. Trains the final model on all recordings and saves it.

Author: Cristian Garcia
"""

import argparse
import glob
import os

import numpy as np

CLASSES = ["FORWARD", "LEFT", "RIGHT"]
NUM_BINS = 72
MAX_RANGE_MM = 4000

# Bin i -> bin (-i): mirrors the scan left/right, so LEFT and RIGHT swap
MIRROR = (NUM_BINS - np.arange(NUM_BINS)) % NUM_BINS
MIRROR_LABEL = np.array([0, 2, 1])


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_recording(path, gap_s=0.5, settle_s=1.0, max_empty=0.3):
    """Returns (raw distances in mm, labels, stats) for one CSV after cleaning."""
    with open(path) as f:
        header = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f if line.strip()]

    t = np.array([float(r[0]) for r in rows])
    cmd = np.array([r[1] for r in rows])
    d = np.array([[float(v) for v in r[2:2 + NUM_BINS]] for r in rows])

    keep = np.ones(len(rows), dtype=bool)

    # Skip frames right after a time gap (lidar restarting after a voltage dip)
    gap_idx = np.where(np.diff(t) > gap_s)[0] + 1
    for i in gap_idx:
        keep &= ~((t >= t[i]) & (t < t[i] + settle_s))

    # Skip frames with too many empty readings
    keep &= (d == 0).mean(axis=1) <= max_empty

    # Only steering commands
    keep &= np.isin(cmd, CLASSES)

    labels = np.array([CLASSES.index(c) for c in cmd[keep]])
    stats = {"rows": len(rows), "kept": int(keep.sum()), "gaps": len(gap_idx)}
    return d[keep], labels, stats


def to_features(d):
    """mm distances -> network input in 0..1. Empty (0) means nothing there -> far."""
    x = d.astype(np.float32).copy()
    x[x == 0] = MAX_RANGE_MM
    return np.minimum(x, MAX_RANGE_MM) / MAX_RANGE_MM


def front_distance(d, half_bins=6):
    """Closest reading within +/- 30 degrees of straight ahead (mm)."""
    x = d.copy()
    x[x == 0] = MAX_RANGE_MM
    idx = [k % NUM_BINS for k in range(-half_bins, half_bins + 1)]
    return x[:, idx].min(axis=1)


# ----------------------------------------------------------------------------
# Network: 72 -> hidden -> hidden/2 -> 3, ReLU, softmax
# ----------------------------------------------------------------------------

def init_net(sizes, rng):
    net = {}
    for i in range(len(sizes) - 1):
        net[f"W{i + 1}"] = rng.normal(0, np.sqrt(2.0 / sizes[i]), (sizes[i], sizes[i + 1])).astype(np.float32)
        net[f"b{i + 1}"] = np.zeros(sizes[i + 1], dtype=np.float32)
    return net


def forward(net, x):
    """Returns class probabilities and the layer outputs needed for training."""
    acts = [x]
    n_layers = len(net) // 2
    h = x
    for i in range(1, n_layers + 1):
        z = h @ net[f"W{i}"] + net[f"b{i}"]
        h = np.maximum(z, 0) if i < n_layers else z
        acts.append(h)
    z = h - h.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return p, acts


def train_net(x, y, hidden=32, epochs=40, lr=2e-3, l2=1e-4, batch=128, seed=0, balance=0.5):
    rng = np.random.default_rng(seed)
    net = init_net([x.shape[1], hidden, hidden // 2, len(CLASSES)], rng)
    n_layers = len(net) // 2

    # Class weights so rare turns count as much as common FORWARD
    counts = np.bincount(y, minlength=len(CLASSES)).astype(np.float32)
    # balance = 1: fully balanced, 0.5: square root (gentler), 0: off
    class_w = (counts.sum() / (len(CLASSES) * np.maximum(counts, 1))) ** balance

    # Adam optimizer state
    m = {k: np.zeros_like(v) for k, v in net.items()}
    v = {k: np.zeros_like(v) for k, v in net.items()}
    step = 0

    for _ in range(epochs):
        order = rng.permutation(len(x))
        for s in range(0, len(x), batch):
            idx = order[s:s + batch]
            xb, yb = x[idx], y[idx]
            p, acts = forward(net, xb)

            # Gradient of weighted cross-entropy w.r.t. the output layer
            w = class_w[yb][:, None]
            g = p.copy()
            g[np.arange(len(yb)), yb] -= 1
            g *= w / w.sum()

            grads = {}
            for i in range(n_layers, 0, -1):
                grads[f"W{i}"] = acts[i - 1].T @ g + l2 * net[f"W{i}"]
                grads[f"b{i}"] = g.sum(axis=0)
                if i > 1:
                    g = (g @ net[f"W{i}"].T) * (acts[i - 1] > 0)

            step += 1
            for k in net:
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                m_hat = m[k] / (1 - 0.9 ** step)
                v_hat = v[k] / (1 - 0.999 ** step)
                net[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return net


def with_mirror(d, y):
    """Doubles the data by flipping every scan left/right (and swapping LEFT/RIGHT)."""
    return np.vstack([d, d[:, MIRROR]]), np.concatenate([y, MIRROR_LABEL[y]])


def balanced_accuracy(y, pred):
    per_class = [np.mean(pred[y == c] == c) for c in range(len(CLASSES)) if np.any(y == c)]
    return float(np.mean(per_class))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="folder with drive_*.csv files")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--balance", type=float, default=0.5,
                        help="how much to boost rare turns: 0 = off, 0.5 = gentle (default), 1 = full")
    parser.add_argument("--out", default="autopilot_model.npz")
    parser.add_argument("--no-test", action="store_true", help="skip the hold-out test (faster)")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.folder, "*.csv")))
    if not files:
        print(f"No CSV files in {args.folder}")
        return

    data = []
    print(f"{'recording':<28}{'rows':>7}{'kept':>7}{'gaps':>6}   FORWARD  LEFT  RIGHT")
    for f in files:
        d, y, st = load_recording(f)
        data.append((os.path.basename(f), d, y))
        mix = np.bincount(y, minlength=3) / max(len(y), 1) * 100
        print(f"{os.path.basename(f):<28}{st['rows']:>7}{st['kept']:>7}{st['gaps']:>6}"
              f"   {mix[0]:6.0f}% {mix[1]:4.0f}% {mix[2]:5.0f}%")

    all_d = np.vstack([d for _, d, _ in data])
    all_y = np.concatenate([y for _, _, y in data])
    print(f"\nTotal training rows: {len(all_y)}")

    # Honest test: hold out one recording at a time
    if not args.no_test and len(data) > 1:
        print("\nTesting (each recording held out once):")
        all_pred = []
        all_true = []
        all_front = []
        all_probs = []
        for i, (name, d_test, y_test) in enumerate(data):
            d_tr = np.vstack([d for j, (_, d, _) in enumerate(data) if j != i])
            y_tr = np.concatenate([y for j, (_, _, y) in enumerate(data) if j != i])
            d_tr, y_tr = with_mirror(d_tr, y_tr)
            net = train_net(to_features(d_tr), y_tr, args.hidden, args.epochs, balance=args.balance)
            p, _ = forward(net, to_features(d_test))
            pred = p.argmax(axis=1)
            print(f"  {name:<28} accuracy {np.mean(pred == y_test):5.1%}   balanced {balanced_accuracy(y_test, pred):5.1%}")
            all_pred.append(pred)
            all_probs.append(p)
            all_true.append(y_test)
            all_front.append(front_distance(d_test))

        pred = np.concatenate(all_pred)
        true = np.concatenate(all_true)
        front = np.concatenate(all_front)
        all_p = np.vstack(all_probs)
        print(f"\n  Overall: accuracy {np.mean(pred == true):.1%}, balanced {balanced_accuracy(true, pred):.1%} "
              f"(random guessing = 33%)")

        turned = true > 0
        print(f"  When you turned, the model picked the same direction {np.mean(np.where(all_p[turned, 1] > all_p[turned, 2], 1, 2) == true[turned]):.0%} of the time (coin flip = 50%)")

        print("\n  Confusion (rows = what you did, columns = what the model said):")
        print(f"  {'':>10}" + "".join(f"{c:>10}" for c in CLASSES))
        for c in range(3):
            row = [np.sum((true == c) & (pred == k)) for k in range(3)]
            print(f"  {CLASSES[c]:>10}" + "".join(f"{v:>10}" for v in row))

        print("\n  Behavior by distance to the nearest thing ahead (+/-30 deg):")
        print(f"  {'front':>14}{'frames':>8}   you turned   model turns")
        for lo, hi in [(0, 400), (400, 700), (700, 1200), (1200, 99999)]:
            s = (front >= lo) & (front < hi)
            if s.sum():
                label = f"{lo}-{hi} mm" if hi < 99999 else f">{lo} mm"
                print(f"  {label:>14}{s.sum():>8}   {np.mean(true[s] > 0):10.0%}   {np.mean(pred[s] > 0):11.0%}")

    # Final model on everything
    print("\nTraining final model on all recordings...")
    d_tr, y_tr = with_mirror(all_d, all_y)
    net = train_net(to_features(d_tr), y_tr, args.hidden, args.epochs, balance=args.balance)
    np.savez(args.out, classes=np.array(CLASSES), max_range_mm=MAX_RANGE_MM, **net)
    n_params = sum(v.size for v in net.values())
    print(f"Saved {args.out} ({n_params} weights). Copy it next to robot_link_3d.py and press P to drive.")


if __name__ == "__main__":
    main()
