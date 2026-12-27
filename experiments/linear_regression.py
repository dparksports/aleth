"""Fit y = 2x by gradient descent, with the model `aleth emit` writes from examples/gradient.ax.

`aleth experiment experiments/linear-regression.json` runs this once per seed.  The learning is
the program's own `train` and `loss`; this file only draws the data, calls them, and writes one
JSON line of metrics per epoch to `metrics.jsonl` in the directory it is given.
"""
import argparse
import importlib.util
import json
import os
import random
import sys


def load(path):
    spec = importlib.util.spec_from_file_location('model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description='Train the gradient-descent model on y = 2x and log the held-out error.')
    parser.add_argument('--model', required=True, help='the code `aleth emit` wrote')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', required=True, help='where metrics.jsonl is written')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--steps', type=int, default=1, help='gradient steps taken on each observation')
    parser.add_argument('--points', type=int, default=12, help='training observations')
    parser.add_argument('--heldout', type=int, default=200, help='points the error is measured on; never trained on')
    args = parser.parse_args()
    sys.setrecursionlimit(20000)                 # `train` recurses once per step

    model = load(args.model)
    n = 1                                        # one weight: y = w·x
    rng = random.Random(args.seed)
    train = [(x, 2.0 * x) for x in (rng.uniform(-2.0, 2.0) for _ in range(args.points))]
    heldout = [(x, 2.0 * x) for x in (rng.uniform(-2.0, 2.0) for _ in range(args.heldout))]
    w = [rng.uniform(-1.0, 1.0)]                 # where the search starts
    rate = model.rate                            # the learning rate the program states, as the gate checked it

    with open(os.path.join(args.out, 'metrics.jsonl'), 'w', encoding='utf-8') as log:
        for epoch in range(1, args.epochs + 1):
            for x, t in train:
                w = model.train(args.steps, n, rate, w, [x], t)
            error = sum(model.loss(n, w, [x], t) for x, t in heldout) / len(heldout)
            log.write(json.dumps({'step': epoch, 'heldout_mse': error}) + '\n')
            log.flush()


if __name__ == '__main__':
    main()
