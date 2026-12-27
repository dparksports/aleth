"""Train a network written in Aleth, in PyTorch.  The fixed run template of the harness.

An experiment whose backend is `torch` runs this once for each seed:

    {python} experiments/torch_train.py --model {model} --function mlp --data my_data.py \
                                        --seed {seed} --out {out} --steps 2000 --rate 0.01

`--model` is the code `aleth emit --lang torch` wrote; the harness writes it into the run
directory.  `--function` is the network in it.  The network is a function whose arguments are,
in order, its dimensions, its parameters, and then its input.  `--data` is a module of the
scientist's own that supplies the three things the template cannot know:

    def dimensions():            return [4, 8, 3]                  # the leading integer arguments, in order
    def parameters(seed):        return [torch.zeros(8, 4), ...]   # the trainable tensors, in order
    def load(split, seed):       return x, y                       # 'train' or 'test', as tensors

The template is fixed on purpose.  It seeds everything from `--seed`, trains on the 'train'
split only, reads the 'test' split only when it logs, and writes one JSON line per log point to
`metrics.jsonl`.  A scientist changes the configuration, the data module or the program, not
this file: a run record names the hash of whatever each seed ran.

PyTorch is not installed where Aleth is developed, so this file is checked only for being valid
Python.  Its first real run is a step to take where PyTorch exists, and to record.
"""
import argparse
import importlib.util
import json
import os
import random
import time


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description='Train an Aleth network with PyTorch and log its losses.')
    parser.add_argument('--model', required=True)
    parser.add_argument('--function', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--rate', type=float, default=0.01)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--loss', choices=('mse', 'cross_entropy'), default='mse')
    parser.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--log-every', type=int, default=100)
    args = parser.parse_args()

    import torch                                          # here, so that `--help` works without PyTorch
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    dtype, device = getattr(torch, args.dtype), torch.device(args.device)
    net = getattr(load(args.model, 'model'), args.function)
    data = load(args.data, 'data')
    dimensions = list(data.dimensions())
    parameters = [p.to(device=device, dtype=dtype).requires_grad_(True) for p in data.parameters(args.seed)]
    x_train, y_train = (t.to(device=device, dtype=dtype) for t in data.load('train', args.seed))
    x_test, y_test = (t.to(device=device, dtype=dtype) for t in data.load('test', args.seed))
    if args.loss == 'cross_entropy':
        y_train, y_test = y_train.long().to(device), y_test.long().to(device)
    optimizer = torch.optim.SGD(parameters, lr=args.rate)
    loss_function = torch.nn.functional.mse_loss if args.loss == 'mse' else torch.nn.functional.cross_entropy

    def forward(x):
        return net(*dimensions, *parameters, x)

    def measure(x, y):
        with torch.no_grad():
            losses = [loss_function(forward(x[i:i + args.batch]), y[i:i + args.batch]).item()
                      for i in range(0, len(x), args.batch)]
        return sum(losses) / len(losses)

    started = time.time()
    with open(os.path.join(args.out, 'metrics.jsonl'), 'w', encoding='utf-8') as log:
        for step in range(1, args.steps + 1):
            choice = torch.randint(len(x_train), (min(args.batch, len(x_train)),), device=device)
            optimizer.zero_grad()
            loss = loss_function(forward(x_train[choice]), y_train[choice])
            loss.backward()
            optimizer.step()
            if step % args.log_every == 0 or step == args.steps:
                train_loss = sum(loss_function(forward(x_train[i:i + args.batch]), y_train[i:i + args.batch]).item()
                                 for i in range(0, len(x_train), args.batch)) / max(1, -(-len(x_train) // args.batch))
                log.write(json.dumps({'step': step, 'train_loss': train_loss, 'test_loss': measure(x_test, y_test),
                                      'seconds': round(time.time() - started, 3)}) + '\n')
                log.flush()


if __name__ == '__main__':
    main()
