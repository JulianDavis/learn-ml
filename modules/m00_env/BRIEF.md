# Module 0: environment and first contact with PyTorch

Two parts. The environment is supplied and already checked. The exercise is
yours.

## Part 1: environment (supplied)

Everything runs inside WSL (Debian 12). From a WSL shell:

```bash
cd /mnt/c/Users/Julian/git/learn-ml
./lab pytest modules/m00_env/tests/test_env.py
```

`./lab <command>` runs any command inside the project's Python environment.
You will use it for everything: `./lab pytest ...`, `./lab python ...`.

What the environment test proves:

- `sample.c` compiles for Thumb-2 (Cortex-M4) and A32 (ARMv7-A), with GCC and
  Clang, at O0 and O2.
- Each build disassembles (Capstone) and runs under emulation (Unicorn).
- The emulated results match a native x86 run of the same source on random
  inputs. This is the ground-truth mechanism the whole project rests on.
- PyTorch can run a forward and backward pass on the GPU.

Where things live:

| What | Where |
|---|---|
| Source | this repository, on the Windows side |
| Python environment | `~/.venvs/asm-lab` in WSL |
| Build output, datasets, checkpoints | `~/asm-lab-data` in WSL |

To rebuild the environment from nothing: `bash modules/m00_env/setup.sh`.

You do not need to read the code under `asmlab/` for this module. It is the
compile driver, emulator harness and disassembler, with no ML in it.

## Part 2: first contact with tensors and autograd (yours)

Time: about an hour.

Fill in the six functions in `first_contact.py`. Together they make a
complete training loop for a single linear layer, with no library help:
forward pass, loss, gradients, parameter update, repeat. Every later module
is this same loop with a bigger model.

```bash
./lab pytest modules/m00_env/tests/test_first_contact.py
```

All six tests fail now. The module is done when they pass and `NOTES.md`
has your answers.

### Background

- PyTorch tutorial, "Tensors":
  https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html
- PyTorch tutorial, "Automatic Differentiation with torch.autograd":
  https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html
- Optional and worth the time before Module 1: Andrej Karpathy's video "The
  spelled-out intro to neural networks and backpropagation: building
  micrograd". It builds autograd from nothing in about 150 lines.

### A mental model, in C terms

- A tensor is a typed n-dimensional array with a shape, living on a device
  (CPU or GPU). `x @ W.T` is a matrix multiply.
- A tensor with `requires_grad=True` records every operation applied to it,
  building a graph. `loss.backward()` walks that graph in reverse and stores
  d(loss)/d(tensor) in each such tensor's `.grad`.
- Training is: compute a loss, call `backward()`, nudge each parameter
  against its gradient, repeat.

### Questions (answer in NOTES.md)

Experiment to find the answers. A REPL is `./lab python`.

1. In `sgd_step`, what goes wrong if the update is not inside
   `torch.no_grad()`? Try it and record the error or behaviour.
2. What happens to the loss curve in `fit` if you never clear the gradients?
   Why?
3. Find a learning rate at which `fit` diverges. What is happening to the
   weights at each step when it does?
4. `fit` starts from zero weights and still works. Module 1's network will
   not train if every weight starts at zero. Guess why, and write the guess
   down; you will check it in Module 1.
5. Time a 4096 x 4096 matrix multiply on the CPU and on the GPU. (GPU work is
   asynchronous: call `torch.cuda.synchronize()` before stopping the clock.)
   What is the ratio?

### If you get stuck

Ask for a hint on a specific function. There is deliberately no solution
file in the repository.
