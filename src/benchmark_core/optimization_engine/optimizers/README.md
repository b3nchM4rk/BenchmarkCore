# Built-in optimizers

- `numpy/`: optimizers working on NumPy arrays, available on every machine.
- `cupy/`: the same algorithms on CuPy arrays, available only when CuPy is installed (`uv sync --extra gpu`).
- `registry.py`: `BUILTIN_OPTIMIZERS`, which maps each `--optimizer` name to `(class, hyperparameters)`.
  The CuPy entries are added in a `try:` block, so that machines without CuPy keep the NumPy ones.
- `validation/verify_optimizer.py`: checks that a new optimizer file loads, follows the protocol and runs.

How to write and register a new optimizer, and how it is measured: section 5 of the main [README](../../../../README.md).
