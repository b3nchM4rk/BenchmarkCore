# 1. Overview

This repository contains a benchmark suite for testing, comparing, and analyzing various optimization algorithms (e.g., Adam, SGD, CMA-ES, Differential Evolution) on different datasets and neural network models using PyTorch.
The framework tracks metrics like gradient evaluations, database reaches, and standard loss/accuracy over time, providing a comprehensive toolkit to evaluate the efficiency and convergence of both gradient-based and gradient-free optimizers.
It is designed to be modular and independent dependency-wise, which yields simple addition of custom optimization algorithms, new datasets, and seamless swapping of neural network architectures for cross-comparison.

## 2. Installation

To get started with this project, follow these steps:

1. **Clone the repository**

   ```sh
   git clone https://github.com/loss-benchmark/OptiMark-Core
   cd OptiMark-Core
   ```

2. **Install dependencies**

   Using **uv** (recommended):
   ```sh
   uv sync               # core dependencies
   ```

   Using **pip**:
   ```sh
   python -m venv .venv
   source .venv/bin/activate   # Linux/macOS
   .venv\Scripts\activate      # Windows

   pip install -e .            # core dependencies
   ```

## 3. Getting started

You can run benchmarks using the `src.benchmark_core.optimization_engine.run_benchmark` module.

examples:

```sh
uv run -m benchmark_core.optimization_engine.run_benchmark --dataset student_performance --optimizer numpy_adam --max-epochs 10
```

```sh
uv run -m benchmark_core.optimization_engine.run_benchmark 
    --dataset credit_score 
    --model light medium 
    --optimizer numpy_adam numpy_sgd_momentum numpy_cma-es 
    --max-epochs 20 
    --max-db-reaches 500000 
    --max-gradients 10000 
    --batch-size 64 
    --seed 123 
    --plot
```

### Arguments
To check all possible argument please run
```
uv run -m benchmark_core.optimization_engine.run_benchmark --help
```
output:
  -h, --help            
  --dataset {credit_score,student_performance}
  --model MODEL [MODEL ...]
                        Model architecture(s) to use (default: ['light'])
  --optimizer OPTIMIZER [OPTIMIZER ...]
                        Path to custom optimizer file or builtin name
  --max-gradients MAX_GRADIENTS
  --max-db-reaches MAX_DB_REACHES
  --max-epochs MAX_EPOCHS
  --max-steps MAX_STEPS
  --batch-size BATCH_SIZE
  --seed SEED
  --plot                Add the `--plot` flag to generate comparison and performance plots, saved in the run's folder.
  --verbose-ipc         Enable verbose IPC pipe and shared memory logging

Every run gets its own folder `reports/<first optimizer>-<dataset>-<YYYYMMDD-HHMMSS-microseconds>/` with one CSV of
metrics per optimizer and model (`<optimizer>-<model>.csv`) and, with `--plot`, the comparison plots.



## 4. Files Structure

```text
├── README.md              <- The top-level README for developers using this project.
├── data/private/          <- Raw datasets, never committed (git-ignored).
│   ├── csv/               <- Raw CSV files.
│   ├── prepare/           <- prepare/<id>.py: prepare(df) -> (X, y) for each dataset.
│   └── manifest.toml      <- Which datasets scripts/prepare_datasets.py builds.
├── reports/               <- Generated metrics and plots, one folder per run
├── scripts/
│   └── prepare_datasets.py <- Turns the raw data into the dataset files the engine discovers.
├── src/
│   └── benchmark_core/    <- The engine.
│       ├── datasets/      <- Registry: discovers the dataset files in datasets/data/.
│       ├── dataset_files.py <- Reading and writing a dataset file.
│       ├── networks/      <- Preset networks for every dataset, custom/ for per-dataset ones.
│       ├── metrics/       <- Stop conditions, stop reasons and budget tracking.
│       ├── optimization_engine/  <- CLI (run_benchmark), evaluator, runner, optimizer protocols, optimizers.
│       ├── plotting/      <- Plot generation and analyzer modules.
│       ├── seeding.py     <- Random seeding of every run.
│       └── custom_logging.py <- Training log written as CSV to reports/.
├── tests/                 <- Unit tests (pytest).
└── pyproject.toml         <- Project metadata, dependencies, and tool configuration.
```

## 5. Adding a New Optimizer

1. Create a new python script inside `src/benchmark_core/optimization_engine/optimizers/numpy/` (or `cupy/`, e.g., `my_optimizer_adapter.py`).
2. Create your optimizer class inheriting from `benchmark_core.optimization_engine.optimizer_protocols.NumpyBenchmarkOptimizer`, or from `BenchmarkOptimizer` to declare the array backend yourself.
3. Implement the `step(self, evaluator: ModelEvaluator) -> bool` method.
    - Inside `step()`, you can call `evaluator.evaluate_with_grad()` or `evaluator.evaluate()` depending on whether your optimizer needs gradients.
    - Update `self.params` and finally call `evaluator.set_params(self.params)`.
    - Return `True` if the optimizer has converged, `False` otherwise.
4. Add your new optimizer to the `BUILTIN_OPTIMIZERS` registry located in `src/benchmark_core/optimization_engine/optimizers/registry.py`. A CuPy optimizer belongs in the block that is skipped where CuPy does not load, so that a CPU-only host keeps the NumPy entries.
    - *Alternatively, you can test it directly without registering by passing the path to the file using `--optimizer path/to/my_optimizer_adapter.py`*.

## 6. Adding a New Dataset

Every `<id>.npz` in `src/benchmark_core/datasets/data/` is a dataset: it becomes
a `--dataset` choice and gets the networks of section 7, with nothing to
register. The .npz files hold the preprocessed numpy arrays.

```text
data/private/
├── csv/            <- raw CSV files
├── prepare/<id>.py <-  scripts for data preprocessing prepare(df) -> (X, y)
└── manifest.toml   <- [datasets.<id>] csv = "file.csv"
```

How to add a new dataset ?


1. Put the CSV in `csv/`, write `prepare/<id>.py` and add the dataset name to dataset id mapping by putting in
   `manifest.toml` [datasets.(dataset_id)]csv = (csv file name from csv folder)
2. Run `uv run python scripts/prepare_datasets.py --only <id>`.


A dataset that does not come from such a file (for example one that ships with
a library) can be registered by hand. For `run_benchmark` to see it, add the
registration at the end of `src/benchmark_core/datasets/__init__.py`, after
the `discover()` call:

```python
# src/benchmark_core/datasets/__init__.py, after discover()
DATA_SETS["my_dataset"] = {"data_set": load_my_dataset}  # returns a torch Dataset
MODELS["my_dataset"] = {"light": MyNetwork}  # callables taking no arguments
```

`--model` defaults to `light`, so register a model under that name or pass
`--model` explicitly. Registering anywhere else, in a script of your own, only
works when that script builds the `BenchmarkRunner` itself: the CLI never runs it.

## 7. Configuring Model Architectures for a Dataset

Every dataset gets the presets in `src/benchmark_core/networks/presets.py`:
`light`, `medium` and `heavy` MLPs (`default` is `light`). Their linear layers
start from Xavier-uniform weights and zero biases. Their input and output sizes
come from the data, so a new dataset needs no model code.

To add an architecture for one dataset, create
`src/benchmark_core/networks/custom/<id>.py`:

```python
import torch.nn as nn

MODELS = {
    "wide": lambda n_features, n_classes: nn.Sequential(
        nn.Linear(n_features, 256), nn.ReLU(), nn.Linear(256, n_classes)
    ),
}
```

It is picked up by its file name and selected with
`--dataset <id> --model wide`. Reusing a preset's name replaces that preset for
the dataset.
