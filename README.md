# LUME Applications

Reusable calibration and online control workflows for differentiable LUME simulation models. Fit
model parameters with PyTorch Lightning, infer parameter distributions with
Pyro stochastic variational inference (SVI), or use models to inform optimization in Xopt.

The included Cheetah example learns a quadrupole's transverse misalignment from
screen images collected over a quadrupole-strength scan. It uses an in-process
LUMEcheetah model; no EPICS server is required.

## Installation

Requires Python 3.11 or newer. From the repository root:

```bash
python -m pip install .
```

For an editable installation with tests and notebook dependencies:

```bash
python -m pip install -e '.[test,examples]'
```

Runtime dependencies include PyTorch, Lightning, Pyro, Cheetah, and LUMEcheetah.
The `test` extra adds pytest; `examples` adds matplotlib and ipykernel. Open the
example notebook in a notebook frontend such as VS Code and select the Python
environment where the package is installed.

Examples:
- [Gradient-descent calibration](docs/examples/cheetah_model_calibration.ipynb)
- [SVI calibration](docs/examples/cheetah_model_calibration_svi.ipynb), including
  automatic prior assignment, fitted-guide save/load, and posterior uncertainty

## Model Calibration

`CalibrationModule` sums the scalar losses across scan points for each target,
then adds those target contributions to obtain the total. The supplied `loss_fn`
still controls reduction within each output; the default MSE averages image pixels.

- `evaluate_loss(inputs, targets)` returns `(total_loss, target_losses)`, with
	differentiable tensors keyed by target name in `target_losses`.
- `loss_history` records totals; `target_loss_history[name]` records each target's
	contribution at the same steps. Both include a fresh final evaluation.
- Lightning logs `train_loss` and `train_loss/<target>` during training.

`calibrate_model` continues to return only the total-loss history. Use
`CalibrationModule` directly to access per-target histories. Summing instead of
averaging increases loss and gradient scales with scan size and target count;
existing learning rates may need adjustment.

### Bidirectional calibration transforms

`ModelWithTransforms` inherits from lume-base's `LUMEModel` and wraps another
`LUMEModel`. Each configured transform must be an instance with both
`transform(value)` and `untransform(value)` methods (`BidirectionalTransform`),
matching BoTorch's `InputTransform` naming. `untransform` is the inverse mapping:

```python
from lume_applications.model_calibration import AffineTransform, ModelWithTransforms

wrapped = ModelWithTransforms(
    model, {"Q1_k": AffineTransform(scale=1.02, offset=0.01)}
)
wrapped.set({"Q1_k": 0.5})  # model receives 0.52
wrapped.get_value("Q1_k")  # returns approximately 0.5
```

`AffineTransform` uses ordinary scalar arithmetic without converting input values
to Torch. It works with scalar or array-based simulations, accepts finite positive
or negative scales (but not zero), and has no learnable parameters.
`get_transform_params()` reports its coefficients and `reset_to_identity()` resets them.

For differentiable models inheriting both `LUMEModel` and `torch.nn.Module`,
pass per-variable transform modules directly to `TorchModelWithTransforms`:

```python
from lume_applications.model_calibration import (
    TorchAffineTransform,
    TorchModelWithTransforms,
    get_trainable_parameters,
)

groups = [{"params": get_trainable_parameters(fitting_model), "lr": 1e-4}]
wrapped = TorchModelWithTransforms(
    fitting_model,
    transforms={name: TorchAffineTransform() for name in ("Q1_k", "Q2_k", "Q3_k")},
)
groups.append({"params": wrapped.transform_parameters, "lr": 1e-3})
optimizer = torch.optim.Adam(groups)
# Pass wrapped and optimizer to CalibrationModule as usual.
```

### UQ via SVI

`BayesianModel.from_parameters` discovers registered parameters with
`requires_grad=True`, including nested networks and transform modules. Supply a
prior factory rather than finding and replacing each parameter:

```python
from copy import deepcopy

import torch
import pyro.distributions as dist
from lume_applications.model_calibration.svi import BayesianModel, infer_model_svi

# Use an independent fitting model; inference mutates its tensor attributes.
# Keep a pristine copy before wrapping or fitting for the reload example below.
model_template = deepcopy(fitting_model)
bayesian = BayesianModel.from_parameters(
    fitting_model,
    lambda name, value: dist.Normal(value, torch.full_like(value, 0.1)),
)
result = infer_model_svi(
    bayesian, inputs, targets, noise_scales,
    steps=1000, num_samples=100, batched=True,
)
```

The factory receives a parameter's dotted name and detached tensor copy. Choose
prior scales in each parameter's units; the uniform scale above is illustrative.
Its distribution must have `batch_shape + event_shape == value.shape`; batch
dimensions automatically become event dimensions. Shared parameters use one
latent draw across all aliases. Frozen parameters and buffers are excluded.
Freeze parameters before wrapping if only a subset should be inferred.
`parameter_paths` maps generated latent attribute names back to model paths;
posterior sample keys have a `model.` prefix.

`batched=True` evaluates the whole scan with one `set`/`get` call per draw.
Use it only for models preserving the leading scan dimension; the default still
evaluates rows individually. Both modes sum the same independent Gaussian
likelihood, with one shared parameter draw across the scan. The existing manual
`BayesianModel(model, parameter_paths)` / `PyroSample` API remains supported,
including inference of explicitly selected tensor buffers.

#### Saving the fitted guide

`result.guide_state` contains the **fitted AutoNormal distribution parameters**
(unconstrained locations and scales), not estimates calculated from posterior
samples. It consists of tensors and dictionaries, supports
`torch.load(..., weights_only=True)`, and does not depend on the global Pyro
parameter store. Save model reconstruction information and prior settings too:

```python
torch.save(result.guide_state, "guide.pt")

# Recreate the model from the pristine template, with the original priors.
rebuilt_bayesian = BayesianModel.from_parameters(
    deepcopy(model_template),
    lambda name, value: dist.Normal(value, torch.full_like(value, 0.1)),
)
state = torch.load("guide.pt", weights_only=True)
distributions = rebuilt_bayesian.posterior_distributions(state)
# distributions are keyed by latent attribute name and retain support transforms.
new_draws = {
    f"model.{name}": distribution.sample((100,))
    for name, distribution in distributions.items()
}
# predict_model_svi(rebuilt_bayesian, new_inputs, output_names, new_draws,
#                   batched=True) returns noise-free posterior predictions.

rebuilt_bayesian.load_posterior(state)
rebuilt_bayesian.bind_parameters()  # Sample once, then evaluate any scan.
rebuilt_bayesian.set(settings)
prediction = rebuilt_bayesian.get(output_names)
```

This example keeps the model template in memory. To reload in a new process,
rebuild it using your model-construction helper and saved configuration/fixed
state, then apply the same prior definitions before loading the guide.

`load_posterior` replaces the adapter's priors with the fitted distributions, not
with point estimates. The loaded model can also be passed to `infer_model_svi`
with **new data** for sequential approximate Bayesian updating. Reusing the old
observations counts them twice.

## Tests

After installing the `test` extra, run from the repository root:

```bash
python -m pytest lume_applications/tests -q
```

For CPU-only runs on systems with incompatible CUDA drivers, set
`CUDA_VISIBLE_DEVICES=''` before starting Python. In a notebook, set it before
importing PyTorch and restart the kernel if CUDA has already been initialized.
