# Plan: Learnable Linear Transform for Input Parameters in Model Calibration

## Problem Statement
Calibrate Q1_k, Q2_k, Q3_k independently with scalar affine transforms, alongside simulator parameters such as misalignment. Keep a generic set/get adapter separate from Torch module registration.

## Implementation Notes

- Preferred Torch API: pass a nonempty mapping of transform instances directly to TorchModelWithTransforms. Initialization registers the modules; transform_parameters supplies unique trainable transform parameters for an optimizer group. The standalone registration helper remains compatible. Replacing ParameterTransform with a BoTorch adapter is deferred.
- Implemented in `lume_applications/model_calibration/transforms.py`; see the README for the supported API and the example notebook for joint calibration.
- The generic wrapper inherits lume-base's `LUMEModel`, requires bidirectional transform instances, and has no `parameters()` API. It delegates supported variables and reset, while inherited single-value helpers use its transformed set/get path. Wrapped models must be LUMEModel instances; Torch models must also be nn.Module instances.
- Every transform must expose transform(value) for set() and inverse untransform(value) for get(), matching BoTorch's InputTransform naming. Configured read-only outputs are supported but remain read-only. Unconfigured values pass through. ParameterTransform.forward delegates to transform for Torch module calls; wrappers use transform/untransform directly.
- Affine transforms learn raw_scale and offset; effective scale is softplus(raw_scale) plus the dtype's smallest positive normal value. Scale stays positive. Initialization must exceed this floor. State dicts now store raw_scale, not the previous scale parameter.
- The Torch wrapper registers the base model once as a child module. Standard PyTorch traversal includes its attached `ModuleDict`; manually concatenating parameter lists would duplicate parameters.
- Autodiff is preserved, not created: both the transforms and simulator must preserve the tensor graph.
- Construct all transforms before the optimizer. Dynamic additions require updating the optimizer.
- Optional advanced features below are deferred; no changes to `CalibrationModule` are needed.

## Proposed Approach

### 1. Embed Transforms Directly in Model Using `setattr` (Recommended)
- Leverage the fact that cheetah models inherit from `torch.nn.Module`
- Create learnable transform modules and attach them directly to the model using `setattr`
- When a `torch.nn.Parameter` or `torch.nn.Module` is set via `setattr` on a `torch.nn.Module`, PyTorch automatically registers it
- Each input parameter (Q1_k, Q2_k, Q3_k, etc.) gets its own learnable transform module
- Each transform is independent: `param' = scale * param + offset`
- Fully integrated into the model's parameter hierarchy

### 2. Design: Per-Parameter Transform Modules Embedded in Model

**Transform Module Architecture:**
- Create lightweight `torch.nn.Module` subclasses for each transform type
- Embed as attributes directly on the model hierarchy
- Leverage PyTorch's automatic parameter registration

**Per-Parameter Linear Transform**
- Each monitored parameter has its own independent learnable transformation
- Learnable parameters per input:
  - `scale`: scalar parameter (learnable multiplier)
  - `offset`: scalar parameter (learnable offset)
  - Total: 2 learnable scalars per input parameter
- Transform formula: `output = scale * input + offset`
- Initialization: `scale=1.0`, `offset=0.0` (identity transformation by default)

**Advantages of Embedding in Model:**
- **Direct Integration**: Transform parameters appear in model's `parameters()` hierarchy
- **Execution**: A thin wrapper applies the attached transforms in set(); attaching them alone does not execute them
- **Parameter Registration**: Automatic via PyTorch's `__setattr__` mechanism
- **Serialization**: Transform parameters saved/loaded with model checkpoints
- **Transparency**: Can inspect model structure and see transforms as first-class attributes
- **Scalable**: Adding new parameters is just one line: register and attach a new transform module

### 3. Implementation Components

**New Module: `ParameterTransform` (torch.nn.Module)**
- Combines scale and offset for a single parameter
- Learnable parameters: `raw_scale` and `offset` (both scalar tensors); `scale` is derived and positive
- Forward: `output = scale * input + offset`
- Initialization: `scale=1.0`, `offset=0.0` (identity transformation)
- Methods:
  - `get_transform_params()`: Return dict of scale/offset values
  - `reset_to_identity()`: Reset to identity transformation

**Generic Wrapper: `ModelWithTransforms` (Base Class)**
- **Purpose**: Generic wrapper for any lume-base model subclass
- **Assumption**: Base model has `.set(dict)` and `.get(list)` interface (from lume-base)
- **What it does**:
  1. Wraps any lume model that has `transforms` attached
  2. Overrides `.set(dict)` to:
     - Check if each parameter has a transform in `base_model.transforms`
     - If yes, transform the value: `transformed_value = transform(value)`
     - Call base model's `.set()` with transformed values
  3. Implements `.get(list)` by retrieving native values and applying untransform() to each configured variable
  4. Leaves simulator-specific APIs accessible through `.model`; has no Torch parameter API
- **Scope**: Works with any lume-base model (lume-cheetah, lume-ocelot, custom models, etc.)

**Torch-Aware Subclass: `TorchModelWithTransforms` (extends `ModelWithTransforms`)**
- **Purpose**: Specialized for torch.nn.Module base models with autodiff support
- **What it adds**:
  1. Inherits `torch.nn.Module` and registers the base model once, relying on standard recursive parameter discovery
  2. Ensures PyTorch optimizer can find all learnable parameters
  3. Preserves gradient flow when the base model and transforms are differentiable
  4. Type-aware: Assumes base model is `torch.nn.Module`
- **Scope**: For lume models that wrap torch simulators (lume-cheetah, etc.)

**Integration Hierarchy:**
```
lume-base Model (abstract)
    ↓
    └─→ LUMECheetahModel (torch.nn.Module)
            ↓
            └─→ add_parameter_transforms() attaches transforms

Wrapper Hierarchy:
ModelWithTransforms (generic, works with any lume model)
    ↓
    └─→ TorchModelWithTransforms (torch-aware, enables autodiff)
            ↓
            └─→ Used for calibration with torch optimizers
```

**Utility Function: `add_parameter_transforms(model, parameter_names, transform_class=ParameterTransform)`**
- Takes a model and list of parameter names to transform
- For each parameter name, creates a transform module and attaches via `setattr`
- Transforms attached as `model.transforms[param_name]`
- Returns the modified model (or modifies in-place)
- PyTorch automatically registers these as learnable parameters via `__setattr__`
- Supports custom transform classes for future extensions

## Integration with Existing Code

**Usage Pattern (Generic + Torch-Aware):**
```python
# Step 1: Create base model and fitting copy
reference_model = create_example_model()  # LUMECheetahModel (is torch.nn.Module)
fitting_model = deepcopy(reference_model)

# Step 2: Wrap and register transforms in one call
wrapped_model = TorchModelWithTransforms(
    fitting_model,
    transforms={name: ParameterTransform() for name in ("Q1_k", "Q2_k", "Q3_k")},
)
# wrapped_model.transform_parameters can be used for a separate optimizer group.

# Step 3: Standard calibration proceeds as before
# The optimizer now sees: misalignment params + all transform params
optimizer = torch.optim.Adam(get_trainable_parameters(wrapped_model), lr=1e-4)
calibration = CalibrationModule(wrapped_model, training_inputs, training_targets, optimizer, ...)
trainer.fit(calibration)

# Step 4: Inspect learned transforms directly from model
for name, transform in fitting_model.transforms.items():
    print(f"{name}: scale={transform.scale.item():.4f}, offset={transform.offset.item():.6f}")
```

**Usage with Other lume Models (Generic Wrapper):**
```python
# Works with any lume-base model subclass
some_lume_model = create_lume_ocelot_model()  # or any lume-base subclass
# Use generic wrapper if model is not torch-based
class AffineCalibration:
    def transform(self, value):
        return 1.02 * value + 0.01

    def untransform(self, value):
        return (value - 0.01) / 1.02


wrapped_model = ModelWithTransforms(
    some_lume_model, {"param1": AffineCalibration()}
)
# Or use TorchModelWithTransforms if model IS a torch.nn.Module
```

**What Happens During Each Training Step:**
1. Calibration module gets input: `{Q1_k: 0.5, Q2_k: -0.3, Q3_k: 0.8}`
2. Calls `wrapped_model.set(inputs)`
3. `TorchModelWithTransforms.set()` applies transforms to each input
4. Base model receives transformed inputs and runs simulation
5. Loss is computed against simulation outputs
6. Gradients flow back through transforms, updating scale/offset parameters
7. Gradients also flow to misalignment parameters (and any other model params)
8. Optimizer updates all parameters together in one step

### 5. Advanced Features (Optional)
- Regularization options (L2 on scale deviation from 1.0, L1 on offset magnitude)
- Initialization strategies (learned from data statistics)
- Freeze transforms after N iterations
- Conditional transforms (enable only for specific parameters)
- Track transform evolution over training iterations
- Export learned transforms for use in production models
- Support for coupled transforms (e.g., scale all Q parameters together)

## Files to Create/Modify

1. **New file**: `lume_applications/model_calibration/transforms.py`
   - `ParameterTransform` class — single parameter scale + offset transform (torch.nn.Module)
   - `ModelWithTransforms` class — generic wrapper for any lume-base model
   - `TorchModelWithTransforms` class — torch-aware subclass with autodiff support
   - `add_parameter_transforms()` utility — attach transforms to model via setattr
   - Utility functions for transform inspection and serialization

2. **Modify**: `lume_applications/model_calibration/__init__.py`
   - Export `ParameterTransform`, `ModelWithTransforms`, `TorchModelWithTransforms`, `add_parameter_transforms`

3. **Modify (optional)**: `lume_applications/model_calibration/gradient_descent.py`
   - Add convenience functions to apply parameter transforms to existing models
   - Helper to initialize transforms from parameter names

4. **New file**: `docs/examples/cheetah_model_calibration_with_parameter_transforms.ipynb`
   - Example notebook showing per-parameter transform usage (embedded in model)
   - Comparison: direct calibration vs. with transforms
   - Visualization of learned scale/offset per parameter
   - Analysis of transform effectiveness

## Key Considerations

- **Differentiability**: All scalar operations maintain gradients for backprop
- **Compatibility**: Must work with existing `CalibrationModule` and `Trainer`
- **Parameter Management**: Scales and offsets tracked by parameter name
- **Validation**: Transform parameters should remain finite throughout training
- **Interpretability**: Learned scale/offset easily extractable for each parameter
- **Performance**: Minimal overhead (just scalar multiply-add per parameter)
- **Extensibility**: New transforms require fitting and inclusion in the optimizer

## Success Criteria

- ✓ Generic `ModelWithTransforms` works with any lume-base model subclass
- ✓ Specialized `TorchModelWithTransforms` enables autodiff for torch.nn.Module-based models
- ✓ Per-parameter linear transforms embedded directly in model using `setattr`
- ✓ Each parameter (Q1_k, Q2_k, Q3_k) has independent learnable scale and offset parameters
- ✓ Transform parameters automatically registered in model's `parameters()` hierarchy for torch models
- ✓ Transforms are learnable alongside other model parameters (misalignment, etc.) in single optimizer
- ✓ Loss converges when using combined optimization (misalignment + transforms)
- ✓ Learned scale/offset for each parameter easily extractable from `model.transforms`
- ✓ Works with existing `CalibrationModule` infrastructure via thin wrapper
- ✓ Scales easily — adding new parameters requires only: `add_parameter_transforms(model, ["new_param"])`
- ✓ Example notebook demonstrates usage, results, and parameter-level analysis
- ✓ Demonstrates benefit of learned transforms vs. direct calibration
