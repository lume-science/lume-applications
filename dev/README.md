# Development workflows

These local experiments remain outside the installed `lume_applications` package.
The entire `dev/` directory is still ignored by Git.

## Layout

| Folder | Contents |
| --- | --- |
| [injector/](injector/) | Cheetah injector VA builder and benchmarked lattice JSON |
| [beam/](beam/) | Entrance-beam calibration and its checkpoints, tables, and plots |
| [staged/](staged/) | Neural beam surrogate + Cheetah calibration, HDF5 archives, checkpoints, tables, and plots |
| [staged_svi/](staged_svi/) | Bayesian staged calibration and its posterior checkpoints and analysis outputs |
| [analysis/](analysis/) | Beam-size comparisons, optics benchmarks, archive analysis, exploration utilities, notebooks, and exploration results |
| [data/](data/) | Shared measurement YAML inputs |
| [tests/](tests/) | Development tests |
| [logs/](logs/) | Existing Lightning run logs |
| [notes/](notes/) | Existing design notes |

Model-specific outputs stay alongside their calibration scripts, including
analysis plots associated with those models. General comparison and exploration
outputs live in `analysis/`. Existing Lightning logs were moved into `logs/`;
future logs still follow the training framework's configured logger directory.

## Running scripts

Run modules from the **repository root**, using the `lume` conda environment.
Direct execution by filename is no longer supported for scripts with local
imports. Keep `LCLS_LATTICE` configured for workflows that rebuild the injector.

```bash
conda run --no-capture-output -n lume python -m dev.beam.cu_inj_beam_calibration
conda run --no-capture-output -n lume python -m dev.staged.cu_inj_staged_calibration
conda run --no-capture-output -n lume python -m dev.staged_svi.cu_inj_staged_svi_calibration
conda run --no-capture-output -n lume python -m dev.analysis.analyze_staged_svi_calibration
conda run --no-capture-output -n lume python -m dev.analysis.analyze_archived_calibration \
    dev/staged/cu_inj_otr2_staged_calibration.h5 --output dev/staged
conda run --no-capture-output -n lume python -m dev.analysis.archived_beam_exploration \
    dev/staged/cu_inj_otr2_staged_calibration.h5 --steps 12 \
    --output-dir dev/analysis/model_be_results
conda run --no-capture-output -n lume python -m pytest dev/tests -q
```

For beam and staged calibration, relative `--data-file` values resolve inside
`data/`; absolute paths are also accepted. Generated calibration files stay in
the corresponding model folder. Other explicit CLI input/output paths remain
relative to the current working directory.

The notebooks in [analysis/](analysis/) locate the repository and staged archive
from either the repository root or the notebook directory. Use the `lume` kernel.
Only load trusted model archives.
