# Experiments

The scripts in this folder are intended for experimental work, diagnostics, and validation of Terrarium.
Unlike the examples, they are not part of the documentation or the test suite.
They are not necessarily maintained and are not guaranteed to run with every version of Terrarium or its dependencies.
Expect to adapt a script to the current interfaces before reusing it.

## Layout

- `diagnostics/`: diagnostics and validation experiments, which share one project environment (`diagnostics/Project.toml`).
  - `snow/`: seasonal snow accumulation and ablation in a single column and in coupled global simulations with SpeedyWeather, and a time step check under ERA5-Land point forcing (see `snow/README.md`).
  - `surface_fluxes/`: sensible and latent heat fluxes of a single column under a diurnal cycle for different aerodynamics configurations (see `surface_fluxes/README.md`).

## Environments

Each group of experiments has its own project environment, which loads Terrarium from the enclosing checkout.
Instantiate it once from the repository root, e.g.

```bash
julia --project=experiments/diagnostics -e "using Pkg; Pkg.instantiate()"
```

and run the scripts from the repository root with `--project=experiments/diagnostics`.
Manifests are not committed, so instantiating resolves the dependencies anew, which may pull in versions that the scripts were not written for.
