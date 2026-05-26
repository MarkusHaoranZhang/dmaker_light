# Contributing

We welcome contributions, bug reports, and reproduction reports.  Please open
an issue or a pull request on the project's GitHub page.

## Reproducibility-first principles

This package is published as a research artifact, not a library.  Its primary
goal is to reproduce the numbers in the paper exactly.  Every change must
preserve that property:

1. **Determinism.** All experiments must run with a fixed RNG seed.  If you
   add a new experiment, expose a ``--seed`` flag and pass it through to all
   ``np.random.default_rng(seed)`` calls.
2. **One-command reproduction.** New experiments must be wired into
   ``run_all.cmd`` (and their ``--skip-foo`` flag if optional).
3. **Statistical reporting.** Comparative numbers must include both a mean
   and a standard deviation across at least 30 seeds, plus a Wilcoxon
   signed-rank test against D-MAKER as the reference.

## Development setup

```bash
git clone <REPO>
cd <REPO>
python -m pip install -e .
python -m pip install pytest ruff
```

Run the unit tests:

```bash
python -m pytest dmaker_light/tests/ -v
```

Run the algorithm-only end-to-end pipeline (~5 minutes, no GPU, no internet):

```bash
run_all.cmd --skip-train --skip-uci --skip-geom
```

## Code style

* Pure-Python preferred over framework magic.  ``core/d_maker.py`` works
  without importing torch.
* Public APIs use type hints and docstrings.  Internal helpers are
  underscore-prefixed.
* Match the surrounding module's idioms before introducing new ones.
* Ruff with the project's default ruleset is the formatting source of truth:
  ```bash
  ruff check .
  ```

## Pull request checklist

- [ ] Unit tests pass (`pytest dmaker_light/tests/`).
- [ ] If you changed a fusion algorithm, the test
      ``test_dmaker_matches_centralized_on_line_graph`` still passes.
- [ ] If you changed a metric, you re-ran the corresponding experiment and
      updated the paper's table or noted the discrepancy in the PR.
- [ ] Public functions have type hints + docstrings.
- [ ] No commits include trained ``*.pt`` files, raw datasets, generated
      ``results/`` artifacts, or ``__pycache__/`` directories.

## Reporting non-reproducible results

If you cannot reproduce a published number on your hardware, please open
an issue with:

1. The exact command line you ran.
2. The contents of ``pip freeze | grep -E '(numpy|scipy|sklearn|torch|pandas)'``.
3. Your CPU, GPU, OS, and driver version.
4. The CSV the run produced (or the traceback if it crashed).

We treat reproduction reports as the highest-priority issue class.

## License

By contributing, you agree that your contributions will be licensed under the
project's MIT license (see ``LICENSE``).
