Title: Keep short L-BFGS steps exact in the inverse Hessian factors
Repository: blackjax-devs/blackjax, into main
Branch: fix/lbfgs-factor-scale

---

## Description

`lbfgs_inverse_hessian_factors` builds the matrix `R` from the products of steps and gradient changes, and adds machine epsilon to its whole diagonal so that unused history slots stay invertible. Those products shrink with the square of the step length. Near convergence they are close to epsilon or below it, so the added value distorts the newest pairs, and with them the covariance that Pathfinder samples from.

In one dimension in float32, with a step of 1e-4 and a true inverse Hessian of 0.25, the factors give 0.576. They should give 0.25, and now do.

Now only the empty slots get a 1 on the diagonal, and real pairs stay as they are.

**Effect on Pathfinder** (float32, 100 seeds per setting, change of the ELBO):

| Target | `ftol` | Mean before | Mean after | Better / worse by more than 0.05 |
| --- | --- | --- | --- | --- |
| Gaussian, d=5, condition number 1e3 | 1e-5 (default) | -4.223 | -4.221 | 1 / 0 |
| same | 1e-8 | -4.177 | -4.150 | 14 / 0 |
| non-Gaussian, d=20 | 1e-5 (default) | -10.924 | -10.922 | 0 / 0 |
| same | 1e-8 | -10.870 | -10.767 | 31 / 0 |

So the gain is small with the default tolerance, because the optimizer stops before the steps get that short, and visible with a tighter one.

**Changed results for a fixed seed:** Pathfinder, multi-path Pathfinder and the Pathfinder adaptation change slightly, as the factors do. No call breaks.

## Related issues / discussions

None that I found.

## Checklist

**General**
- [x] The branch is rebased on the latest `main`
- [x] Commit messages are clear and descriptive
- [x] `pre-commit run --all-files` passes (ruff, mypy)
- [x] The tests fail without this change, and reuse an existing run where they can ([how to test](https://github.com/blackjax-devs/blackjax/blob/main/CONTRIBUTING.md#tests))
- [x] `make test` passes
- [x] Changed results for a fixed seed, and calls that break, are listed above

**Code quality**
- [x] Public functions have docstrings following the [NumPy style guide](https://numpydoc.readthedocs.io/en/latest/format.html)
- [x] Naming follows existing conventions (`logdensity`, `jax.tree.map`, `jax.random.key()`, `jnp.clip(min=, max=)`)
- [x] All new code is JIT-compatible

The new test has one dimension and an exact result of 0.25 for the step lengths 1, 1e-4 and 1e-8. All tests except the benchmarks pass on Python 3.13 and 3.14.

Assisted by Claude Code
