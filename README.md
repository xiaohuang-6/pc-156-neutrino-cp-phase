# PC-156: CP-Violating Phase in Three-Flavor Neutrino Oscillations

Partial result submitted to [Physics Commons PC-156 (`PC-000156`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-156).

## Scope

The Dirac CP-violating phase $\delta_{\mathrm{CP}}$ in the unitary $3\times 3$ PMNS matrix is mathematically well defined, and in vacuum it unambiguously generates intrinsic CP-odd differences $P(\nu_\alpha\to\nu_\beta) - P(\bar\nu_\alpha\to\bar\nu_\beta) = -16 J_{\alpha\beta}\sin\Delta_{21}\sin\Delta_{31}\sin\Delta_{32}$ (for $\alpha\to\beta=\mu\to e$, $\Delta_{ij}=\Delta m^2_{ij}L/(4E)$). However, the **experimental value of $\delta_{\mathrm{CP}}$ and an unconditional, ordering- and BSM-independent observation of leptonic CP violation remain strictly open**: in the first joint T2K+NOvA analysis (`arXiv:2510.19888v2`, *Nature* 646, 818–824, 2025), $J_{\mathrm{CP}}=0$ is excluded at $>3\sigma$ *only* under inverted ordering, whereas normal ordering permits $\delta_{\mathrm{CP}}\in[-1.38\pi,\,0.30\pi]$ (including both $0$ and $\pi$); similarly, NuFIT 6.0 `IC24+SK` normal ordering (`arXiv:2410.05380`) agrees with CP conservation within $1\sigma$.

This repository therefore contributes a strictly scoped **partial result**: five disjoint, rigorously certified analytical and numerical results (`SymPy 1.14.0`, `python-flint 0.9.0` 80-dps Arb intervals, 80-dps `mpmath`, `SciPy 1.18.1`, plus a zero-dependency ISO C++17 Cayley–Hamilton propagator compiled with `-Wall -Wextra -Werror`) and a primary-source printed-PDF audit splitting `checked_by_calculation` (`23/23` live checks, zero hardcoded booleans) from `manual_reading_only` (`8` items).

## Contents

- `proof.md`: Full derivations, exact theorems, certified numerical tables, primary-source discrepancies caught, and explicit limitations.
- `log.md`: Chronological research, bug-catch, and verification log.
- `verify.sh`: End-to-end verification entry point (refuses `python3 -O` and `PYTHONOPTIMIZE`, validates SHA-256 `manifest.json`, zero-warning C++17 cross-check, `PYC_COUNT=0`, and `27/27` adversarial math/code + manifest tamper tests).
- `manifest.json`: SHA-256 hashes (`pc-manifest/1`) of all tracked deliverable files.
- `trace/events.jsonl`: Redacted `pc-trace/1` provenance log.
- `data/results_t1.json` – `data/results_t5.json`, `data/literature_audit.json`: Reproducible outputs.
- `scripts/`:
  - `common_nu.py`: SI/PDG fundamental constants, primary-source parameter sets, exact Cayley–Hamilton propagator, multi-layer propagation, and exact non-unitary propagation (with zero-distance term and CC+NC matter potential).
  - `propagator.cpp`: Zero-dependency ISO C++17 (`long double`) exact 3-flavor propagator (`--single`, `--batch`, `--nsi`, `--multilayer`), NHS invariant, and DPTZ eigenvector-eigenvalue $|U^m_{e i}|^2$.
  - `prove_theorem_1.py`: SymPy proofs (rephasing invariance, Majorana cancellation, vacuum CP=T, NHS, Toshev, `hep-ph/0004114` audit), C++17 vs 80-dps `mpmath.expm` vs DMP 0th-order benchmark, multi-layer Earth T-odd test, and low-energy vacuum-imitation scan.
  - `prove_theorem_2.py`: Certified global bound $|J_{\mathrm{CP}}|\le 1/(6\sqrt{3})$, 80-dps Arb empirical $J_{\mathrm{CP}}^{\max}$ enclosures (NuFIT 6.0, T2K+NOvA 2025, JUNO 59.1d `arXiv:2511.14593`, JUNO+NuFIT 6.1 `arXiv:2601.09791`), `2510.19888` reactor-prior typo audit, MSW resonance energies, max $|J_m/J_{\mathrm{vac}}|$, and Harrison–Scott threefold maximal mixing verification.
  - `prove_theorem_3.py`: Exact 3-flavor eightfold clone root-finding (`hep-ph/0112119`), biprobability ellipse geometry (`hep-ph/0108085`), broadband/multi-baseline degeneracy breaking, and magic baseline proof.
  - `prove_theorem_4.py`: Complex NSI reconciliation (`arXiv:2008.01110`) with C++17 cross-check, exact non-unitary mimicry & zero-distance theorem (`arXiv:1503.08879`, `arXiv:1604.05690`), and Fisher/Cramér–Rao $\delta_{\mathrm{CP}}$ variance inflation bounds.
  - `prove_theorem_5.py`: Exact $\chi^2$ audit of all 19 rows in NuFIT 6.0 `tab:PG24`, approximate rate-only Poisson deviance fit to `tab:app24` using `eq:Nnu`/`eq:Nan` (both $\sin\delta$-equivalent phases, profiled $s_{23}^2$ under CP conservation, no uncalibrated $\sigma$ claims), and `arXiv:2006.16043`- / `arXiv:2505.15019`-validated DUNE/Hyper-K/JUNO sensitivities.
  - `audit_literature.py`: Live `checked_by_calculation` vs `manual_reading_only` primary-source audit (zero hardcoded pass booleans).
  - `check_all.py`: Master verifier and 27-test adversarial math/code + manifest tamper suite.

## Quick Verification

```bash
bash verify.sh            # verifies saved outputs, manifest SHA-256, C++17, hygiene, and 27/27 tamper tests
bash verify.sh --recompute --skip-manifest   # recomputes T1-T5 and audit from scratch first
```

No copyrighted PDFs, `.tex` sources, or third-party checking programs are redistributed.

## License

Code in `scripts/` and `verify.sh` is licensed under Apache-2.0. Documentation and derived JSON data are licensed under CC BY 4.0.
