# PC-156: CP-Violating Phase in Three-Flavor Neutrino Oscillations — Certified Partial Result

## Scope and Open Status

Physics Commons problem **PC-156** (`PC-000156`) asks: *"What is the Dirac phase in three-neutrino mixing, and does it cause intrinsic differences between neutrino and antineutrino flavor transitions?"*

- **Settled theory:** In the unitary $3\times 3$ PMNS matrix $U(\theta_{12},\theta_{13},\theta_{23},\delta_{\mathrm{CP}})$, five of the six complex phases are absorbed into charged-lepton and neutrino fields, leaving one rephasing-invariant Dirac phase $\delta_{\mathrm{CP}}$ (two additional Majorana phases drop identically out of all flavor-oscillation probabilities). Whenever $\sin\delta_{\mathrm{CP}}\neq 0$ and all three mixing angles are non-trivial, $J_{\mathrm{CP}} = \mathrm{Im}(U_{e1}U_{\mu 2}U_{e2}^*U_{\mu 1}^*)$ is nonzero and induces an intrinsic vacuum CP-odd and T-odd difference between $\nu_\alpha\to\nu_\beta$ and $\bar\nu_\alpha\to\bar\nu_\beta$ ($\alpha\neq\beta$).
- **Open experimental question:** Determining the true value of $\delta_{\mathrm{CP}}$ and establishing leptonic CP violation **unconditionally** (independent of neutrino mass ordering, $\theta_{23}$ octant, and BSM matter/non-unitarity mimicry) remains strictly **open**. The first joint T2K+NOvA analysis (`arXiv:2510.19888v2`, *Nature* 646, 818–824, 2025) excludes $J_{\mathrm{CP}}=0$ at $>3\sigma$ *only* under inverted ordering ($\delta_{\mathrm{CP}}\in[-0.92\pi,-0.04\pi]$), while normal ordering allows $\delta_{\mathrm{CP}}\in[-1.38\pi,0.30\pi]$ (containing both $0$ and $\pi$). NuFIT 6.0 `IC24+SK` normal ordering (`arXiv:2410.05380`) is consistent with CP conservation within $1\sigma$.

This submission provides five disjoint, rigorously certified analytical and numerical results plus a printed-PDF primary-source audit (`21/21` live `checked_by_calculation` items, `8` `manual_reading_only` items, zero hardcoded booleans).

---

## Theorem 1 — Exact Three-Flavor Matter Propagator, Invariants, and Cross-Language Certification

**Scripts:** `scripts/propagator.cpp` (zero-dependency ISO C++17, `long double`, compiled with `-std=c++17 -O2 -Wall -Wextra -Werror`), `scripts/prove_theorem_1.py`, `data/results_t1.json`.

### 1.1 Exact Symbolic Proofs (`SymPy 1.14.0`)

Using exact fundamental constants ($\hbar c = 1.973269804\times 10^{-7}\,\mathrm{eV\cdot m}$, $G_F = 1.1663787\times 10^{-5}\,\mathrm{GeV}^{-2}$, $N_A = 6.02214076\times 10^{23}\,\mathrm{mol}^{-1}$), we obtain:

$$V_{\mathrm{CC}} = \sqrt{2} G_F N_e = 7.6324662\times 10^{-14}\,\rho\,Y_e\;\mathrm{eV}/(\mathrm{g\,cm}^{-3}), \qquad \frac{\Delta m^2 L}{4E} = 1.2669327\,\frac{\Delta m^2\,[\mathrm{eV}^2]\,L\,[\mathrm{km}]}{E\,[\mathrm{GeV}]}.$$

Every symbolic identity below reduces to exact `0` in SymPy (and numeric residuals below machine tolerance):

1. **Rephasing invariance:** $Q_{e\mu;12} = U_{e1}U_{\mu 2}U_{e2}^*U_{\mu 1}^*$ is strictly invariant under all five independent flavor/mass phase rotations (`residual = "0"`).
2. **Majorana cancellation:** Introducing $\mathrm{diag}(1, e^{i\alpha_{21}/2}, e^{i\alpha_{31}/2})$ yields `0` nonzero partial derivatives across all 27 bilinear products $U_{\beta i}U_{\alpha i}^*$.
3. **PDG Jarlskog form:** $J_{\mathrm{CP}} = c_{12}s_{12}c_{23}s_{23}c_{13}^2 s_{13}\sin\delta_{\mathrm{CP}}$ (`residual = "0"`), with exact row unitarity and orthogonality (`"0"`).
4. **Vacuum CP-odd = T-odd identity:** With $\Delta_{ij}=\Delta m^2_{ij}L/(4E)$,
   $$P(\nu_\mu\to\nu_e) - P(\bar\nu_\mu\to\bar\nu_e) = P(\nu_\mu\to\nu_e) - P(\nu_e\to\nu_\mu) = -16 J_{\mathrm{CP}}\sin\Delta_{21}\sin\Delta_{31}\sin\Delta_{32}.$$
   SymPy trig residual is `"0"`; exact unitary check residual is $3.47\times 10^{-17}$ (T-odd minus CP-odd: `0.0`).
5. **Naumov–Harrison–Scott (NHS) invariance** (`hep-ph/9912435`, printed Eq. (7)): Adding $V=\mathrm{diag}(A,0,0)$ leaves $\mathrm{Im}(H_{01}H_{12}H_{20})$ strictly invariant (`"0"`), giving
   $$\tilde J_{\mathrm{CP}}\,\Delta\tilde m^2_{21}\Delta\tilde m^2_{31}\Delta\tilde m^2_{32} = J_{\mathrm{CP}}\,\Delta m^2_{21}\Delta m^2_{31}\Delta m^2_{32},$$
   with exact eigenvalue sign $\mathrm{Im}(H_{01}H_{12}H_{20}) = +(\lambda_1-\lambda_0)(\lambda_2-\lambda_0)(\lambda_2-\lambda_1)J$ (residual $2.78\times 10^{-17}$).
6. **Toshev identity:** $\mathrm{Im}(H_{12}) = \Delta m^2_{21} c_{12}s_{12}s_{13}\sin\delta_{\mathrm{CP}}$ is strictly invariant under $A$ (`"0"`), and numerically $\sin 2\tilde\theta_{23}\sin\tilde\delta_{\mathrm{CP}} = \sin 2\theta_{23}\sin\delta_{\mathrm{CP}}$ holds across $E\in[0.2, 20]\,\mathrm{GeV}$ (DUNE crust $\rho=2.848\,\mathrm{g/cm^3}$) with max relative error $1.93\times 10^{-12}$ ($2.79\times 10^{-15}$ at $0.6\,\mathrm{GeV}$, $1.56\times 10^{-15}$ at $2.5\,\mathrm{GeV}$).

### 1.2 Exact Cayley–Hamilton Propagator vs 80-dps `mpmath`, DPTZ, and DMP

Subtracting $\mu = \frac{1}{3}\mathrm{tr}(H)$ leaves traceless $T = H - \mu I$, whose eigenvalues $\lambda_k$ are computed analytically via trigonometric Cardano formula and exponentiated via exact Lagrange–Sylvester interpolation
$$e^{-iT\xi} = \sum_{k=0}^{2} e^{-i\lambda_k\xi}\prod_{j\neq k}\frac{T-\lambda_j I}{\lambda_k-\lambda_j}$$
with scaling-and-squaring degree-26 Taylor fallback for near-degenerate spectra (degenerate test residual `< 1e-14`).

Across all 12 benchmark points spanning JUNO ($0.004\,\mathrm{GeV}$, $52.5\,\mathrm{km}$), low-energy ($0.1\,\mathrm{GeV}$, $250\,\mathrm{km}$), T2K ($0.6\,\mathrm{GeV}$, $295\,\mathrm{km}$, NO & IO), NOvA ($1.8\,\mathrm{GeV}$, $810\,\mathrm{km}$), DUNE ($0.8, 2.5, 10.0\,\mathrm{GeV}$, $1300\,\mathrm{km}$, NO & IO), and vacuum:

| Metric | Max value across 12 benchmarks |
| :--- | :--- |
| C++17 `long double` vs 80-dps `mpmath.expm` | $5.55\times 10^{-17}$ (`0.0` on 9/12 points) |
| C++17 unitarity error $\lVert S^\dagger S - I\rVert_\infty$ | $2.57\times 10^{-17}$ |
| C++17 NHS relative invariance residual | $0.0$ |
| Denton–Parke–Tao–Zhang (`arXiv:1908.03795`, Thm. 1) $\lvert U^m_{ei}\rvert^2$ error | $4.55\times 10^{-15}$ |
| DMP 0th-order (`arXiv:1604.08167`) $\lvert\Delta P_{\mu e}\rvert$ ($E\ge 0.5\,\mathrm{GeV}$) | $1.51\times 10^{-4}$ (T2K IO: $1.2\times 10^{-6}$ after fixing IO branch) |

*Note on a bug caught during development:* Our initial `dmp_pmue_0th` used `atan2(2 H_02, H_22 - H_00)` without tracking `sgn(dm31)`, causing a `1.29e-2` branch-jump error on `T2K_IO_0.6`; multiplying both `atan2` arguments by `sgn(dm31)` reduced the worst-case LBL error 85$\times$ to $1.51\times 10^{-4}$.

### 1.3 Fake Matter CP Asymmetry, Multi-Layer T-odd Isolation, and Low-Energy Imitation

- **DUNE constant-matter fake CP asymmetry** ($L=1300\,\mathrm{km}, \rho=2.848\,\mathrm{g/cm^3}, s_{23}^2=0.55$, NO): at CP-conserving $\delta_{\mathrm{CP}}=0$ ($\pi$), $\Delta P_{\mu e}^{\mathrm{mat}} = +0.0425$ ($+0.0434$) at $E=2.5\,\mathrm{GeV}$, exceeding the vacuum intrinsic signal $\Delta P_{\mu e}^{\mathrm{vac}}(-\pi/2) = +0.0263$. Meanwhile, the effective matter angle shifts only modestly ($\Delta\theta_{23} = -0.0001^\circ$ at $8\,\mathrm{GeV}$, $-0.0099^\circ$ at $20\,\mathrm{GeV}$) while $J_m/J_{\mathrm{vac}}$ drops to $0.1860$ at $2.5\,\mathrm{GeV}$ and $0.0210$ at $20\,\mathrm{GeV}$.
- **Multi-layer Earth T-odd isolation** (`300-700-300 km`, $E=1.5\,\mathrm{GeV}$): in a symmetric profile (`2.7-4.5-2.7 g/cm^3`), $P_{\mu e}-P_{e\mu} = 2.08\times 10^{-17}$ at $\delta_{\mathrm{CP}}=0$ vs $+0.01637$ at $-\pi/2$ (C++17 vs Python max diff $4.44\times 10^{-16}$). Breaking profile symmetry (`2.7-4.5-3.3 g/cm^3`) creates a nonzero fake T-odd signal $-1.15\times 10^{-4}$ even at $\delta_{\mathrm{CP}}=0$.
- **Minakata–Nunokawa low-energy vacuum imitation** (`hep-ph/0004114v2`, $L=250\,\mathrm{km}$, $\rho=2.7$): at $E=100\,\mathrm{MeV}$ and $\delta_{\mathrm{CP}}=+\pi/2$, $\Delta P_{\mu e}^{\mathrm{mat}} = -0.1216$ matches $\Delta P_{\mu e}^{\mathrm{vac}} = -0.1239$ to within $-1.86\%$ (fake $\delta=0$ asymmetry is only $+0.00193$).

---

## Theorem 2 — Certified Jarlskog $J_{\mathrm{CP}}^{\max}$, JUNO Precision Propagation, and Matter-Resonance Bounds

**Scripts:** `scripts/prove_theorem_2.py`, `data/results_t2.json` (`python-flint 0.9.0`, 80-dps Arb balls).

### 2.1 Theoretical Global Ceiling

Maximizing $g(x,y,z) = x(1-x)\,y(1-y)\,z(1-z)^2$ on $(0,1)^3$ (`x=s12^2, y=s23^2, z=s13^2`) yields a unique interior critical point $(1/2, 1/2, 1/3)$ with strictly negative-definite Hessian eigenvalues, factored AM–GM gaps $\frac{1}{4}-x(1-x) = (x-\frac{1}{2})^2 \ge 0$ and $\frac{4}{27}-z(1-z)^2 = \frac{1}{27}(3z-1)^2(4-3z) \ge 0$ (strictly positive on $(0,1)\setminus\{1/3\}$), and exact global ceiling:

$$\lvert J_{\mathrm{CP}}\rvert \le \frac{1}{6\sqrt{3}} \in [0.0962250448649376,\, 0.0962250448649377].$$

### 2.2 Empirical $J_{\mathrm{CP}}^{\max}$ Enclosures and JUNO Impact

| Dataset | $J_{\mathrm{CP}}^{\max} \pm \sigma$ | Rel. $\sigma$ | Variance share $(\theta_{12},\theta_{13},\theta_{23})$ |
| :--- | :--- | :--- | :--- |
| NuFIT 6.0 `IC19` NO (`2410.05380`) | $0.033169 \pm 0.000543$ | 1.64% | (40.5%, 55.3%, 4.2%) |
| NuFIT 6.0 `IC19` IO | $0.033399 \pm 0.000545$ | 1.63% | (40.4%, 55.3%, 4.3%) |
| NuFIT 6.0 `IC24+SK` NO | $0.033533 \pm 0.000542$ | 1.62% | (41.0%, 57.7%, 1.2%) |
| NuFIT 6.0 `IC24+SK` IO | $0.033540 \pm 0.000539$ | 1.61% | (41.6%, 55.6%, 2.9%) |
| T2K+NOvA 2025 NO (`2510.19888v2`) | $0.033098 \pm 0.000685$ | 2.07% | (32.5%, 54.6%, 12.9%) |
| T2K+NOvA 2025 IO | $0.033157 \pm 0.000674$ | 2.03% | (33.6%, 52.1%, 14.3%) |
| JUNO 59.1d (`2511.14593`) + NF6.0 NO | $0.033569 \pm 0.000492$ | 1.46% | (28.1%, 70.3%, 1.5%) |
| JUNO+NF6.1 (`2601.09791`) + NF6.0 NO | $0.033581 \pm 0.000460$ | 1.37% | (17.9%, 80.4%, 1.7%) |

JUNO's first 59.1 days reduce the $\theta_{12}$ contribution to $\sigma(J_{\mathrm{CP}}^{\max})$ by **`1.33x`**, and the combined JUNO+NuFIT 6.1 fit (`arXiv:2601.09791`, *JHEP* 04 (2026) 089) reduces it by **`1.79x`** (from $3.47\times 10^{-4}$ to $1.94\times 10^{-4}$), shifting the error budget overwhelmingly onto $\theta_{13}$ (80.4%).

### 2.3 MSW Resonances, Certified Matter Enhancement, and Harrison–Scott Threefold Maximality

From the exact flavor-basis characteristic polynomial in 80-dps Arb (eigenvalues cross-checked vs `3x3` Hermitian matrix to $\le 2.57\times 10^{-18}\,\mathrm{eV}^2$):

- **Solar avoided crossing (NO):** $\min(\lambda_1-\lambda_0) = 6.916\times 10^{-5}\,\mathrm{eV}^2$ at $E = 142.8\,\mathrm{MeV}$ (crust $\rho=2.7$), $86.5\,\mathrm{MeV}$ (mantle $4.5$), $35.9\,\mathrm{MeV}$ (core $11.5$).
- **Peak matter Jarlskog enhancement:** $\mathcal{R} = J_m/J_{\mathrm{vac}} = [1.09550035542749951 \pm 4.04\times 10^{-18}]$ at $A = 3.132\times 10^{-5}\,\mathrm{eV}^2$ ($152.0\,\mathrm{MeV}$ in crust), yielding $\lvert J_m\rvert_{\max} = 0.03674$.
- **Atmospheric avoided crossing (NO):** $\min(\lambda_2-\lambda_1) = 7.327\times 10^{-4}\,\mathrm{eV}^2$ at $E = 11.54\,\mathrm{GeV}$ (crust), $7.00\,\mathrm{GeV}$ (mantle), $2.90\,\mathrm{GeV}$ (core), where $\mathcal{R} = [0.110716725692364177 \pm 1.92\times 10^{-19}]$ (local peak near atmospheric shoulder: $0.11745$ at $10.04\,\mathrm{GeV}$ in crust).
- **Harrison–Scott threefold maximal mixing** (`hep-ph/9912435`, printed Eqs. (11)–(13)): at $\delta_{\mathrm{CP}}=\pm\pi/2$ with $\Delta m^2_{12}/\Delta m^2_{13} = 0.82300$ and $A/\Delta m^2_{13} = 0.27470$, all nine elements satisfy $\lvert U^m_{\alpha i}\rvert^2 = 1/3$ (max error $3.05\times 10^{-15}$) and $\lvert J_m\rvert$ **saturates** the exact Theorem 2 ceiling $1/(6\sqrt{3})$ (error $2.78\times 10^{-17}$).

---

## Theorem 3 — Exact Eightfold/Biprobability Degeneracies, Broadband Breaking, and Magic Baseline

**Scripts:** `scripts/prove_theorem_3.py`, `data/results_t3.json`.

Solving $P(\nu_\mu\to\nu_e)$ and $P(\bar\nu_\mu\to\bar\nu_e)$ simultaneously using the **exact** 3-flavor Cayley–Hamilton propagator (benchmark: NuFIT 6.0 NO, $s_{23}^2=0.56$, $\delta_{\mathrm{CP}}=-0.35\pi = -63^\circ$):

1. **Exact clone counts (free $\theta_{13}$, fixed $\lvert\Delta m^2_{3\ell}\rvert$):**
   - **T2K** ($295\,\mathrm{km}, 0.6\,\mathrm{GeV}$): `3` exact clones (NO same-octant intrinsic clone at $s_{13}^2=0.02235, \delta=-117.8^\circ$; NO flip-octant clone at $s_{13}^2=0.02819, \delta=-53.2^\circ$). Reactor $\theta_{13}$ rejects the flip-octant clone (`min rms residual = 0.01443`).
   - **NOvA** ($810\,\mathrm{km}, 1.8\,\mathrm{GeV}$): `4` exact clones (both intrinsic NO clones plus two flip-octant clones at $s_{13}^2=0.0281\text{–}0.0297$).
   - **DUNE** ($1300\,\mathrm{km}, 2.5\,\mathrm{GeV}$): `3` exact clones (NO intrinsic at $s_{13}^2=0.02187, \delta=-115.6^\circ$; two flip-octant clones at $s_{13}^2=0.0278\text{–}0.0284$). Wrong-MO reactor-fixed minimum distance is $0.05975$ (nearly $6\times$ T2K's $0.01027$ and $2\times$ NOvA's $0.02964$).
2. **Minakata–Nunokawa biprobability ellipses (`hep-ph/0108085`):**
   - **T2K:** center separation $0.01202$, **overlaps** (`min_dist = 0.0`).
   - **NOvA:** center separation $0.03079$, **overlaps** (`min_dist = 0.0`).
   - **DUNE 1st max ($2.5\,\mathrm{GeV}$):** center separation $0.06138$, **disjoint** (`min_dist = 0.02560`!).
   - **DUNE 2nd max ($0.83\,\mathrm{GeV}$):** center separation $0.03338$, **overlaps** (`min_dist = 0.0`).
3. **Worst-case wrong-ordering RMS $\Delta P$ across $\delta_{\mathrm{CP}}\in[-\pi,\pi]$:**
   - Single-energy T2K: $0.00031$; single-energy NOvA: $0.00009$; **T2K+NOvA:** $0.00745$; DUNE 1st max only: $0.01811$; **DUNE 1st+2nd max:** $0.02346$ (`76x` higher than T2K single-E and `260x` higher than NOvA single-E).
4. **Magic baseline (`hep-ph/0112119`):** SymPy confirms $\sin(A)/A \to 0$ at $A = \pi$, giving $L_{\mathrm{magic}} = 2\pi/(\sqrt{2}G_F N_e) = 7555.5\,\mathrm{km}$ for $\rho=4.3\,\mathrm{g/cm^3}, Y_e=0.5$ ($7644.4\,\mathrm{km}$ at $\rho=4.25$). The exact 3-flavor solar term shifts the numerical minimum of the peak-to-peak $\delta_{\mathrm{CP}}$ swing at $E=5\,\mathrm{GeV}$ to $L_{\mathrm{exact}} = 8235.8\,\mathrm{km}$, where $\Delta P_{\mathrm{p2p}} = 0.00187$ (a **`16.6x` suppression** relative to DUNE's $0.03112$ at $2.5\,\mathrm{GeV}$).

---

## Theorem 4 — NSI & Non-Unitarity $\delta_{\mathrm{CP}}$-Mimicry and Fisher / Cramér–Rao Bounds

**Scripts:** `scripts/prove_theorem_4.py`, `data/results_t4.json`.

### 4.1 Complex Neutral-Current NSI Reconciliation (`arXiv:2008.01110`)

Using the T2K+NOvA 2025 Table 1 Asimov benchmarks ($\delta_{\mathrm{T2K}}=-0.51\pi$, $\delta_{\mathrm{NOvA}}=+0.83\pi$, NO), exact 3-flavor fitting reproduces the Denton–Gehrlein–Pestes (PRL 126, 051801, 2021) solution cleanly:

- **$\epsilon_{e\mu}$:** $\lvert\epsilon_{e\mu}\rvert = 0.1824$, $\phi_{e\mu} = 1.488\pi \approx 3\pi/2$, $\delta_{\mathrm{true}} = -0.504\pi$, RMS probability residual $3.15\times 10^{-3}$ (C++17 `--nsi` vs Python error $2.08\times 10^{-17}$).
- **$\epsilon_{e\tau}$:** $\lvert\epsilon_{e\tau}\rvert = 0.3112$, $\phi_{e\tau} = 1.526\pi \approx 3\pi/2$, $\delta_{\mathrm{true}} = -0.501\pi$, RMS residual $4.30\times 10^{-3}$ (C++17 vs Python error `0.0`).
- **Analytic DGP estimate comparison:** the leading-order formula yields $\lvert\epsilon_{e\mu}\rvert \approx 0.409$, $\lvert\epsilon_{e\tau}\rvert \approx 0.370$, and unphysical $\sin\delta \approx -1.66$, showing that exact 3-flavor evolution is quantitatively required when $a_{\mathrm{NOvA}}-a_{\mathrm{T2K}}$ is small.

### 4.2 Exact Non-Unitarity Mimicry (`arXiv:1503.08879`, `arXiv:1604.05690`)

Using lower-triangular $N = T U$ with exact CC+NC matter potential $N^\dagger V_{\mathrm{CC+NC}} N$ and amplitude $S = N e^{-i H_{\mathrm{mass}} L/(2E)} N^\dagger$:

- **Zero-distance theorem:** $P_{\mu e}(L=0) = \alpha_{11}^2\lvert\alpha_{21}\rvert^2$ holds exactly (residual `0.0` at machine precision).
- **CP-conserving mimicry at DUNE ($1300\,\mathrm{km}, 2.5\,\mathrm{GeV}$):** starting from $\delta_{\mathrm{true}}=0^\circ$, $\lvert\alpha_{21}\rvert=0.01$ ($\alpha_{11}=\alpha_{22}=\sqrt{0.99}$) matches the unitary curve at $\delta_{\mathrm{fake}}=179.6^\circ$ with RMS residual $2.95\times 10^{-5}$, while producing $P_{\mu e}(0) = 9.9\times 10^{-5}$; at $\lvert\alpha_{21}\rvert=0.05$, $\delta_{\mathrm{fake}}=-173.6^\circ$ with $P_{\mu e}(0) = 2.38\times 10^{-3}$, demonstrating how near-detector zero-distance bounds lift the mimicry.

### 4.3 Fisher Information Matrix & Cramér–Rao $\delta_{\mathrm{CP}}$ Bounds

Evaluated at $\delta_{\mathrm{CP}}=-\pi/2, s_{23}^2=0.55, s_{13}^2=0.02215$ (with reactor prior $\sigma(s_{13}^2)=0.00057$; Cartesian Re/Im parameterizations avoid phase singularities; finite-difference step-halving `h=1e-5` vs `5e-6` max rel diff $1.48\times 10^{-9}$):

| Experiment | SM $\sigma_{\mathrm{CR}}(\delta)$ | +NSI $\epsilon_{e\mu}$ (VIF) | +NSI $\epsilon_{e\tau}$ | +NU (loose) | +NU (ND $\sigma=0.01$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| T2K | $56.36^\circ$ | $57.09^\circ$ ($\times 1.01$, 1.03) | $56.68^\circ$ ($\times 1.01$) | $57.73^\circ$ ($\times 1.02$) | $57.24^\circ$ ($\times 1.02$) |
| NOvA | $67.25^\circ$ | $71.22^\circ$ ($\times 1.06$, 1.13) | $71.13^\circ$ ($\times 1.06$) | $73.23^\circ$ ($\times 1.09$) | $69.50^\circ$ ($\times 1.03$) |
| T2K+NOvA | $43.17^\circ$ | $44.04^\circ$ ($\times 1.02$, 1.04) | $43.85^\circ$ ($\times 1.02$) | $44.64^\circ$ ($\times 1.03$) | $43.94^\circ$ ($\times 1.02$) |
| DUNE | $9.86^\circ$ | $10.26^\circ$ ($\times 1.04$, 1.11) | $10.28^\circ$ ($\times 1.04$) | $10.95^\circ$ ($\times 1.11$) | $10.50^\circ$ ($\times 1.07$) |
| DUNE+HK | $7.87^\circ$ | $8.10^\circ$ ($\times 1.03$, 1.07) | $8.12^\circ$ ($\times 1.03$) | $8.59^\circ$ ($\times 1.09$) | $8.33^\circ$ ($\times 1.06$) |

*Scope note:* These local Cramér–Rao bounds are evaluated around $\epsilon=0, \alpha_{21}=0$; global non-Gaussian multi-modal NSI/NU degeneracy valleys (e.g., $\lvert\epsilon_{e\mu}\rvert\approx 0.18$ above) produce larger non-local shifts than local Fisher inflation.

---

## Theorem 5 — T2K vs NOvA Tension Audit & Public-Summary-Calibrated DUNE/HK/JUNO Sensitivities

**Scripts:** `scripts/prove_theorem_5.py`, `data/results_t5.json`.

### 5.1 Exact Audit of NuFIT 6.0 `tab:PG24` (All 19 Rows) and `tab:app24` Poisson Model

Recomputing exact `scipy.stats.chi2.sf(chi2, dof)` and two-sided normal quantiles `norm.isf(p/2)` across all 19 rows of NuFIT 6.0 Table `tab:PG24` (`arXiv:2410.05380`):

- **T2K vs NOvA (NO, free $\theta_{13}$):** $\chi^2/n = 7.9/4 \implies p = 0.0953$ ($1.67\sigma$; printed $0.093, 1.7\sigma$).
- **T2K vs NOvA (NO, fixed $\theta_{13}$):** $\chi^2/n = 8.0/3 \implies p = 0.0460$ ($2.00\sigma$; printed $0.045, 2.0\sigma$).
- **T2K vs NOvA (IO, free / fixed $\theta_{13}$):** $2.3/4 \implies p = 0.681$ ($0.41\sigma$) and $1.8/3 \implies p = 0.615$ ($0.50\sigma$).
- **Two flagged discrepancies in printed `tab:PG24`:**
  1. `Reac vs IC19` (IO, free $\theta_{13}$): prints `0.88/2, p = 0.64, #sigma = 0.84`, whereas exact `p = 0.6440` corresponds to **`0.462 sigma`** (`0.378 sigma` discrepancy).
  2. `NOvA vs T2K vs React vs IC24` (IO, fixed $\theta_{13}$): prints `8.2/7, p = 0.27, #sigma = 1.1`, whereas exact `chi2.sf(8.2, 7) = 0.3153` (`1.004 sigma`, $\Delta p = 0.0453$).

Applying NuFIT 6.0's exact `eq:Nnu`/`eq:Nan` rate parameterization ($A=0.05$ T2K, $0.10$ NOvA, $C'=0.28$) with exact Poisson deviance $G^2$ to all 5 appearance samples in `tab:app24` reproduces the global picture cleanly:
- **NO:** `T2K` ($\delta=-90^\circ$) vs `NOvA` ($\delta=+9.3^\circ$) yields rate-only $\chi^2_{\mathrm{PG}} = 6.99/2\text{ dof}$ ($p=0.030$); joint fit gives $\delta_{\mathrm{bf}}=-161.3^\circ$, $\Delta G^2(\text{CP-conserv.}) = 1.05$ ($\sim 1.0\sigma$).
- **IO:** `T2K` and `NOvA` both favor $\delta=-90^\circ$ ($\chi^2_{\mathrm{PG}} = 1.26/2\text{ dof}, p=0.53$); joint fit gives $\Delta G^2(\text{CP-conserv.}) = 15.64$ ($\sim 3.95\sigma$).
- **Appearance-only ordering preference:** $\Delta G^2(\mathrm{IO-NO}) = -2.87$ (weakly favoring IO, consistent with T2K+NOvA 2025 Bayes factor $1.3$ with reactor / $2.5$ without before adding atmospheric+JUNO data, which lift NO to $\Delta\chi^2_{\mathrm{IO-NO}} = 9.41$ in `arXiv:2601.09791`).

### 5.2 Public-Summary-Calibrated DUNE, Hyper-K, and JUNO Sensitivity Curves

Using a binned Poisson Asimov model with profiled channel-normalization nuisance pulls (Hyper-K calibrated directly to all 5 rows of `arXiv:2505.15019` Table 2, `10 yr = 27e21 POT`, `1:3` FHC:RHC; DUNE broadband calibrated to `arXiv:2002.03005` scale):

| Setup | $f_{3\sigma}$ (known MO) | $f_{5\sigma}$ (known MO) | $f_{3\sigma}$ (unk. MO) | $f_{5\sigma}$ (unk. MO) | $\sqrt{\Delta\chi^2}(-\pi/2)$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| HK 6 yr (3.2% sys) | 0.704 | 0.473 | 0.704 | 0.467 | 7.54$\sigma$ |
| HK 10 yr (3.2% sys) | 0.744 | 0.544 | 0.744 | 0.544 | 9.07$\sigma$ |
| DUNE 100 kt$\cdot$MW$\cdot$yr | 0.744 | 0.542 | 0.744 | 0.542 | 8.80$\sigma$ |
| DUNE 336 kt$\cdot$MW$\cdot$yr | 0.838 | 0.729 | 0.838 | 0.729 | 15.18$\sigma$ |
| DUNE 336 + HK 10 yr | 0.881 | 0.777 | 0.881 | 0.777 | 17.87$\sigma$ |

*Calibration caveat:* Our conservative 3.2% normalization-sys HK model yields slightly lower coverage than the official full-MC `arXiv:2505.15019` benchmarks (`75%/55%` at 6 yr, `~80%/60%` at 10 yr) because it omits shape-correlated flux/xsec nuisance profiling, 1d$e$ sample separation, and atmospheric+beam joint fits.

**JUNO solar-prior impact on DUNE+HK $\sigma(\delta_{\mathrm{CP}})$ at $\delta_{\mathrm{CP}}=-\pi/2$:** pre-JUNO NuFIT 6.0 `4.25 deg` $\to$ JUNO 59.1d (`2511.14593`) `4.20 deg` $\to$ JUNO+NuFIT 6.1 (`2601.09791`) `4.18 deg` $\to$ projected 6-yr sub-percent JUNO `4.15 deg`. (Solar priors strongly tighten $J_{\mathrm{CP}}^{\max}$ — `1.79x` reduction in $\theta_{12}$ share — while DUNE+HK's own statistics/systematics dominate the direct $\delta_{\mathrm{CP}}$ phase error.)

---

## Primary-Source Printed-PDF Audit & Caught Discrepancies

`data/literature_audit.json` cleanly separates **`21/21` `checked_by_calculation`** entries (all `passed` fields dynamically computed from numeric residuals $\le$ tolerances; zero hardcoded booleans) from **`8` `manual_reading_only`** entries. Key printed-PDF discrepancies caught:

1. **`hep-ph/0004114v2.pdf` (Minakata & Nunokawa 2000):**
   - Printed **Eq. (3)** (`probvac`) writes $\sin^2(\Delta_{12}L)$ instead of $\sin^2(\Delta_{12}L/2)$ in the last CP-odd term (error `0.242` at $\Delta_{13}L=1.2, \Delta_{12}L=0.3$).
   - Printed **Eq. (5)** writes prefactor `0.26` vs exact `0.25339` (`+2.61%`).
   - Printed **Eq. (15)** writes $(Y_e/0.5)$ in the numerator of $E_r$ instead of $(Y_e/0.5)^{-1}$ (prefactor `48.6` vs exact `48.53 MeV`).
2. **`arXiv:2510.19888v2.pdf` (T2K+NOvA joint, *Nature* 646, 818–824, 2025):**
   - Methods text prints the reactor Gaussian prior as `(2.18 +/- 0.007) x 10^{-2}` in $\sin^2\theta_{13}$ (10$\times$ too narrow); Arb propagation proves `(2.18 +/- 0.07) x 10^{-2}` yields $\sin^2 2\theta_{13} = 0.0853 \pm 0.0028$, matching `tab:hpds` ($0.0855\pm 0.0027$, ratio `0.964` vs typo ratio `9.64`).
3. **`arXiv:2410.05380.pdf` (NuFIT 6.0, *JHEP* 12 (2024) 216):**
   - Printed Table `tab:PG24`: `Reac vs IC19` (IO) gives `0.88/2, p = 0.64, #sigma = 0.84` vs exact `0.462 sigma`; `NOvA vs T2K vs React vs IC24` (IO) gives `8.2/7, p = 0.27` vs exact `p = 0.3153`.
4. **`arXiv:2601.09791v9` (Esteban et al., *JHEP* 04 (2026) 089):**
   - Internal TeX mismatch: `eq:dmq3l-BF` reports $\Delta m^2_{32} = -2.510^{+0.024}_{-0.023}$ (w/o SK-ATM) and $-2.484\pm 0.020$ (with SK-ATM), whereas the subsequent shift display starts from $-2.500^{+0.024}_{-0.023}$ and $-2.483\pm 0.020$.
