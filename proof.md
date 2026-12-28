# PC-156: CP-Violating Phase in Three-Flavor Neutrino Oscillations — Certified Partial Result

## Scope and Open Status

Physics Commons problem **PC-156** (`PC-000156`) asks: *"What is the Dirac phase in three-neutrino mixing, and does it cause intrinsic differences between neutrino and antineutrino flavor transitions?"*

- **Settled theory:** In the unitary $3\times 3$ PMNS matrix $U(\theta_{12},\theta_{13},\theta_{23},\delta_{\mathrm{CP}})$, five of the six complex phases are absorbed into charged-lepton and neutrino fields, leaving one rephasing-invariant Dirac phase $\delta_{\mathrm{CP}}$ (two additional Majorana phases drop identically out of all flavor-oscillation probabilities). Whenever $\sin\delta_{\mathrm{CP}}\neq 0$ and all three mixing angles are non-trivial, $J_{\mathrm{CP}} = \mathrm{Im}(U_{e1}U_{\mu 2}U_{e2}^*U_{\mu 1}^*)$ is nonzero and induces an intrinsic vacuum CP-odd and T-odd difference between $\nu_\alpha\to\nu_\beta$ and $\bar\nu_\alpha\to\bar\nu_\beta$ ($\alpha\neq\beta$).
- **Open experimental question:** Determining the true value of $\delta_{\mathrm{CP}}$ and establishing leptonic CP violation **unconditionally** (independent of neutrino mass ordering, $\theta_{23}$ octant, and BSM matter/non-unitarity mimicry) remains strictly **open**. The first joint T2K+NOvA analysis (`arXiv:2510.19888v2`, *Nature* 646, 818–824, 2025) excludes $J_{\mathrm{CP}}=0$ at $>3\sigma$ *only* under inverted ordering ($\delta_{\mathrm{CP}}\in[-0.92\pi,-0.04\pi]$), while normal ordering allows $\delta_{\mathrm{CP}}\in[-1.38\pi,0.30\pi]$ (containing both $0$ and $\pi$). NuFIT 6.0 `IC24+SK` normal ordering (`arXiv:2410.05380`) is consistent with CP conservation within $1\sigma$.

This submission provides five disjoint, rigorously certified analytical and numerical results plus a printed-PDF primary-source audit (`23/23` live `checked_by_calculation` items, `8` `manual_reading_only` items, zero hardcoded booleans).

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

From the exact flavor-basis characteristic polynomial discriminant $\mathrm{disc}(A) = \bigl((\lambda_1-\lambda_0)(\lambda_2-\lambda_0)(\lambda_2-\lambda_1)\bigr)^2$ in 80-dps outward-rounded Arb (conditioned on the **exact nominal decimal** NuFIT 6.0 `IC24+SK` NO inputs $s_{12}^2=0.308$, $s_{13}^2=0.02215$, $\Delta m^2_{21}=7.49\times 10^{-5}\,\mathrm{eV}^2$, $\Delta m^2_{31}=2.513\times 10^{-3}\,\mathrm{eV}^2$; experimental uncertainties are propagated separately in §2.2; eigenvalues cross-checked vs `3x3` Hermitian matrix to $\le 2.05\times 10^{-18}\,\mathrm{eV}^2$):

- **Global extremum certification:** $\mathrm{disc}(A)$ is a degree-4 polynomial in $A$ with positive leading coefficient, so $\mathcal{R}(A)=J_m/J_{\mathrm{vac}}=\Delta m^2_{21}\Delta m^2_{31}\Delta m^2_{32}/\sqrt{\mathrm{disc}(A)}$ is extremized exactly at the roots of the cubic $\mathrm{disc}'(A)=0$. Certifying all 3 disjoint real roots in outward-rounded 80-dps Arb (strict endpoint sign change + nonzero $\mathrm{disc}''$ on each enclosing ball) establishes the global maximum over **all** $A\in\mathbb{R}$ (both neutrinos and antineutrinos).
- **Solar avoided crossing (NO):** $\min(\lambda_1-\lambda_0) = 6.915754\times 10^{-5}\,\mathrm{eV}^2$ at $A = 2.942142\times 10^{-5}\,\mathrm{eV}^2$ ($E = 142.8\,\mathrm{MeV}$ crust $\rho=2.7$, $86.5\,\mathrm{MeV}$ mantle $4.5$, $35.9\,\mathrm{MeV}$ core $11.5$), certified via implicit differentiation of $p(\lambda,A)=0$.
- **Peak matter Jarlskog enhancement (global max over $A\in\mathbb{R}$):** $A_{\mathrm{sol}}^* \in [3.13201301082266405269993,\,3.13201301082266405270056]\times 10^{-5}\,\mathrm{eV}^2$ ($151.983\,\mathrm{MeV}$ in crust, $92.111\,\mathrm{MeV}$ mantle, $38.204\,\mathrm{MeV}$ core), yielding
  $$\mathcal{R}_{\max} \in [1.09550035542749965197544,\, 1.09550035542749965197632]$$
  (verified directly in `scripts/check_all.py` to strictly enclose $\mathcal{R}(A)$ evaluated at the reported float `A_ev2 = 3.132013010822664e-5`), and $\lvert J_m\rvert_{\max} = 0.03674$.
- **Intermediate local minimum:** $A = 1.512347\times 10^{-3}\,\mathrm{eV}^2$ ($7.339\,\mathrm{GeV}$ crust), $\mathcal{R} \in [0.113182240924807220950196,\, 0.113182240924807220950219]$.
- **Atmospheric avoided crossing & shoulder (NO):** $\min(\lambda_2-\lambda_1) = 7.326653\times 10^{-4}\,\mathrm{eV}^2$ at $A = 2.379093\times 10^{-3}\,\mathrm{eV}^2$ ($E = 11.545\,\mathrm{GeV}$ crust, $6.997\,\mathrm{GeV}$ mantle, $2.902\,\mathrm{GeV}$ core), where $\mathcal{R} \in [0.110716725726224832341175,\, 0.110716725726224832341220]$ (at exact $A_{\mathrm{gap},12}^*$; local peak near atmospheric shoulder at $A = 2.069108\times 10^{-3}\,\mathrm{eV}^2$, $10.040\,\mathrm{GeV}$ crust: $\mathcal{R} \in [0.117445614729820470677453,\, 0.117445614729820470677465]$).
- **Harrison–Scott threefold maximal mixing** (`hep-ph/9912435`, printed Eqs. (11)–(13)): at $\delta_{\mathrm{CP}}=\pm\pi/2$ with $\Delta m^2_{12}/\Delta m^2_{13} = 0.822997$ and $A/\Delta m^2_{13} = 0.274698$, all nine elements satisfy $\lvert U^m_{\alpha i}\rvert^2 = 1/3$ (max error $6.11\times 10^{-16}$) and $\lvert J_m\rvert$ **saturates** the exact Theorem 2 ceiling $1/(6\sqrt{3})$ (float64 error `0.0`).

---

## Theorem 3 — Exact Eightfold/Biprobability Degeneracies, Broadband Breaking, and Magic Baseline

**Scripts:** `scripts/prove_theorem_3.py`, `data/results_t3.json`.

Solving $P(\nu_\mu\to\nu_e)$ and $P(\bar\nu_\mu\to\bar\nu_e)$ simultaneously using the **exact** 3-flavor Cayley–Hamilton propagator (benchmark: NuFIT 6.0 NO, $s_{23}^2=0.56$, $\delta_{\mathrm{CP}}=-0.35\pi = -63^\circ$):

1. **Free-$\theta_{13}$ solutions found numerically (fixed $\lvert\Delta m^2_{3\ell}-\Delta m^2_{21}/2\rvert$, fixed octants $s_{23}^2\in\{0.56, 0.44\}$, searched on $s_{13}^2\in[10^{-4}, 0.25]$, $\delta_{\mathrm{CP}}\in[-\pi,\pi)$ with $80\times 144$ sign-change cell seeding + generating-point seed; counts are strictly solutions found, no global completeness proof claimed):**
   - **T2K** ($295\,\mathrm{km}, 0.6\,\mathrm{GeV}$, $\delta=-63^\circ$): `4` solutions found **including** the generating point (`3` distinct non-generating clones found; residual $\le 5.6\times 10^{-17}$): NO `same_oct` generating point $(s_{13}^2=0.02215, \delta=-63.0^\circ)$ + intrinsic clone $(0.022352, -117.77^\circ)$; NO `flip_oct` ($s_{23}^2=0.44$) clones $(0.028189, -53.19^\circ)$ and **$(0.028573814331707, -127.5992047134^\circ)$**; `0` found in IO. Reactor $\theta_{13}$ rejects both flip-octant clones (`min rms residual = 0.01443`).
   - **NOvA** ($810\,\mathrm{km}, 1.8\,\mathrm{GeV}$, $\delta=-63^\circ$): `4` solutions found **including** the generating point (`3` distinct non-generating clones found): NO `same_oct` generating point + intrinsic clone $(0.023034, -121.31^\circ)$; NO `flip_oct` ($s_{23}^2=0.44$) clones $(0.028056, -54.61^\circ)$ and $(0.029660, -129.74^\circ)$; `0` found in IO.
   - **DUNE** ($1300\,\mathrm{km}, 2.5\,\mathrm{GeV}$, $\delta=-63^\circ$): `4` solutions found **including** the generating point (`3` distinct non-generating clones found): NO `same_oct` generating point + intrinsic clone $(0.021873, -115.62^\circ)$; NO `flip_oct` ($s_{23}^2=0.44$) clones $(0.027841, -123.86^\circ)$ and $(0.028355, -54.93^\circ)$; `0` found in IO.
   - **T2K at $\delta=-90^\circ$** (`T2K_minus90`): `4` solutions found **including** the generating point (`3` distinct non-generating clones found): NO `same_oct` generating point $(0.02215, -90.0^\circ)$ + nearby intrinsic clone $(0.022153, -90.83^\circ)$; NO `flip_oct` clones $(0.028113, -64.10^\circ)$ and $(0.028394, -116.75^\circ)$; `0` found in IO.
   - **Wrong-MO reactor-fixed minimum residual minimized over BOTH octants ($s_{23}^2\in\{0.56, 0.44\}$):** T2K `0.01027` (`same_oct`; `flip_oct` `0.01842`), NOvA `0.02964` (`same_oct`; `flip_oct` `0.03208`), and **DUNE `0.05715` (`flip_oct`; `same_oct` `0.05975`)** — DUNE's both-octant minimum is **`5.56x`** T2K's and **`1.93x`** NOvA's.
2. **Minakata–Nunokawa biprobability ellipses (`hep-ph/0108085`):**
   - **T2K:** center separation $0.01202$, **overlaps** (`min_dist = 0.0`).
   - **NOvA:** center separation $0.03079$, **overlaps** (`min_dist = 0.0`).
   - **DUNE 1st max ($2.5\,\mathrm{GeV}$):** center separation $0.06138$, **disjoint** (`min_dist = 0.02560`!).
   - **DUNE 2nd max ($0.83\,\mathrm{GeV}$):** center separation $0.03338$, **overlaps** (`min_dist = 0.0`).
3. **Worst-case wrong-ordering RMS $\Delta P$ across $\delta_{\mathrm{CP}}\in[-\pi,\pi]$ (minimized over both octants $s_{23}^2\in\{0.56,0.44\}$; `same_oct`-only in parentheses where larger):**
   - Single-energy T2K: $0.00031$; single-energy NOvA: $0.00009$; **T2K+NOvA:** $0.00745$; DUNE 1st max only: $0.01696$ (`0.01811`); **DUNE 1st+2nd max:** $0.02141$ (`0.02346`, `69x` higher than T2K single-E and `229x` higher than NOvA single-E); T2K+DUNE 1st+2nd: $0.01848$ (`0.01924`).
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

- **Zero-distance theorem:** $P_{\mu e}(L=0) = \alpha_{11}^2\lvert\alpha_{21}\rvert^2$ holds exactly (residual `2.17e-19` at machine precision).
- **Selecting by $\max\lvert\sin\delta_{\mathrm{fake}}\rvert$ (fixing the prior $\lvert\delta_{\mathrm{fake}}\rvert$ bug that selected CP-conserving phases near $\pm 180^\circ$) and explicit mimicry threshold (`DUNE 1300 km, 2.5 GeV`, $\delta_{\mathrm{true}}=0^\circ$, $\alpha_{11}=\alpha_{22}=\sqrt{1-\lvert\alpha_{21}\rvert}$, 128-point $\phi_{21}$ scan):** To distinguish faithful probability mimicry from a merely shifted poor fit, we compare `rms_dP` against DUNE's $2.5\,\mathrm{GeV}$ unitary CP half-swing (`0.01562` for $\nu$, `0.00978` for $\bar\nu$) and define **strict mimicry** as $\mathrm{rms}\,\Delta P \le 10^{-3}$ ($<7\%$ of the $\nu$ half-swing; **loose mimicry** $\le 2\times 10^{-3}$):

| $\lvert\alpha_{21}\rvert$ | $P_{\mu e}(0)$ | Unconstrained $\max\lvert\sin\delta_{\mathrm{fake}}\rvert$ ($\delta_{\mathrm{fake}}$, $\phi_{21}/\pi$, `rms_dP`) | Strict mimic $\mathrm{rms}\le 10^{-3}$ | Loose mimic $\mathrm{rms}\le 2\times 10^{-3}$ | Best-fit ($\min\mathrm{rms}$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.000` | `0.0` | `0.0000` ($0.00^\circ$, —, `2.0e-17`) | $0.00^\circ$ (`2.0e-17`) | $0.00^\circ$ (`2.0e-17`) | $0.00^\circ$ (`2.0e-17`) |
| `0.005` | `2.49e-5` | `0.1109` ($+6.37^\circ$, `1.906`, **`0.00224`**) | $+3.53^\circ$ (`0.00098`) | $+5.86^\circ$ (`0.00196`) | $+1.00^\circ$ (`9.8e-6`) |
| `0.010` | `9.90e-5` | `0.2174` ($+12.56^\circ$, `1.906`, **`0.00441`**) | $+4.25^\circ$ (`0.00084`) | $+6.93^\circ$ (`0.00190`) | $+178.06^\circ$ (`2.7e-5`) |
| `0.020` | `3.92e-4` | `0.4172` ($+24.66^\circ$, `1.906`, **`0.00857`**) | $+6.26^\circ$ (`0.00078`) | $+8.99^\circ$ (`0.00185`) | $+4.43^\circ$ (`6.7e-5`) |
| `0.030` | `8.73e-4` | `0.5976` ($+36.70^\circ$, `1.906`, **`0.01250`**) | $+8.86^\circ$ (`0.00090`) | $+11.55^\circ$ (`0.00196`) | $+173.40^\circ$ (`1.6e-5`) |
| `0.050` | `2.38e-3` | `0.8709` ($+60.57^\circ$, `1.906`, **`0.01967`**) | $+13.06^\circ$ (`0.00066`) | $+15.25^\circ$ (`0.00152`) | $+2.36^\circ$ (`8.8e-5`) |

None of the unconstrained $\max\lvert\sin\delta_{\mathrm{fake}}\rvert$ points pass even the loose `2e-3` mimicry threshold (`0.01967` at $\lvert\alpha_{21}\rvert=0.05$ exceeds DUNE's entire $\nu$ CP half-swing `0.01562`), so they represent shifted fits rather than faithful mimics; imposing strict mimicry $\mathrm{rms}\,\Delta P\le 10^{-3}$ limits the induced CP-violating phase to $+3.53^\circ\text{–}+13.06^\circ$ across $\lvert\alpha_{21}\rvert=0.005\text{–}0.05$ (while the closest matches lie near CP conservation, $1^\circ\text{–}4^\circ$ from $0^\circ$ or $180^\circ$). Near-detector zero-distance bounds on $P_{\mu e}(0)=\alpha_{11}^2\lvert\alpha_{21}\rvert^2$ further constrain the allowed non-unitarity.

### 4.3 Fisher Information Matrix & Cramér–Rao $\delta_{\mathrm{CP}}$ Bounds

Evaluated at $\delta_{\mathrm{CP}}=-\pi/2, s_{23}^2=0.55, s_{13}^2=0.02215$ (with reactor prior $\sigma(s_{13}^2)=0.00057$; Cartesian Re/Im parameterizations avoid phase singularities; finite-difference step-halving `h=1e-5` vs `5e-6` max rel diff $1.48\times 10^{-9}$):

| Experiment | SM $\sigma_{\mathrm{CR}}(\delta)$ | +NSI $\epsilon_{e\mu}$ (VIF) | +NSI $\epsilon_{e\tau}$ | +NU (loose) | +NU (ND $\sigma=0.01$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| T2K | $56.36^\circ$ | $57.09^\circ$ ($\times 1.01$, 1.03) | $56.68^\circ$ ($\times 1.01$) | $57.73^\circ$ ($\times 1.02$) | $57.24^\circ$ ($\times 1.02$) |
| NOvA | $67.25^\circ$ | $71.22^\circ$ ($\times 1.06$, 1.13) | $71.13^\circ$ ($\times 1.06$) | $73.23^\circ$ ($\times 1.09$) | $69.50^\circ$ ($\times 1.03$) |
| T2K+NOvA | $43.17^\circ$ | $44.04^\circ$ ($\times 1.02$, 1.04) | $43.85^\circ$ ($\times 1.02$) | $44.64^\circ$ ($\times 1.03$) | $43.94^\circ$ ($\times 1.02$) |
| DUNE | $9.86^\circ$ | $10.26^\circ$ ($\times 1.04$, 1.11) | $10.28^\circ$ ($\times 1.04$) | $10.95^\circ$ ($\times 1.11$) | $10.50^\circ$ ($\times 1.07$) |
| DUNE+HK | $7.87^\circ$ | $8.10^\circ$ ($\times 1.03$, 1.07) | $8.12^\circ$ ($\times 1.03$) | $8.59^\circ$ ($\times 1.09$) | $8.33^\circ$ ($\times 1.06$) |

*Scope note:* These local Cramér–Rao bounds are evaluated around $\epsilon=0, \alpha_{21}=0$; global non-Gaussian multi-modal NSI/NU degeneracy valleys (e.g., $\lvert\epsilon_{e\mu}\rvert\approx 0.18$ above) produce larger non-local shifts than local Fisher inflation. Note also that §4.3's DUNE entry uses an idealized illustrative higher-RHC-rate benchmark (`~1500/700`) distinct from Theorem 5.2's `arXiv:2006.16043`-validated model (`1409/259` incl. wrong-sign).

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

Applying NuFIT 6.0's **approximate rate-only phenomenological model** (`eq:Nnu`/`eq:Nan`: $N_{\nu_e}\approx N_\nu[2s_{23}^2(1+2oA)-C'\sin\delta_{\mathrm{CP}}(1+oA)]$, $N_{\bar\nu_e}\approx N_{\bar\nu}[2s_{23}^2(1-2oA)+C'\sin\delta_{\mathrm{CP}}(1-oA)]$ with fixed representative $A=0.05$ T2K, $0.10$ NOvA, $C'=0.28$, $o=\mathrm{sgn}(\Delta m^2_{3\ell})$; no energy shape, fixed $\theta_{13}$ and $\Delta m^2$, and no systematics or correlations) with Poisson deviance $G^2$ to the 5 appearance samples in `tab:app24`:

Because $\delta_{\mathrm{CP}}$ enters **solely through $\sin\delta_{\mathrm{CP}}$**, every non-maximal solution ($\lvert\sin\delta_{\mathrm{CP}}\rvert<1$) has an exact twofold degeneracy $\delta_{\mathrm{CP}}\leftrightarrow -\pi-\delta_{\mathrm{CP}}\pmod{2\pi}$. Under CP conservation ($\sin\delta_{\mathrm{CP}}=0$, identical for $\delta_{\mathrm{CP}}=0^\circ$ and $180^\circ$), $\sin^2\theta_{23}$ is **explicitly refitted (profiled)**. Because the deviance differences are not calibrated by toy-MC / Feldman–Cousins for the fitted nuisance parameter $\sin^2\theta_{23}$ and parameter boundaries ($\sin\delta_{\mathrm{CP}}\in[-1,1]$ and the $\sin^2\theta_{23}$ box), we report raw $G^2$ and $\Delta G^2$ values only and **omit Gaussian $\sigma$ conversions** (and treat any $\chi^2_2$ tail strictly as uncalibrated):

- **NO (interior minima, identical on $[0.42, 0.60]$ and wide $[0.01, 0.99]$):** T2K prefers $\delta=-90.0^\circ$ ($s_{23}^2=0.5866$, $G^2=1.9220$, hitting $\sin\delta=-1$), whereas NOvA prefers $\delta\in\{+9.33^\circ, +170.67^\circ\}$ ($s_{23}^2=0.4908$, $G^2\approx 0$); joint fit gives **$G^2_{\min}=8.9152$** at $s_{23}^2=0.5214$ and **both equivalent phases $\delta_{\mathrm{bf}}\in\{-161.33^\circ,\, -18.67^\circ\}$** ($\sin\delta_{\mathrm{bf}}=-0.3201$), with rate-only $\Delta G^2_{\mathrm{PG}}=6.9932$. **Refitting $s_{23}^2$ under CP conservation** yields $G^2_{\mathrm{CPC}}=9.4281$ at $s_{23}^2=0.5520$, giving profiled **$\Delta G^2_{\mathrm{CP}}=0.5129$** (down from `1.0525` if $s_{23}^2$ were held fixed).
- **IO (boundary-sensitive):** T2K and NOvA both hit the $\sin\delta=-1$ boundary ($\delta=-90.0^\circ$). On $s_{23}^2\in[0.42, 0.60]$, T2K hits the upper bound $s_{23}^2=0.60$ ($G^2=4.4682$), NOvA gives $G^2=0.3144$ ($s_{23}^2=0.5210$), joint gives $G^2_{\min}=6.0462$ ($s_{23}^2=0.5801$, $\Delta G^2_{\mathrm{PG}}=1.2635$), and the CP-conserving refit hits $s_{23}^2=0.60$ ($G^2_{\mathrm{CPC}}=20.3448$, profiled **$\Delta G^2_{\mathrm{CP}}=14.2986$** vs `15.6357` unprofiled). On the wide range $s_{23}^2\in[0.01, 0.99]$, T2K moves to $s_{23}^2=0.6670$ ($G^2=3.8142$, $\Delta G^2_{\mathrm{PG}}=1.9175$) and the CP-conserving refit moves to $s_{23}^2=0.6732$ ($G^2_{\mathrm{CPC}}=18.2624$, profiled **$\Delta G^2_{\mathrm{CP}}=12.2163$**).
- **Appearance-only ordering preference:** $\Delta G^2(\mathrm{IO-NO}) = -2.8691$ (weakly favoring IO, qualitatively matching T2K+NOvA 2025 Bayes factor $1.3$ with reactor / $2.5$ without before adding atmospheric+JUNO data, which lift NO to $\Delta\chi^2_{\mathrm{IO-NO}} = 9.41$ in `arXiv:2601.09791`).

### 5.2 Public-Summary-Validated DUNE (`arXiv:2006.16043`), Hyper-K (`arXiv:2505.15019`), and JUNO Sensitivities

Using a binned Poisson Asimov model with decoupled per-channel signal and background normalization pulls (solved via exact analytic damped Newton) and profiled $(\sin^2\theta_{23}, \sin^2\theta_{13}, \Delta m^2_{31})$ across both octants and $\delta_{\mathrm{CP}}\in\{0,\pi\}$:
- **Hyper-K** is anchored directly to `arXiv:2505.15019` Table 2 (`10 yr = 27e21 POT`, `1:3` FHC:RHC, `3.2%` appearance norm sys, Table 1 `AsimovA2020` $\sin^2\theta_{23}=0.528$).
- **DUNE** is anchored directly to **`arXiv:2006.16043` Tables 6, 7, and 8** (`L = 1285 km`, $\rho=2.848\,\mathrm{g/cm^3}$, 50/50 FHC/RHC, $\sin^2\theta_{23}=0.580$, `2%` signal / `5%` bkg norm sys, including **right-sign + wrong-sign** components in both appearance and disappearance; smooth 2-parameter Gamma flux$\times\sigma\times$eff spectrum fitted to Table 6 NO/IO rates with **`0.75%` RMS relative error** across the 8 main appearance counts):

| DUNE `arXiv:2006.16043` Validation (`336 kt·MW·yr`) | Model | Published |
| :--- | :---: | :---: |
| Table 6 FHC $\nu_e$ (NO `0, -π/2` \| IO `0, -π/2`) | `1151.9, 1395.0 \| 531.8, 699.9` | `1155, 1395 \| 526, 707` |
| Table 6 RHC $\bar\nu_e$ (NO `0, -π/2` \| IO `0, -π/2`) | `233.0, 164.0 \| 494.9, 393.8` | `236, 164 \| 492, 396` |
| Table 6 NO `−π/2` total osc + bkg (FHC \| RHC) | `1409 (1395+14 WS) + 362 \| 259 (164+95 WS) + 216` | `1409 + 362 \| 259 + 216` |
| Table 7 IO $\nu_\mu$ / $\bar\nu_\mu$ / RHC WS ($\delta=0$) | `7354.7 / 2629.8 / 1616.3` | `7368 / 2633 / 1600` |
| Table 11: $3\sigma$ at $-\pi/2$ (`100 kt·MW·yr`, 3 yr) | **`3.08 σ`** | `3.0 σ` |
| Table 11: $3\sigma$ for 50% $\delta$ (`197 kt·MW·yr`, 5 yr) | **`49.0%`** | `50%` |
| Table 11: $5\sigma$ at $-\pi/2$ (`334 kt·MW·yr`, 7 yr) | **`5.02 σ`** | `5.0 σ` |
| Table 11: $5\sigma$ for 50% $\delta$ (`624` / `646 kt·MW·yr`, 10 yr) | **`42.3%` / `42.9%`** | `50%` |
| Table 11: $3\sigma$ for 75% $\delta$ (`936 kt·MW·yr`, 13 yr) | **`72.9%`** | `75%` |
| Table 11: $\sigma(\delta_{\mathrm{CP}})$ at `400 kt·MW·yr`, $\delta=0$ (Fisher) | **`10.10°`** | `10.0°` |
| Table 11: $\sigma(\delta_{\mathrm{CP}})$ at `806 kt·MW·yr`, $\delta=-\pi/2$ (Fisher vs toy throws) | **`8.93°`** | `20.0°` *(non-Gaussian throws)* |

*(The previous submission inflated DUNE's RHC appearance signal to `680` events vs `259` and omitted wrong-sign contamination, producing an erroneous `15.2σ` at `336 kt·MW·yr`. The revised model reproduces all Tables 6–7 rates to $\le 1\%$ and Table 11 CPV milestones to $\sim 0.1\text{–}0.2\sigma$ / $\le 7\%$ coverage. At $\delta=-\pi/2$, local linear Fisher underestimates the non-Gaussian toy-throw width `20.0°` because $\cos\delta = 0$ compresses the likelihood.)*

| Setup (true parameters) | $f_{3\sigma}$ (known MO) | $f_{5\sigma}$ (known MO) | $f_{3\sigma}$ (unk. MO) | $f_{5\sigma}$ (unk. MO) | $\sqrt{\Delta\chi^2}(-\pi/2)$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| HK 6 yr (`AsimovA2020`, 3.2% sys) | 0.742 | 0.525 | 0.535 | 0.263 | 7.68$\sigma$ |
| HK 10 yr (`AsimovA2020`, 3.2% sys) | 0.775 | 0.602 | 0.646 | 0.365 | 9.03$\sigma$ |
| DUNE 100 kt$\cdot$MW$\cdot$yr (`Tab. 8 NO`) | 0.252 | 0.000 | 0.252 | 0.000 | 3.08$\sigma$ |
| DUNE 336 kt$\cdot$MW$\cdot$yr (`Tab. 8 NO`) | 0.596 | 0.227 | 0.596 | 0.227 | 5.03$\sigma$ |
| DUNE 624 kt$\cdot$MW$\cdot$yr (`Tab. 8 NO`) | 0.683 | 0.423 | 0.683 | 0.423 | 6.37$\sigma$ |
| DUNE 336 + HK 10 yr (`Tab. 8 NO`) | 0.798 | 0.640 | 0.798 | 0.640 | 9.75$\sigma$ |
| DUNE 624 + HK 10 yr (`Tab. 8 NO`) | 0.810 | 0.667 | 0.810 | 0.667 | 10.51$\sigma$ |

*Calibration caveat:* Public-summary-calibrated binned Poisson Asimov surrogate with decoupled signal/background normalization pulls; omits full detector migration matrices, energy-scale/shape-correlated flux/xsec nuisance parameters, and atmospheric+beam joint fits (HK 6/10-yr known-MO values `74.2%/52.5%` and `77.5%/60.2%` match official `arXiv:2505.15019` `75%/55%` and `~80%/60%` closely).

**Updated JUNO solar-prior impact on local Fisher $\sigma(\delta_{\mathrm{CP}})$ at $\delta_{\mathrm{CP}}=-\pi/2$ (`Tab. 8 NO`, full nuisance marginalization over $\theta_{23},\theta_{13},\Delta m^2_{31},\theta_{12},\Delta m^2_{21}$ and per-channel signal/bkg pulls):**
- **DUNE 336 + HK 10 yr:** pre-JUNO NuFIT 6.0 `9.34°` $\to$ JUNO 59.1d (`2511.14593`) `9.32°` $\to$ JUNO+NuFIT 6.1 (`2601.09791`) `9.31°` $\to$ projected 6-yr sub-percent JUNO `9.30°` (`DUNE 336` alone: `13.68° -> 13.66° -> 13.66° -> 13.65°`).
- **DUNE 624 + HK 10 yr:** `7.94° -> 7.91° -> 7.90° -> 7.89°`.
(As above, solar priors strongly tighten $J_{\mathrm{CP}}^{\max}$ — `1.79x` reduction in $\theta_{12}$ share — while beam statistics/systematics dominate direct $\delta_{\mathrm{CP}}$ precision; local Fisher bounds at $\delta=-\pi/2$ are narrower than non-Gaussian toy throws.)

---

## Primary-Source Printed-PDF Audit & Caught Discrepancies

`data/literature_audit.json` cleanly separates **`23/23` `checked_by_calculation`** entries (all `passed` fields dynamically computed from numeric residuals $\le$ tolerances; zero hardcoded booleans, now including `C21`/`C22` validating DUNE `arXiv:2006.16043` Table 6 rates and Table 11 milestone) from **`8` `manual_reading_only`** entries. Key printed-PDF discrepancies caught:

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
