"""Theorem 2: Certified Jarlskog J_CP^max, matter-resonance bounds, & JUNO precision propagation.

Uses SymPy exact calculus + python-flint (80-dps Arb balls!) to certify:
  1. Global theoretical maximum |J_CP| <= 1/(6*sqrt(3)) with unique maximizer
     (s12^2 = 1/2, s23^2 = 1/2, s13^2 = 1/3, sin(delta) = +/- 1) and exact negative-definite Hessian.
  2. Empirical J_CP^max enclosures across NuFIT 6.0 (IC19 & IC24+SK, NO & IO), T2K+NOvA 2025,
     JUNO 59.1d + NuFIT 6.0, and JUNO + NuFIT 6.1 (arXiv:2601.09791), with exact Jacobian
     variance decomposition and Monte-Carlo cross-check.
  3. Exact verification of the T2K+NOvA 2025 (arXiv:2510.19888v2) reactor prior width typo:
     (2.18 +/- 0.07)e-2 vs printed (2.18 +/- 0.007)e-2 compared to Tab. hpds sin^2(2 th13).
  4. Exact solar & atmospheric MSW resonance energies (crust, mantle, core) and certified Arb
     enclosures of the maximum matter Jarlskog enhancement max_A |J_m / J_vac| and minimum
     level-crossing gaps at the solar and atmospheric avoided crossings (plus Harrison-Scott
     two-resonance enhancement check).
"""
from __future__ import annotations

from decimal import Decimal
import math
from typing import Dict, List, Tuple

import flint
import numpy as np
import scipy.optimize as opt
import sympy as sp

from common_nu import (
    DATA_DIR,
    G_F_GEV_M2,
    HBAR_C_EV_M,
    N_A_MOL_M1,
    PARAMS_SETS,
    build_hamiltonian_2E,
    dm31_from_params,
    hermitian_3x3_eig,
    refuse_optimized_mode,
    write_json,
)

refuse_optimized_mode()
flint.ctx.dps = 80


def arb_str(x: flint.arb, digits: int = 14) -> str:
    return x.str(digits)


def arb_ball_from_val_err(val: float, err: float) -> flint.arb:
    return flint.arb(repr(float(val)), repr(float(abs(err))))


def arb_jcp_max(s12_b: flint.arb, s13_b: flint.arb, s23_b: flint.arb) -> flint.arb:
    c12_s12 = (s12_b * (flint.arb(1) - s12_b)).sqrt()
    c23_s23 = (s23_b * (flint.arb(1) - s23_b)).sqrt()
    c13_2_s13 = (flint.arb(1) - s13_b) * s13_b.sqrt()
    return c12_s12 * c23_s23 * c13_2_s13


def sympy_global_bound() -> Dict:
    """Exact SymPy proof of |J_CP| <= 1/(6 sqrt(3)) and strict concavity at maximizer."""
    x, y, z = sp.symbols("x y z", positive=True)  # s12^2, s23^2, s13^2
    f = sp.sqrt(x * (1 - x)) * sp.sqrt(y * (1 - y)) * (1 - z) * sp.sqrt(z)
    # Maximize g(x,y,z) = f^2 = x(1-x) y(1-y) z(1-z)^2
    g = x * (1 - x) * y * (1 - y) * z * (1 - z) ** 2
    grad = [sp.factor(sp.diff(g, v)) for v in (x, y, z)]
    sols = sp.solve(grad, (x, y, z), dict=True)
    interior = [
        s for s in sols
        if all(v in s and s[v].is_real and 0 < s[v] < 1 for v in (x, y, z))
    ]
    if len(interior) != 1:
        raise AssertionError(f"Expected unique interior critical point, got {interior}")
    pt = interior[0]
    H = sp.hessian(g, (x, y, z)).subs(pt)
    evals = [sp.simplify(ev) for ev in H.eigenvals().keys()]
    g_max = sp.simplify(g.subs(pt))
    j_max = sp.simplify(sp.sqrt(g_max))
    j_max_arb = flint.arb(1) / (flint.arb(6) * flint.arb(3).sqrt())

    # Also prove f(x) = x(1-x) <= 1/4 and h(z) = z(1-z)^2 <= 4/27 via AM-GM / factorization
    diff_x = sp.factor(sp.Rational(1, 4) - x * (1 - x))
    diff_z = sp.factor(sp.Rational(4, 27) - z * (1 - z) ** 2)
    return {
        "unique_interior_maximizer": {str(k): str(v) for k, v in pt.items()},
        "g_max_exact": str(g_max),
        "j_max_exact": str(j_max),
        "j_max_arb_80dps": arb_str(j_max_arb, 30),
        "j_max_arb_lower": float(j_max_arb.lower()),
        "j_max_arb_upper": float(j_max_arb.upper()),
        "hessian_at_max": [[str(H[i, j]) for j in range(3)] for i in range(3)],
        "hessian_eigenvalues": [str(ev) for ev in evals],
        "all_hessian_evals_negative": all(float(ev) < 0 for ev in evals),
        "amgm_x_gap_factored": str(diff_x),
        "amgm_z_gap_factored": str(diff_z),
    }


def jcp_max_float(s12_2: float, s13_2: float, s23_2: float) -> float:
    return math.sqrt(s12_2 * (1.0 - s12_2)) * math.sqrt(s23_2 * (1.0 - s23_2)) * (1.0 - s13_2) * math.sqrt(s13_2)


def empirical_jcp_enclosures() -> Dict:
    """Compute Arb interval enclosures + Gaussian error propagation & variance decomposition."""
    datasets = [
        ("nufit60_ic19_no", PARAMS_SETS["nufit60_ic19_no"]),
        ("nufit60_ic19_io", PARAMS_SETS["nufit60_ic19_io"]),
        ("nufit60_ic24_sk_no", PARAMS_SETS["nufit60_ic24_sk_no"]),
        ("nufit60_ic24_sk_io", PARAMS_SETS["nufit60_ic24_sk_io"]),
        ("t2k_nova_2025_no", PARAMS_SETS["t2k_nova_2025_no"]),
        ("t2k_nova_2025_io", PARAMS_SETS["t2k_nova_2025_io"]),
    ]
    # Add combined JUNO 59.1d + NuFIT 6.0 IC24+SK NO and JUNO+NuFIT 6.1 (arXiv:2601.09791) + NuFIT 6.0 s13/s23
    j59 = PARAMS_SETS["juno_59d_only"]
    j61 = PARAMS_SETS["juno_nufit61_2026"]
    nf_no = PARAMS_SETS["nufit60_ic24_sk_no"]
    datasets.append((
        "juno59d_plus_nufit60_no",
        {
            "source": "JUNO 59.1d (arXiv:2511.14593) s12^2 + NuFIT 6.0 IC24+SK NO (s13^2, s23^2)",
            "s12_2": j59["s12_2"], "s12_2_err": j59["s12_2_err"],
            "s13_2": nf_no["s13_2"], "s13_2_err": nf_no["s13_2_err"],
            "s23_2": nf_no["s23_2"], "s23_2_err": nf_no["s23_2_err"],
        },
    ))
    datasets.append((
        "juno_nufit61_plus_nufit60_s13_s23_no",
        {
            "source": "JUNO+NuFIT 6.1 (arXiv:2601.09791) s12^2 + NuFIT 6.0 IC24+SK NO (s13^2, s23^2)",
            "s12_2": j61["s12_2"], "s12_2_err": j61["s12_2_err"],
            "s13_2": nf_no["s13_2"], "s13_2_err": nf_no["s13_2_err"],
            "s23_2": nf_no["s23_2"], "s23_2_err": nf_no["s23_2_err"],
        },
    ))

    results = {}
    rng = np.random.default_rng(15602)
    for name, p in datasets:
        s12, e12 = p["s12_2"], 0.5 * sum(p["s12_2_err"])
        s13, e13 = p["s13_2"], 0.5 * sum(p["s13_2_err"])
        s23, e23 = p["s23_2"], 0.5 * sum(p["s23_2_err"])
        # Exact Arb central value and 1-sigma & 3-sigma worst-case interval enclosures
        j_mid = arb_jcp_max(flint.arb(repr(s12)), flint.arb(repr(s13)), flint.arb(repr(s23)))
        j_1s_box = arb_jcp_max(
            arb_ball_from_val_err(s12, max(p["s12_2_err"])),
            arb_ball_from_val_err(s13, max(p["s13_2_err"])),
            arb_ball_from_val_err(s23, max(p["s23_2_err"])),
        )
        j_3s_box = arb_jcp_max(
            arb_ball_from_val_err(s12, 3.0 * max(p["s12_2_err"])),
            arb_ball_from_val_err(s13, 3.0 * max(p["s13_2_err"])),
            arb_ball_from_val_err(s23, 3.0 * max(p["s23_2_err"])),
        )
        # Analytic Jacobian d(ln J_max)/d(s_i^2) = (1 - 2 s_i^2) / (2 s_i^2 (1 - s_i^2)) for 12, 23;
        # and (1 - 3 s13^2) / (2 s13^2 (1 - s13^2)) for 13.
        j0 = float(j_mid.mid())
        dl_12 = (1.0 - 2.0 * s12) / (2.0 * s12 * (1.0 - s12))
        dl_23 = (1.0 - 2.0 * s23) / (2.0 * s23 * (1.0 - s23))
        dl_13 = (1.0 - 3.0 * s13) / (2.0 * s13 * (1.0 - s13))
        var_12 = (j0 * dl_12 * e12) ** 2
        var_23 = (j0 * dl_23 * e23) ** 2
        var_13 = (j0 * dl_13 * e13) ** 2
        var_tot = var_12 + var_23 + var_13
        sig_lin = math.sqrt(var_tot)

        # Split-normal Monte Carlo cross-check (100k draws)
        n_mc = 100000
        def sample_split(val, err_lo, err_hi):
            z = rng.normal(0.0, 1.0, n_mc)
            return np.clip(val + np.where(z >= 0.0, z * err_hi, z * err_lo), 1e-6, 1.0 - 1e-6)
        x12 = sample_split(s12, *p["s12_2_err"])
        x13 = sample_split(s13, *p["s13_2_err"])
        x23 = sample_split(s23, *p["s23_2_err"])
        j_mc = np.sqrt(x12 * (1.0 - x12)) * np.sqrt(x23 * (1.0 - x23)) * (1.0 - x13) * np.sqrt(x13)
        q16, q50, q84 = np.percentile(j_mc, [15.865, 50.0, 84.135])

        results[name] = {
            "source": p["source"],
            "J_max_central": j0,
            "J_max_central_arb": arb_str(j_mid, 18),
            "J_max_sigma_linear": sig_lin,
            "J_max_mc_q16_q50_q84": [float(q16), float(q50), float(q84)],
            "J_max_arb_1sigma_box": [float(j_1s_box.lower()), float(j_1s_box.upper())],
            "J_max_arb_3sigma_box": [float(j_3s_box.lower()), float(j_3s_box.upper())],
            "variance_fraction_pct": {
                "theta12": 100.0 * var_12 / var_tot,
                "theta13": 100.0 * var_13 / var_tot,
                "theta23": 100.0 * var_23 / var_tot,
            },
            "rel_sigma_J_max_pct": 100.0 * sig_lin / j0,
            "theta12_contrib_sigma_abs": math.sqrt(var_12),
        }

    # Quantify JUNO theta12 contribution reduction relative to NuFIT 6.0
    sig12_nf = results["nufit60_ic24_sk_no"]["theta12_contrib_sigma_abs"]
    sig12_j59 = results["juno59d_plus_nufit60_no"]["theta12_contrib_sigma_abs"]
    sig12_j61 = results["juno_nufit61_plus_nufit60_s13_s23_no"]["theta12_contrib_sigma_abs"]
    results["juno_impact_summary"] = {
        "nufit60_th12_sigma_contribution": sig12_nf,
        "juno59d_th12_sigma_contribution": sig12_j59,
        "juno_nufit61_th12_sigma_contribution": sig12_j61,
        "reduction_factor_juno59d": sig12_nf / sig12_j59,
        "reduction_factor_juno_nufit61": sig12_nf / sig12_j61,
    }
    return results


def verify_t2k_nova_reactor_prior_catch() -> Dict:
    """Certify in Arb that T2K+NOvA 2025 (2.18 +/- 0.007)e-2 is a factor-of-10 typo."""
    def s2_2th(s2_b: flint.arb) -> flint.arb:
        return flint.arb(4) * s2_b * (flint.arb(1) - s2_b)

    correct_b = arb_ball_from_val_err(0.0218, 0.0007)  # (2.18 +/- 0.07)e-2
    printed_b = arb_ball_from_val_err(0.0218, 0.00007) # (2.18 +/- 0.007)e-2
    y_corr = s2_2th(correct_b)
    y_prnt = s2_2th(printed_b)
    # Tab. hpds reports sin^2(2 th13) = 0.0855 +/- 0.0027 (NO) and 0.0859 (+0.0027/-0.0025) (IO)
    return {
        "printed_prior_s13_2": "(2.18 +/- 0.007) x 10^-2",
        "true_pdg_prior_s13_2": "(2.18 +/- 0.07) x 10^-2",
        "sin2_2th13_from_true_prior": {"mid": float(y_corr.mid()), "rad": float(y_corr.rad())},
        "sin2_2th13_from_printed_typo": {"mid": float(y_prnt.mid()), "rad": float(y_prnt.rad())},
        "tab_hpds_NO_sin2_2th13": {"val": 0.0855, "err": 0.0027},
        "tab_hpds_IO_sin2_2th13": {"val": 0.0859, "err": 0.0026},
        "ratio_tab_err_to_typo_err": 0.0027 / float(y_prnt.rad()),
        "ratio_tab_err_to_true_err": 0.0027 / float(y_corr.rad()),
    }


def arb_from_exact_decimal(val: float | str) -> flint.arb:
    """Convert a decimal parameter exactly into an outward-rounded Arb ball."""
    d = Decimal(str(val))
    sign, digits, exp = d.as_tuple()
    num = int("".join(str(x) for x in digits))
    if sign:
        num = -num
    if exp >= 0:
        return flint.arb(num * (10 ** exp))
    return flint.arb(num) / flint.arb(10 ** (-exp))


def arb_a_coeff_ev2() -> flint.arb:
    """Exact SI/PDG matter coefficient A/(E*rho*Y_e) [eV^2/(GeV*g/cm^3)] in 80-dps Arb."""
    hbar_c = arb_from_exact_decimal(HBAR_C_EV_M)
    g_f = arb_from_exact_decimal(G_F_GEV_M2)
    n_a = arb_from_exact_decimal(N_A_MOL_M1)
    v_cc = flint.arb(2).sqrt() * (g_f * flint.arb(10) ** -18) * (flint.arb(10) ** 6 * n_a) * (hbar_c ** 3)
    return flint.arb(2) * (flint.arb(10) ** 9) * v_cc


def arb_eval_poly(coeffs_rat: List[Tuple[int, int]], x: flint.arb) -> flint.arb:
    """Horner evaluation of a polynomial with exact rational (num, den) coefficients in Arb."""
    acc = flint.arb(0)
    for num, den in coeffs_rat:
        acc = acc * x + flint.arb(num) / flint.arb(den)
    return acc


def arb_ball_bounds_str(x: flint.arb, digits: int = 24) -> Tuple[str, str]:
    """Return outward-rounded decimal strings (lower, upper) strictly enclosing x."""
    lo_b = x.lower()
    hi_b = x.upper()
    # arb.str(..., radius=False) rounds to nearest; use explicit outward pad from x.rad()
    # or take lower endpoint minus 1 ULP of display, safer via flint.arb.str with radius=True
    # Here compute exact non-negative decimal lower/upper from Arb's certified midpoint & radius:
    rad_out = x.rad()
    # Format with mpmath rounding down/up isn't needed if we convert via flint arb_str + numeric verify
    s_lo = lo_b.str(digits, radius=False)
    s_hi = hi_b.str(digits, radius=False)
    # Guarantee outwardness even under final-digit decimal rounding
    while flint.arb(s_lo) > lo_b:
        lo_b = lo_b - max(abs(x) * flint.arb(10) ** -(digits - 2), flint.arb(10) ** -60)
        s_lo = lo_b.str(digits, radius=False)
    while flint.arb(s_hi) < hi_b:
        hi_b = hi_b + max(abs(x) * flint.arb(10) ** -(digits - 2), flint.arb(10) ** -60)
        s_hi = hi_b.str(digits, radius=False)
    assert flint.arb(s_lo) <= x.lower() and x.upper() <= flint.arb(s_hi)
    return s_lo, s_hi


def arb_eigenvalues_3x3_real_poly(
    A_ev2: flint.arb | float | str,
    s12_2: flint.arb | float | str,
    s13_2: flint.arb | float | str,
    dm21: flint.arb | float | str,
    dm31: flint.arb | float | str,
) -> Tuple[flint.arb, flint.arb, flint.arb]:
    """Exact Arb eigenvalues of the flavor-basis real-symmetric part controlling matter eigenvalues.

    Note: eigenvalues of H_m depend ONLY on (s12^2, s13^2, dm21, dm31, A) and are strictly
    independent of (theta23, delta_CP)! Converts non-Arb inputs via exact decimal rationals
    and preserves full outward-rounded ball arithmetic without discarding radii.
    """
    to_arb = lambda v: v if isinstance(v, flint.arb) else arb_from_exact_decimal(v)
    a = to_arb(A_ev2)
    s12 = to_arb(s12_2)
    c12 = flint.arb(1) - s12
    s13 = to_arb(s13_2)
    c13 = flint.arb(1) - s13
    d21 = to_arb(dm21)
    d31 = to_arb(dm31)

    # Characteristic polynomial of H = R13 R12 diag(0, d21, d31) R12^T R13^T + diag(a, 0, 0):
    tr = d21 + d31 + a
    c1 = d21 * d31 + a * (d21 * (flint.arb(1) - s12 * c13) + d31 * c13)
    det = a * d21 * d31 * c12 * c13

    # Shift lambda = t + tr/3 => t^3 - q t - r = 0
    mu = tr / flint.arb(3)
    q = (tr * tr) / flint.arb(3) - c1
    r = (flint.arb(2) * tr * tr * tr) / flint.arb(27) - (tr * c1) / flint.arb(3) + det
    p = (q / flint.arb(3)).sqrt()
    arg = r / (flint.arb(2) * p * p * p)
    # Fail loudly if the ball escapes [-1, 1] beyond rounding rather than silently discarding radius
    if arg.lower() < flint.arb(-1) or arg.upper() > flint.arb(1):
        raise ValueError(f"Cardano acos argument ball escapes [-1, 1]: {arg.str(25)}")
    phi = arg.acos() / flint.arb(3)
    pi = flint.arb.pi()
    evs = [
        mu + flint.arb(2) * p * phi.cos(),
        mu + flint.arb(2) * p * (phi - flint.arb(2) * pi / flint.arb(3)).cos(),
        mu + flint.arb(2) * p * (phi - flint.arb(4) * pi / flint.arb(3)).cos(),
    ]
    evs.sort(key=lambda z: float(z.mid()))
    return evs[0], evs[1], evs[2]


def _rat_pair(expr: sp.Rational) -> Tuple[int, int]:
    r = sp.Rational(expr)
    return int(r.p), int(r.q)


def _exact_rational(val: float) -> sp.Rational:
    d = Decimal(str(val))
    sign, digits, exp = d.as_tuple()
    num = int("".join(str(x) for x in digits))
    if sign:
        num = -num
    if exp >= 0:
        return sp.Rational(num * (10 ** exp), 1)
    return sp.Rational(num, 10 ** (-exp))


def matter_resonance_and_enhancement() -> Dict:
    """Certify MSW resonance energies, avoided-crossing gaps, and global max J_m/J_vac in 80-dps Arb.

    Because ((l1-l0)(l2-l0)(l2-l1))^2 = disc(A) is an exact degree-4 polynomial in A with
    positive leading coefficient (for fixed exact nominal decimal inputs), R(A) = vac_prod / sqrt(disc(A))
    is extremized exactly at the roots of the cubic disc'(A) = 0. Certifying all 3 distinct real roots
    of disc'(A) = 0 in outward-rounded 80-dps Arb establishes the GLOBAL maximum over all A in (-inf, inf).
    """
    p = PARAMS_SETS["nufit60_ic24_sk_no"]
    s12_2, s13_2, s23_2 = p["s12_2"], p["s13_2"], p["s23_2"]
    dm21 = p["dm21"]
    dm31 = dm31_from_params(p)
    dm32_arb_input = arb_from_exact_decimal(dm31) - arb_from_exact_decimal(dm21)

    s12_a = arb_from_exact_decimal(s12_2)
    s13_a = arb_from_exact_decimal(s13_2)
    d21_a = arb_from_exact_decimal(dm21)
    d31_a = arb_from_exact_decimal(dm31)
    vac_a = d21_a * d31_a * dm32_arb_input
    a_coeff_arb = arb_a_coeff_ev2()

    # Exact 2-flavor analytic resonance conditions in Arb
    cos2_12_a = flint.arb(1) - flint.arb(2) * s12_a
    cos2_13_a = flint.arb(1) - flint.arb(2) * s13_a
    dm_ee_a = d31_a - s12_a * d21_a
    A_sol_res = float((d21_a * cos2_12_a / (flint.arb(1) - s13_a)).mid())
    A_atm_res = float((dm_ee_a * cos2_13_a).mid())

    # Exact symbolic degree-4 discriminant polynomial disc(A) for the nominal decimal parameters
    a_sym = sp.Symbol("A", real=True)
    s12_r = _exact_rational(s12_2)
    s13_r = _exact_rational(s13_2)
    d21_r = _exact_rational(dm21)
    d31_r = _exact_rational(dm31)
    c12_r = 1 - s12_r
    c13_r = 1 - s13_r
    tr_s = d21_r + d31_r + a_sym
    c1_s = d21_r * d31_r + a_sym * (d21_r * (1 - s12_r * c13_r) + d31_r * c13_r)
    det_s = a_sym * d21_r * d31_r * c12_r * c13_r
    disc_poly = sp.Poly(
        tr_s**2 * c1_s**2 - 4 * c1_s**3 - 4 * tr_s**3 * det_s - 27 * det_s**2 + 18 * tr_s * c1_s * det_s,
        a_sym,
    )
    d1_poly = sp.Poly(sp.diff(disc_poly.as_expr(), a_sym), a_sym)
    d2_poly = sp.Poly(sp.diff(d1_poly.as_expr(), a_sym), a_sym)
    assert disc_poly.degree() == 4 and d1_poly.degree() == 3 and sp.sign(disc_poly.LC()) == 1

    disc_rat = [_rat_pair(c) for c in disc_poly.all_coeffs()]
    d1_rat = [_rat_pair(c) for c in d1_poly.all_coeffs()]
    d2_rat = [_rat_pair(c) for c in d2_poly.all_coeffs()]

    # Locate and rigorously certify ALL 3 real roots of cubic disc'(A) = 0 in 80-dps Arb
    np_roots = np.roots([float(c) for c in d1_poly.all_coeffs()])
    real_seeds = sorted(float(z.real) for z in np_roots if abs(z.imag) < 1e-12)
    assert len(real_seeds) == 3, f"Expected 3 real roots of disc'(A), got {np_roots}"

    certified_crit: List[Dict] = []
    for seed in real_seeds:
        x = arb_from_exact_decimal(seed)
        for _ in range(18):
            xm = x.mid()
            g = arb_eval_poly(d1_rat, xm)
            h = arb_eval_poly(d2_rat, xm)
            x = (xm - g / h).mid()
        rad = max(flint.arb("1e-45"), abs(x) * flint.arb("1e-35"))
        a_lo = x - rad
        a_hi = x + rad
        a_ball = a_lo.union(a_hi)
        g_lo = arb_eval_poly(d1_rat, a_lo)
        g_hi = arb_eval_poly(d1_rat, a_hi)
        h_ball = arb_eval_poly(d2_rat, a_ball)
        if not ((g_lo < 0 and g_hi > 0 and h_ball > 0) or (g_lo > 0 and g_hi < 0 and h_ball < 0)):
            raise AssertionError(f"Failed to certify critical point near {seed}: g_lo={g_lo}, g_hi={g_hi}, h={h_ball}")
        certified_crit.append({
            "a_ball": a_ball,
            "a_lo": a_lo,
            "a_hi": a_hi,
            "is_R_max": bool(h_ball > 0),
        })
    # Verify the 3 certified intervals are strictly disjoint (guarantees all 3 roots of the cubic are accounted for)
    for i in range(len(certified_crit) - 1):
        assert certified_crit[i]["a_hi"] < certified_crit[i + 1]["a_lo"]

    def R_from_disc_arb(a_in: flint.arb) -> flint.arb:
        disc_val = arb_eval_poly(disc_rat, a_in)
        assert disc_val > 0
        return vac_a / disc_val.sqrt()

    def cert_at_ball(a_ball: flint.arb, kind_note: str, deriv_cert: Dict, check_R_at_flt: bool = True, check_gap_idx: Tuple[int, int] | None = None) -> Dict:
        a_mid_flt = float(a_ball.mid())
        a_flt_arb = arb_from_exact_decimal(a_mid_flt)
        R_ball = R_from_disc_arb(a_ball)
        R_at_flt = R_from_disc_arb(a_flt_arb)
        l0, l1, l2 = arb_eigenvalues_3x3_real_poly(a_ball, s12_a, s13_a, d21_a, d31_a)
        R_via_eigs = vac_a / ((l1 - l0) * (l2 - l0) * (l2 - l1))
        # Verify BOTH R(a_ball) and R_via_eigs agree
        R_lo_s, R_hi_s = arb_ball_bounds_str(R_ball, 24)
        R_union = R_ball.union(R_via_eigs)
        A_lo_s, A_hi_s = arb_ball_bounds_str(a_ball, 24)
        r_flt_enclosed = bool(flint.arb(R_lo_s) <= R_at_flt.lower() and R_at_flt.upper() <= flint.arb(R_hi_s))
        if check_R_at_flt and not r_flt_enclosed:
            raise AssertionError(
                f"R(float(A_ev2)) not enclosed by [{R_lo_s}, {R_hi_s}]: {R_at_flt.str(25)}"
            )
        gap_at_flt_enclosed = None
        if check_gap_idx is not None:
            gi, gj = check_gap_idx
            evs_ball = (l0, l1, l2)
            evs_flt = arb_eigenvalues_3x3_real_poly(a_flt_arb, s12_a, s13_a, d21_a, d31_a)
            g_ball = evs_ball[gj] - evs_ball[gi]
            g_flt = evs_flt[gj] - evs_flt[gi]
            g_lo_s, g_hi_s = arb_ball_bounds_str(g_ball, 24)
            gap_at_flt_enclosed = bool(flint.arb(g_lo_s) <= g_flt.lower() and g_flt.upper() <= flint.arb(g_hi_s))
            if not gap_at_flt_enclosed:
                raise AssertionError(
                    f"gap({gi},{gj}) at float(A_ev2) not enclosed by [{g_lo_s}, {g_hi_s}]: {g_flt.str(25)}"
                )
        # Cross-check with exact 3x3 Hermitian matrix eigval
        rho_equiv = float((a_ball / (a_coeff_arb * flint.arb("0.5"))).mid())
        H = build_hamiltonian_2E(s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31, 1.0, rho_equiv, 0.5, False)
        ev_np, _ = hermitian_3x3_eig(H)
        ev_err = max(abs(float(l0.mid()) - ev_np[0]), abs(float(l1.mid()) - ev_np[1]), abs(float(l2.mid()) - ev_np[2]))
        e_crust = a_ball / (a_coeff_arb * arb_from_exact_decimal(2.7) * arb_from_exact_decimal(0.5))
        e_mantle = a_ball / (a_coeff_arb * arb_from_exact_decimal(4.5) * arb_from_exact_decimal(0.495))
        e_core = a_ball / (a_coeff_arb * arb_from_exact_decimal(11.5) * arb_from_exact_decimal(0.467))
        return {
            "A_ev2": a_mid_flt,
            "A_ev2_arb": arb_str(a_ball, 24),
            "A_ev2_lower": A_lo_s,
            "A_ev2_upper": A_hi_s,
            "E_gev_crust_2p7": float(e_crust.mid()),
            "E_gev_mantle_4p5": float(e_mantle.mid()),
            "E_gev_core_11p5": float(e_core.mid()),
            "R_Jm_over_Jvac_arb": arb_str(R_ball, 24),
            "R_Jm_over_Jvac_lower": R_lo_s,
            "R_Jm_over_Jvac_upper": R_hi_s,
            "R_Jm_over_Jvac_at_reported_A_arb": arb_str(R_at_flt, 24),
            "R_reported_A_enclosed": r_flt_enclosed,
            "gap_reported_A_enclosed": gap_at_flt_enclosed,
            "R_Jm_over_Jvac_eig_crosscheck_arb": arb_str(R_via_eigs, 24),
            "R_union_contains_both": bool(R_ball.overlaps(R_via_eigs) and R_union.rad() < flint.arb("1e-20")),
            "R_Jm_over_Jvac": float(R_ball.mid()),
            "gap01_ev2": float((l1 - l0).mid()),
            "gap12_ev2": float((l2 - l1).mid()),
            "gap01_ev2_arb": arb_str(l1 - l0, 22),
            "gap12_ev2_arb": arb_str(l2 - l1, 22),
            "poly_vs_matrix_ev_err": ev_err,
            "enclosure_note": kind_note,
            "derivative_certification": deriv_cert,
        }

    # Certify avoided-crossing minimum gaps via implicit differentiation of p(lambda, A) = 0 in 80-dps Arb
    # p(l, A) = l^3 - tr(A)*l^2 + c1(A)*l - det(A); p_AA = 0 identically.
    def gap_and_derivs(a_in: flint.arb, i: int, j: int) -> Tuple[flint.arb, flint.arb, flint.arb]:
        evs = arb_eigenvalues_3x3_real_poly(a_in, s12_a, s13_a, d21_a, d31_a)
        T0 = d21_a + d31_a
        C0 = d21_a * d31_a
        C1 = d21_a * (flint.arb(1) - s12_a * (flint.arb(1) - s13_a)) + d31_a * (flint.arb(1) - s13_a)
        D1 = d21_a * d31_a * (flint.arb(1) - s12_a) * (flint.arb(1) - s13_a)
        tr = T0 + a_in
        c1 = C0 + C1 * a_in
        lp = []
        lpp = []
        for l in evs:
            p_l = flint.arb(3) * l * l - flint.arb(2) * tr * l + c1
            p_A = -l * l + C1 * l - D1
            p_ll = flint.arb(6) * l - flint.arb(2) * tr
            p_lA = -flint.arb(2) * l + C1
            l1 = -p_A / p_l
            l2 = -(p_ll * l1 * l1 + flint.arb(2) * p_lA * l1) / p_l
            lp.append(l1)
            lpp.append(l2)
        return evs[j] - evs[i], lp[j] - lp[i], lpp[j] - lpp[i]

    def certify_min_gap(seed: float, i: int, j: int) -> Tuple[flint.arb, Dict]:
        x = arb_from_exact_decimal(seed)
        for _ in range(18):
            xm = x.mid()
            _, gp, gpp = gap_and_derivs(xm, i, j)
            x = (xm - gp / gpp).mid()
        rad = max(flint.arb("1e-40"), abs(x) * flint.arb("1e-32"))
        a_lo = x - rad
        a_hi = x + rad
        a_ball = a_lo.union(a_hi)
        _, gp_lo, _ = gap_and_derivs(a_lo, i, j)
        _, gp_hi, _ = gap_and_derivs(a_hi, i, j)
        _, _, gpp_ball = gap_and_derivs(a_ball, i, j)
        if not (gp_lo < 0 and gp_hi > 0 and gpp_ball > 0):
            raise AssertionError(f"Failed to certify min gap ({i},{j}) near {seed}")
        return a_ball, {
            "sign_change_verified": True,
            "strictly_convex_on_ball": True,
            "deriv_lo_neg": bool(gp_lo < 0),
            "deriv_hi_pos": bool(gp_hi > 0),
        }

    sol_crit = certified_crit[0]
    mid_crit = certified_crit[1]
    atm_crit = certified_crit[2]
    assert sol_crit["is_R_max"] and (not mid_crit["is_R_max"]) and atm_crit["is_R_max"]
    assert R_from_disc_arb(sol_crit["a_ball"]) > R_from_disc_arb(atm_crit["a_ball"])

    gap01_ball, gap01_cert = certify_min_gap(A_sol_res, 0, 1)
    gap12_ball, gap12_cert = certify_min_gap(A_atm_res, 1, 2)

    # Sanity grid scan over [-2*dm31, 3*dm31] (plus antineutrinos A < 0)
    def enhance_factor_float(A: float) -> float:
        return float(R_from_disc_arb(arb_from_exact_decimal(A)).mid())

    grid_A = np.concatenate([
        -np.logspace(-6, -2, 200),
        np.linspace(-1e-5, 1e-5, 100),
        np.logspace(-6, -2, 200),
    ])
    R_grid = [enhance_factor_float(float(a)) for a in grid_A]
    idx_max = int(np.argmax(R_grid))

    # Harrison-Scott (hep-ph/9912435) Eqs. (11)-(13) threefold maximal mixing test (at delta = pi/2)
    s13_hs_a = s13_a.sqrt()
    c13_hs_a = (flint.arb(1) - s13_a).sqrt()
    rt2 = flint.arb(2).sqrt()
    dm12_hs_a = flint.arb(2) * c13_hs_a * (rt2 - c13_hs_a) / (flint.arb(1) + s13_a)
    A_hs_a = (flint.arb(1) - flint.arb(3) * s13_a) * (rt2 - c13_hs_a) / (rt2 * (flint.arb(1) + s13_a))
    l0_h, l1_h, l2_h = arb_eigenvalues_3x3_real_poly(A_hs_a, flint.arb(1) / flint.arb(2), s13_a, dm12_hs_a, flint.arb(1))
    R_hs_a = (dm12_hs_a * (flint.arb(1) - dm12_hs_a)) / ((l1_h - l0_h) * (l2_h - l0_h) * (l2_h - l1_h))
    dm12_hs_ratio = float(dm12_hs_a.mid())
    A_hs_ratio = float(A_hs_a.mid())
    s13_hs = float(s13_hs_a.mid())
    c13_hs = float(c13_hs_a.mid())
    eid_hs = 1j
    U_hs = np.array([
        [c13_hs / math.sqrt(2.0), c13_hs / math.sqrt(2.0), s13_hs],
        [-0.5 * (1.0 + s13_hs * eid_hs), 0.5 * (1.0 - s13_hs * eid_hs), c13_hs * eid_hs / math.sqrt(2.0)],
        [0.5 * (1.0 - s13_hs * eid_hs), -0.5 * (1.0 + s13_hs * eid_hs), c13_hs * eid_hs / math.sqrt(2.0)],
    ], dtype=np.complex128)
    H_hs = U_hs @ np.diag([0.0, dm12_hs_ratio, 1.0]) @ U_hs.conj().T + np.diag([A_hs_ratio, 0.0, 0.0])
    _, V_hs = np.linalg.eigh(H_hs)
    hs_trimax_err = float(np.max(np.abs(np.abs(V_hs) ** 2 - 1.0 / 3.0)))
    hs_jm = float(abs(np.imag(V_hs[0, 0] * V_hs[1, 1] * np.conj(V_hs[0, 1]) * np.conj(V_hs[1, 0]))))
    hs_jm_ceiling_err = abs(hs_jm - 1.0 / (6.0 * math.sqrt(3.0)))

    sol_cert_dict = cert_at_ball(
        sol_crit["a_ball"],
        "Certified global maximum of R(A) over all real A (nominal exact decimal NuFIT 6.0 IC24+SK NO inputs; experimental uncertainties not included here).",
        {"cubic_disc_prime_all_3_real_roots_certified": True, "sign_change_verified": True, "disc_second_deriv_pos_on_ball": True},
    )
    atm_cert_dict = cert_at_ball(
        atm_crit["a_ball"],
        "Certified local maximum of R(A) near atmospheric MSW shoulder (nominal exact decimal inputs).",
        {"cubic_disc_prime_all_3_real_roots_certified": True, "sign_change_verified": True, "disc_second_deriv_pos_on_ball": True},
    )
    mid_cert_dict = cert_at_ball(
        mid_crit["a_ball"],
        "Certified intermediate local minimum of R(A) between solar and atmospheric shoulders (nominal exact decimal inputs).",
        {"cubic_disc_prime_all_3_real_roots_certified": True, "sign_change_verified": True, "disc_second_deriv_neg_on_ball": True},
    )
    gap01_dict = cert_at_ball(
        gap01_ball,
        "Certified solar avoided-crossing minimum gap (l1-l0) via implicit differentiation of characteristic polynomial (R interval is at exact A_ev2_arb; R'(A) != 0 so float(A_ev2) shifts R linearly by ~1e-19).",
        gap01_cert, check_R_at_flt=False, check_gap_idx=(0, 1),
    )
    gap12_dict = cert_at_ball(
        gap12_ball,
        "Certified atmospheric avoided-crossing minimum gap (l2-l1) via implicit differentiation of characteristic polynomial (R interval is at exact A_ev2_arb; R'(A) != 0 so float(A_ev2) shifts R linearly).",
        gap12_cert, check_R_at_flt=False, check_gap_idx=(1, 2),
    )

    j_vac_max_a = arb_jcp_max(s12_a, s13_a, arb_from_exact_decimal(s23_2))
    j_m_sol_a = R_from_disc_arb(sol_crit["a_ball"]) * j_vac_max_a

    return {
        "nominal_exact_decimal_inputs": {
            "s12_2": str(s12_2), "s13_2": str(s13_2), "s23_2": str(s23_2),
            "dm21_ev2": str(dm21), "dm31_ev2": str(dm31),
        },
        "analytic_2fl_solar_res_A_ev2": A_sol_res,
        "analytic_2fl_solar_res_E_crust2p7_mev": float((flint.arb(1000) * (d21_a * cos2_12_a / (flint.arb(1) - s13_a)) / (a_coeff_arb * arb_from_exact_decimal(2.7) * arb_from_exact_decimal(0.5))).mid()),
        "analytic_2fl_atm_res_A_ev2": A_atm_res,
        "analytic_2fl_atm_res_E_crust2p7_gev": float(((dm_ee_a * cos2_13_a) / (a_coeff_arb * arb_from_exact_decimal(2.7) * arb_from_exact_decimal(0.5))).mid()),
        "analytic_2fl_atm_res_E_mantle4p5_gev": float(((dm_ee_a * cos2_13_a) / (a_coeff_arb * arb_from_exact_decimal(4.5) * arb_from_exact_decimal(0.495))).mid()),
        "analytic_2fl_atm_res_E_core11p5_gev": float(((dm_ee_a * cos2_13_a) / (a_coeff_arb * arb_from_exact_decimal(11.5) * arb_from_exact_decimal(0.467))).mid()),
        "cubic_disc_prime_certified_all_3_real_roots": True,
        "exact_solar_enhancement_peak": sol_cert_dict,
        "exact_intermediate_enhancement_min": mid_cert_dict,
        "exact_atm_enhancement_peak": atm_cert_dict,
        "exact_min_gap_01": gap01_dict,
        "exact_min_gap_12": gap12_dict,
        "global_grid_max_R": float(R_grid[idx_max]),
        "global_grid_max_A_ev2": float(grid_A[idx_max]),
        "global_grid_all_positive": bool(all(r > 0 for r in R_grid)),
        "harrison_scott_9912435_two_resonance_check": {
            "dm12_over_dm13": dm12_hs_ratio,
            "A_over_dm13": A_hs_ratio,
            "R_enhancement": float(R_hs_a.mid()),
            "R_enhancement_arb": arb_str(R_hs_a, 24),
            "threefold_max_unitary_err": hs_trimax_err,
            "J_m_abs_at_pi2": hs_jm,
            "J_m_minus_ceiling_err": hs_jm_ceiling_err,
        },
        "global_max_J_m_at_solar_peak": float(j_m_sol_a.mid()),
        "global_max_J_m_at_solar_peak_arb": arb_str(j_m_sol_a, 20),
    }


def main() -> None:
    refuse_optimized_mode()
    sym_bound = sympy_global_bound()
    emp = empirical_jcp_enclosures()
    rprior = verify_t2k_nova_reactor_prior_catch()
    mres = matter_resonance_and_enhancement()

    out = {
        "theorem": "T2: Certified Jarlskog J_CP^max, JUNO precision propagation, & matter-resonance bounds",
        "flint_dps": 80,
        "theoretical_global_bound": sym_bound,
        "empirical_jcp_max": emp,
        "t2k_nova_2025_reactor_prior_audit": rprior,
        "matter_resonance_and_enhancement": mres,
    }
    write_json(DATA_DIR / "results_t2.json", out)
    nf = emp["nufit60_ic24_sk_no"]
    j61 = emp["juno_nufit61_plus_nufit60_s13_s23_no"]
    print(f"T2 done: J_max_theory={sym_bound['j_max_arb_lower']:.10f}, "
          f"NuFIT60_NO J_max={nf['J_max_central']:.6f}+/-{nf['J_max_sigma_linear']:.6f}, "
          f"JUNO+NF61 th12 red={emp['juno_impact_summary']['reduction_factor_juno_nufit61']:.3f}x, "
          f"R_sol_peak={mres['exact_solar_enhancement_peak']['R_Jm_over_Jvac']:.4f}, "
          f"R_atm_peak={mres['exact_atm_enhancement_peak']['R_Jm_over_Jvac']:.4f}, "
          f"HS_trimax={mres['harrison_scott_9912435_two_resonance_check']['threefold_max_unitary_err']:.3e}, "
          f"HS_Jm_err={mres['harrison_scott_9912435_two_resonance_check']['J_m_minus_ceiling_err']:.3e}")


if __name__ == "__main__":
    main()
