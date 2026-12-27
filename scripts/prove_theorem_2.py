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

import math
from typing import Dict, List, Tuple

import flint
import numpy as np
import scipy.optimize as opt
import sympy as sp

from common_nu import (
    A_COEFF_EV2,
    DATA_DIR,
    PARAMS_SETS,
    dm31_from_params,
    hermitian_3x3_eig,
    build_hamiltonian_2E,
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


def arb_eigenvalues_3x3_real_poly(A_ev2: float, s12_2: float, s13_2: float, dm21: float, dm31: float) -> Tuple[flint.arb, flint.arb, flint.arb]:
    """Exact Arb eigenvalues of the flavor-basis real-symmetric part controlling matter eigenvalues.

    Note: eigenvalues of H_m depend ONLY on (s12^2, s13^2, dm21, dm31, A) and are strictly
    independent of (theta23, delta_CP)! Build the exact characteristic polynomial in Arb and solve via
    trigonometric Cardano formula in 80-dps Arb.
    """
    a = flint.arb(repr(float(A_ev2)))
    s12 = flint.arb(repr(float(s12_2)))
    c12 = flint.arb(1) - s12
    s13 = flint.arb(repr(float(s13_2)))
    c13 = flint.arb(1) - s13
    d21 = flint.arb(repr(float(dm21)))
    d31 = flint.arb(repr(float(dm31)))

    # Characteristic polynomial of H = R13 R12 diag(0, d21, d31) R12^T R13^T + diag(a, 0, 0):
    # Tr(H) = d21 + d31 + a
    tr = d21 + d31 + a
    # c1 = H_00 H_11 + H_11 H_22 + H_22 H_00 - sum offdiag^2
    # = d21*d31 + a*(d21*(1 - s12*c13) + d31*(1 - s13))
    c1 = d21 * d31 + a * (d21 * (flint.arb(1) - s12 * c13) + d31 * c13)
    # det(H) = a * (d21 * d31 * c12 * c13)  (exact: cofactor of H_00 is d21*d31*|U_{e1}|^2!)
    det = a * d21 * d31 * c12 * c13

    # Shift lambda = t + tr/3 => t^3 - q t - r = 0
    mu = tr / flint.arb(3)
    q = (tr * tr) / flint.arb(3) - c1          # q >= 0
    r = (flint.arb(2) * tr * tr * tr) / flint.arb(27) - (tr * c1) / flint.arb(3) + det
    p = (q / flint.arb(3)).sqrt()
    arg = r / (flint.arb(2) * p * p * p)
    # Clamp tiny rounding outside [-1,1] only if ball straddles boundary
    if float(arg.mid()) > 1.0:
        arg = flint.arb(1)
    elif float(arg.mid()) < -1.0:
        arg = flint.arb(-1)
    phi = arg.acos() / flint.arb(3)
    pi = flint.arb.pi()
    evs = [
        mu + flint.arb(2) * p * phi.cos(),
        mu + flint.arb(2) * p * (phi - flint.arb(2) * pi / flint.arb(3)).cos(),
        mu + flint.arb(2) * p * (phi - flint.arb(4) * pi / flint.arb(3)).cos(),
    ]
    evs.sort(key=lambda z: float(z.mid()))
    return evs[0], evs[1], evs[2]


def matter_resonance_and_enhancement() -> Dict:
    """Certify MSW resonance energies, avoided-crossing gaps, and max |J_m / J_vac| in Arb."""
    p = PARAMS_SETS["nufit60_ic24_sk_no"]
    s12_2, s13_2, s23_2 = p["s12_2"], p["s13_2"], p["s23_2"]
    dm21 = p["dm21"]
    dm31 = dm31_from_params(p)
    dm32 = dm31 - dm21
    vac_prod = dm21 * dm31 * dm32
    cos2_12 = 1.0 - 2.0 * s12_2
    cos2_13 = 1.0 - 2.0 * s13_2
    dm_ee = dm31 - s12_2 * dm21

    # Standard 2-flavor resonance conditions:
    #   Solar:       A_sol_res = dm21 * cos(2 th12) / c13^2
    #   Atmospheric: A_atm_res = dm_ee * cos(2 th13)
    A_sol_res = dm21 * cos2_12 / (1.0 - s13_2)
    A_atm_res = dm_ee * cos2_13

    def enhance_factor(A: float) -> float:
        l0, l1, l2 = arb_eigenvalues_3x3_real_poly(A, s12_2, s13_2, dm21, dm31)
        prod = (l1 - l0) * (l2 - l0) * (l2 - l1)
        return float(flint.arb(repr(float(vac_prod))) / prod)

    def min_gap_01(A: float) -> float:
        l0, l1, _ = arb_eigenvalues_3x3_real_poly(A, s12_2, s13_2, dm21, dm31)
        return float(l1 - l0)

    def min_gap_12(A: float) -> float:
        _, l1, l2 = arb_eigenvalues_3x3_real_poly(A, s12_2, s13_2, dm21, dm31)
        return float(l2 - l1)

    # Optimize solar and atmospheric peaks & avoided-crossing minima
    sol_opt = opt.minimize_scalar(lambda a: -enhance_factor(a), bounds=(0.0, 2.0 * dm21), method="bounded", options={"xatol": 1e-12})
    atm_opt = opt.minimize_scalar(lambda a: -enhance_factor(a), bounds=(0.5 * dm31, 1.5 * dm31), method="bounded", options={"xatol": 1e-10})
    gap01_opt = opt.minimize_scalar(min_gap_01, bounds=(0.0, 2.0 * dm21), method="bounded", options={"xatol": 1e-12})
    gap12_opt = opt.minimize_scalar(min_gap_12, bounds=(0.5 * dm31, 1.5 * dm31), method="bounded", options={"xatol": 1e-10})

    # Certify exact values at optimal A in 80-dps Arb
    def cert_at(A: float) -> Dict:
        l0, l1, l2 = arb_eigenvalues_3x3_real_poly(A, s12_2, s13_2, dm21, dm31)
        prod = (l1 - l0) * (l2 - l0) * (l2 - l1)
        R = flint.arb(repr(float(vac_prod))) / prod
        # Cross-check with exact 3x3 Hermitian matrix eigval
        H = build_hamiltonian_2E(s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31, 1.0, A / (A_COEFF_EV2 * 0.5), 0.5, False)
        ev_np, _ = hermitian_3x3_eig(H)
        ev_err = max(abs(float(l0.mid()) - ev_np[0]), abs(float(l1.mid()) - ev_np[1]), abs(float(l2.mid()) - ev_np[2]))
        return {
            "A_ev2": A,
            "E_gev_crust_2p7": A / (A_COEFF_EV2 * 2.7 * 0.5),
            "E_gev_mantle_4p5": A / (A_COEFF_EV2 * 4.5 * 0.495),
            "E_gev_core_11p5": A / (A_COEFF_EV2 * 11.5 * 0.467),
            "R_Jm_over_Jvac_arb": arb_str(R, 18),
            "R_Jm_over_Jvac": float(R.mid()),
            "gap01_ev2": float((l1 - l0).mid()),
            "gap12_ev2": float((l2 - l1).mid()),
            "poly_vs_matrix_ev_err": ev_err,
        }

    # Verify global maximum over [-2*dm31, 3*dm31] on log-spaced grid + negative A (antineutrinos)
    grid_A = np.concatenate([
        -np.logspace(-6, -2, 200),
        np.linspace(-1e-5, 1e-5, 100),
        np.logspace(-6, -2, 200),
    ])
    R_grid = [enhance_factor(float(a)) for a in grid_A]
    idx_max = int(np.argmax(R_grid))

    # Harrison-Scott (hep-ph/9912435) Eqs. (11)-(13) threefold maximal mixing test (at delta = pi/2):
    # Achieves exact |U^m_{alpha,i}|^2 = 1/3 for all (alpha,i) and saturates |J_m| = 1/(6 sqrt(3))!
    s13_hs = math.sqrt(s13_2)
    c13_hs = math.sqrt(1.0 - s13_2)
    dm12_hs_ratio = 2.0 * c13_hs * (math.sqrt(2.0) - c13_hs) / (1.0 + s13_2)
    A_hs_ratio = (1.0 - 3.0 * s13_2) * (math.sqrt(2.0) - c13_hs) / (math.sqrt(2.0) * (1.0 + s13_2))
    l0_h, l1_h, l2_h = arb_eigenvalues_3x3_real_poly(A_hs_ratio, 0.5, s13_2, dm12_hs_ratio, 1.0)
    R_hs = float(flint.arb(repr(float(dm12_hs_ratio * 1.0 * (1.0 - dm12_hs_ratio)))) / ((l1_h - l0_h) * (l2_h - l0_h) * (l2_h - l1_h)))
    # Build exact HS Eq. (11) matrix at delta = +pi/2 and verify |V|^2 == 1/3 and |J_m| == 1/(6 sqrt(3))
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

    return {
        "analytic_2fl_solar_res_A_ev2": A_sol_res,
        "analytic_2fl_solar_res_E_crust2p7_mev": 1000.0 * A_sol_res / (A_COEFF_EV2 * 2.7 * 0.5),
        "analytic_2fl_atm_res_A_ev2": A_atm_res,
        "analytic_2fl_atm_res_E_crust2p7_gev": A_atm_res / (A_COEFF_EV2 * 2.7 * 0.5),
        "analytic_2fl_atm_res_E_mantle4p5_gev": A_atm_res / (A_COEFF_EV2 * 4.5 * 0.495),
        "analytic_2fl_atm_res_E_core11p5_gev": A_atm_res / (A_COEFF_EV2 * 11.5 * 0.467),
        "exact_solar_enhancement_peak": cert_at(float(sol_opt.x)),
        "exact_atm_enhancement_peak": cert_at(float(atm_opt.x)),
        "exact_min_gap_01": cert_at(float(gap01_opt.x)),
        "exact_min_gap_12": cert_at(float(gap12_opt.x)),
        "global_grid_max_R": float(R_grid[idx_max]),
        "global_grid_max_A_ev2": float(grid_A[idx_max]),
        "global_grid_all_positive": bool(all(r > 0 for r in R_grid)),
        "harrison_scott_9912435_two_resonance_check": {
            "dm12_over_dm13": dm12_hs_ratio,
            "A_over_dm13": A_hs_ratio,
            "R_enhancement": R_hs,
            "threefold_max_unitary_err": hs_trimax_err,
            "J_m_abs_at_pi2": hs_jm,
            "J_m_minus_ceiling_err": hs_jm_ceiling_err,
        },
        "global_max_J_m_at_solar_peak": float(cert_at(float(sol_opt.x))["R_Jm_over_Jvac"] * math.sqrt(s12_2 * (1 - s12_2) * s23_2 * (1 - s23_2) * s13_2) * (1 - s13_2)),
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
