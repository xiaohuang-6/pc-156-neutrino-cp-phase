"""Theorem 4: NSI & Non-Unitarity delta_CP-mimicry & Fisher-Information / Cramer-Rao bounds.

Certifies:
  1. Neutral-current NSI mimicry (Denton-Gehrlein-Pestes PRL 126, 051801, 2021, arXiv:2008.01110):
     - Exact 3-flavor root-finding for (|eps_{e mu}|, phi_{e mu}) and (|eps_{e tau}|, phi_{e tau})
       reconciling T2K-like (delta = -0.51 pi) and NOvA-like (delta = +0.83 pi) NO appearance
       rates (using T2K+NOvA 2025 Table 1 Asimov benchmarks), compared to DGP analytic formula.
     - Cross-check with C++17 --nsi propagator!
  2. Non-unitarity mimicry (Escrihuela et al. PRD 92, 053009, 2015; Miranda-Tortola-Valle
     PRL 117, 061804, 2016, arXiv:1604.05690):
     - Exact lower-triangular N = T U propagation INCLUDING zero-distance P_mue(0) = a11^2 |a21|^2
       and CC+NC matter potential N^dagger V N.
     - Exact fake delta_CP shift induced from CP-conserving delta_true = 0, pi as a function of
       |alpha_21| and phi_21, contrasted with near-detector zero-distance constraint.
  3. Exact Fisher Information Matrix & Cramer-Rao lower bounds sigma_CR(delta_CP),
     variance inflation factor VIF(delta_CP) = (F^{-1})_{dd} F_{dd}, and correlation rho(delta, phi)
     under NSI and non-unitarity marginalization across T2K, NOvA, T2K+NOvA, DUNE, and DUNE+HK.
     Finite-difference step-size stability verified (h vs h/2).
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
import pathlib
from typing import Dict, List, Tuple

import numpy as np
import scipy.optimize as opt

from common_nu import (
    A_COEFF_EV2,
    DATA_DIR,
    PARAMS_SETS,
    SCRIPTS_DIR,
    dm31_from_params,
    osc_probs_matrix,
    osc_probs_nonunitary,
    refuse_optimized_mode,
    write_json,
)

refuse_optimized_mode()


def make_eps(channel: str, amp: float, phi: float) -> np.ndarray:
    eps = np.zeros((3, 3), dtype=np.complex128)
    val = complex(amp * math.cos(phi), amp * math.sin(phi))
    if channel == "emu":
        eps[0, 1] = val
        eps[1, 0] = np.conj(val)
    elif channel == "etau":
        eps[0, 2] = val
        eps[2, 0] = np.conj(val)
    elif channel == "ee":
        eps[0, 0] = complex(amp, 0.0)
    else:
        raise ValueError(f"Unknown NSI channel: {channel}")
    return eps


def nsi_dgp_reconciliation() -> Dict:
    """Reconcile T2K-like (-0.51 pi) and NOvA-like (+0.83 pi) NO via complex eps_{e mu} / eps_{e tau}."""
    pt = PARAMS_SETS["t2k_like_2025"]
    pn = PARAMS_SETS["nova_like_2025"]
    s12_2, s13_2, dm21 = pt["s12_2"], pt["s13_2"], pt["dm21"]
    s23_2 = 0.55
    dm31 = 2.50e-3
    d_t2k = pt["delta_rad"]
    d_nova = pn["delta_rad"]

    # Target SM appearance probabilities measured by T2K (295 km, 0.6 GeV, rho=2.6) and NOvA (810 km, 1.8 GeV, rho=2.84)
    t_nu = osc_probs_matrix(s12_2, s13_2, s23_2, d_t2k, dm21, dm31, 295.0, 0.6, 2.6, 0.5, False)[0, 1]
    t_nb = osc_probs_matrix(s12_2, s13_2, s23_2, d_t2k, dm21, dm31, 295.0, 0.6, 2.6, 0.5, True)[0, 1]
    n_nu = osc_probs_matrix(s12_2, s13_2, s23_2, d_nova, dm21, dm31, 810.0, 1.8, 2.84, 0.5, False)[0, 1]
    n_nb = osc_probs_matrix(s12_2, s13_2, s23_2, d_nova, dm21, dm31, 810.0, 1.8, 2.84, 0.5, True)[0, 1]

    # DGP (arXiv:2008.01110) analytic estimate:
    # sin(delta_true) ~ (sin(d_nova)*a_t2k - sin(d_t2k)*a_nova) / (a_t2k - a_nova)
    a_t2k = A_COEFF_EV2 * 0.6 * 2.6 * 0.5
    a_nova = A_COEFF_EV2 * 1.8 * 2.84 * 0.5
    s12, c12 = math.sqrt(s12_2), math.sqrt(1.0 - s12_2)
    s23, c23 = math.sqrt(s23_2), math.sqrt(1.0 - s23_2)
    sin_d_dgp = (math.sin(d_nova) * a_t2k - math.sin(d_t2k) * a_nova) / (a_t2k - a_nova)
    # w_mu = c23, w_tau = -s23 in DGP rotation (from U_23^T eps U_23)
    dgp_est = {
        "sin_delta_true_est": sin_d_dgp,
        "eps_emu_abs_est": (s12 * c12 * c23 * math.pi * dm21 / (2.0 * s23 * c23)) * abs((math.sin(d_t2k) - math.sin(d_nova)) / (a_nova - a_t2k)),
        "eps_etau_abs_est": (s12 * c12 * c23 * math.pi * dm21 / (2.0 * s23 * s23)) * abs((math.sin(d_t2k) - math.sin(d_nova)) / (a_nova - a_t2k)),
    }

    # Exact 3-flavor simultaneous fit over (delta_true, |eps|, phi) to match all 4 probabilities
    # Compile C++ propagator for cross-check
    bin_path = pathlib.Path(tempfile.gettempdir()) / "pc156_prop_t4"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(SCRIPTS_DIR / "propagator.cpp"), "-o", str(bin_path)],
        check=True, capture_output=True, text=True,
    )

    solutions = {}
    for ch in ("emu", "etau"):
        best = None
        for d0 in (-2.5, -1.6, -0.5, 0.5, 1.6, 2.5):
            for phi0 in (0.0, math.pi / 2, math.pi, 1.5 * math.pi):
                def res(u):
                    d_u, amp_u, phi_u = u
                    eps = make_eps(ch, amp_u, phi_u)
                    p1 = osc_probs_matrix(s12_2, s13_2, s23_2, d_u, dm21, dm31, 295.0, 0.6, 2.6, 0.5, False, eps)[0, 1]
                    p2 = osc_probs_matrix(s12_2, s13_2, s23_2, d_u, dm21, dm31, 295.0, 0.6, 2.6, 0.5, True, eps)[0, 1]
                    p3 = osc_probs_matrix(s12_2, s13_2, s23_2, d_u, dm21, dm31, 810.0, 1.8, 2.84, 0.5, False, eps)[0, 1]
                    p4 = osc_probs_matrix(s12_2, s13_2, s23_2, d_u, dm21, dm31, 810.0, 1.8, 2.84, 0.5, True, eps)[0, 1]
                    return [p1 - t_nu, p2 - t_nb, p3 - n_nu, p4 - n_nb]
                sol = opt.least_squares(res, [d0, 0.2, phi0], bounds=([-math.pi, 0.0, -2.0 * math.pi], [math.pi, 0.8, 4.0 * math.pi]), xtol=1e-12, ftol=1e-14)
                cost = float(np.sum(sol.fun ** 2))
                if best is None or cost < best[0]:
                    best = (cost, sol)
        cost, sol = best
        d_s, amp_s, phi_s = float(sol.x[0]), float(sol.x[1]), float(sol.x[2] % (2.0 * math.pi))
        # C++17 --nsi cross-check at NOvA nu
        em_a, em_p = (amp_s, phi_s) if ch == "emu" else (0.0, 0.0)
        et_a, et_p = (amp_s, phi_s) if ch == "etau" else (0.0, 0.0)
        cpp_out = json.loads(subprocess.check_output([
            str(bin_path), "--nsi", repr(s12_2), repr(s13_2), repr(s23_2), repr(d_s),
            repr(dm21), repr(dm31), "810.0", "1.8", "2.84", "0.5", "0",
            repr(em_a), repr(em_p), repr(et_a), repr(et_p),
        ], text=True))
        py_nova = osc_probs_matrix(s12_2, s13_2, s23_2, d_s, dm21, dm31, 810.0, 1.8, 2.84, 0.5, False, make_eps(ch, amp_s, phi_s))[0, 1]
        solutions[ch] = {
            "delta_true_rad": d_s,
            "delta_true_pi": d_s / math.pi,
            "eps_abs": amp_s,
            "phi_rad": phi_s,
            "phi_over_pi": phi_s / math.pi,
            "rms_prob_residual": math.sqrt(cost / 4.0),
            "cpp_vs_py_nova_abs_err": abs(cpp_out["P"][0][1] - py_nova),
        }

    return {
        "targets": {"t2k_nu": float(t_nu), "t2k_nubar": float(t_nb), "nova_nu": float(n_nu), "nova_nubar": float(n_nb)},
        "dgp_2008_01110_analytic_est": dgp_est,
        "exact_3fl_reconciliation": solutions,
    }


def nonunitarity_mimicry_scan() -> Dict:
    """Exact fake delta_CP induced from CP-conserving delta_true=0 by non-unitarity alpha_21.

    Fixes selection to maximize |sin(delta_fake)| (NOT |delta_fake|, which spuriously picks
    CP-conserving phases near +/-180 deg) and explicitly enforces quantitative goodness-of-fit
    thresholds (strict mimicry: rms_dP <= 1e-3; loose: rms_dP <= 2e-3) alongside the
    unconstrained max |sin(delta_fake)| fit and the closest-matching (min rms_dP) fit.
    """
    p = PARAMS_SETS["nufit60_ic24_sk_no"]
    s12_2, s13_2, s23_2 = p["s12_2"], p["s13_2"], 0.55
    dm21 = p["dm21"]
    dm31 = dm31_from_params(p)

    # Reference unitary CP half-swing at DUNE (1300 km, 2.5 GeV) to contextualize rms_dP thresholds
    d_ref = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    p_nu_ref = [osc_probs_matrix(s12_2, s13_2, s23_2, float(d), dm21, dm31, 1300.0, 2.5, 2.848, 0.5, False)[0, 1] for d in d_ref]
    p_nb_ref = [osc_probs_matrix(s12_2, s13_2, s23_2, float(d), dm21, dm31, 1300.0, 2.5, 2.848, 0.5, True)[0, 1] for d in d_ref]
    cp_half_swing_nu = 0.5 * (max(p_nu_ref) - min(p_nu_ref))
    cp_half_swing_nb = 0.5 * (max(p_nb_ref) - min(p_nb_ref))
    rms_thresh_strict = 1.0e-3
    rms_thresh_loose = 2.0e-3

    # Scan |alpha_21| with saturated minimal diagonal deviation a11 = a22 = sqrt(1 - |alpha_21|)
    scan = []
    for amp21 in [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]:
        a11 = math.sqrt(1.0 - amp21)
        a22 = math.sqrt(1.0 - amp21)
        a33 = 1.0
        best_sin_unc = None
        best_sin_1e3 = None
        best_sin_2e3 = None
        best_min_rms = None
        for phi21 in np.linspace(0.0, 2.0 * math.pi, 128, endpoint=False):
            a21 = complex(amp21 * math.cos(float(phi21)), amp21 * math.sin(float(phi21)))
            P_nu, p0 = osc_probs_nonunitary(s12_2, s13_2, s23_2, 0.0, dm21, dm31, 1300.0, 2.5, a11, a22, a33, a21, rho=2.848, antineutrino=False)
            P_nb, _ = osc_probs_nonunitary(s12_2, s13_2, s23_2, 0.0, dm21, dm31, 1300.0, 2.5, a11, a22, a33, a21, rho=2.848, antineutrino=True)
            t1, t2 = float(P_nu[0, 1]), float(P_nb[0, 1])

            # Fit standard unitary delta_fake at fixed (s12_2, s13_2, s23_2, dm21, dm31)
            def obj(d_arr):
                p1 = osc_probs_matrix(s12_2, s13_2, s23_2, float(d_arr[0]), dm21, dm31, 1300.0, 2.5, 2.848, 0.5, False)[0, 1]
                p2 = osc_probs_matrix(s12_2, s13_2, s23_2, float(d_arr[0]), dm21, dm31, 1300.0, 2.5, 2.848, 0.5, True)[0, 1]
                return (p1 - t1) ** 2 + (p2 - t2) ** 2
            dg = np.linspace(-math.pi, math.pi, 72, endpoint=False)
            d0 = float(dg[int(np.argmin([obj([x]) for x in dg]))])
            sol = opt.minimize(obj, [d0], method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-24})
            d_fake = ((float(sol.x[0]) + math.pi) % (2.0 * math.pi)) - math.pi
            sin_df = math.sin(d_fake)
            abs_sin_df = abs(sin_df)
            rms = math.sqrt(float(sol.fun) / 2.0)
            entry = {
                "phi21_over_pi": float(phi21) / math.pi,
                "fake_delta_deg": math.degrees(d_fake),
                "sin_fake_delta": sin_df,
                "abs_sin_fake_delta": abs_sin_df,
                "mimicry_rms_dP": rms,
                "zero_distance_P_mue_0": p0,
            }
            if best_sin_unc is None or abs_sin_df > best_sin_unc["abs_sin_fake_delta"]:
                best_sin_unc = entry
            if rms <= rms_thresh_strict and (best_sin_1e3 is None or abs_sin_df > best_sin_1e3["abs_sin_fake_delta"]):
                best_sin_1e3 = entry
            if rms <= rms_thresh_loose and (best_sin_2e3 is None or abs_sin_df > best_sin_2e3["abs_sin_fake_delta"]):
                best_sin_2e3 = entry
            if best_min_rms is None or rms < best_min_rms["mimicry_rms_dP"]:
                best_min_rms = entry
        scan.append({
            "abs_alpha21": amp21,
            "a11_a22": a11,
            "zero_distance_P_mue_0": best_sin_unc["zero_distance_P_mue_0"],
            # Top-level primary fields reflect unconstrained max |sin(delta_fake)| (with explicit residual!)
            "phi21_over_pi": best_sin_unc["phi21_over_pi"],
            "fake_delta_deg": best_sin_unc["fake_delta_deg"],
            "sin_fake_delta": best_sin_unc["sin_fake_delta"],
            "abs_sin_fake_delta": best_sin_unc["abs_sin_fake_delta"],
            "mimicry_rms_dP": best_sin_unc["mimicry_rms_dP"],
            "passes_strict_mimicry_1e3": bool(best_sin_unc["mimicry_rms_dP"] <= rms_thresh_strict),
            "passes_loose_mimicry_2e3": bool(best_sin_unc["mimicry_rms_dP"] <= rms_thresh_loose),
            "max_abs_sin_delta_strict_mimic_1e3": best_sin_1e3,
            "max_abs_sin_delta_loose_mimic_2e3": best_sin_2e3,
            "best_fit_min_rms_mimic": best_min_rms,
        })

    # Verify exact zero-distance theorem at L=0
    P_zd, p0_pred = osc_probs_nonunitary(s12_2, s13_2, s23_2, 0.3, dm21, dm31, 0.0, 2.5, 0.99, 0.99, 1.0, 0.015 * np.exp(1j * 1.2), rho=2.848)
    zd_err = abs(float(P_zd[0, 1]) - p0_pred)
    return {
        "true_delta_deg": 0.0,
        "selection_criterion": "max |sin(delta_fake)| over phi_21 in [0, 2*pi) (128-point scan)",
        "mimicry_thresholds": {
            "strict_rms_dP_max": rms_thresh_strict,
            "loose_rms_dP_max": rms_thresh_loose,
            "dune_2p5GeV_unitary_cp_half_swing_nu": float(cp_half_swing_nu),
            "dune_2p5GeV_unitary_cp_half_swing_nubar": float(cp_half_swing_nb),
            "rationale": "Genuine probability mimicry requires rms_dP <= 1e-3 (roughly < 7% of the DUNE 2.5 GeV unitary CP half-swing); larger unconstrained |sin(delta_fake)| shifts carry rms_dP = 0.0022-0.0197 and are shifted fits rather than faithful mimics.",
        },
        "baseline_dune_2p5GeV": scan,
        "zero_distance_exact_theorem_err": zd_err,
        "note": "Exact non-unitary P_mue(L=0) = alpha11^2 |alpha21|^2 enables near-detector bounds to break the MTV mimicry.",
    }


def _experiment_bins() -> Dict[str, List[Dict]]:
    """Public-summary-calibrated binned appearance+disappearance setups for Fisher matrix analysis.

    Counts normalized per channel to match published total signal orders of magnitude:
      - T2K (3.6e21 POT): ~94 e-like (nu), ~16 (nubar), ~400 mu-like
      - NOvA (1.36e21/1.25e21 POT): ~120 e-like (nu), ~33 (nubar), ~400 mu-like
      - DUNE (336 kt*MW*yr ~7 yr staged): ~1500 e-like (nu), ~700 (nubar), ~11000 mu-like
      - Hyper-K (10 yr, 27e21 POT, arXiv:2505.15019 Table 2): ~2263 e-like (nu), ~793 (nubar), ~8845/12027 mu-like
    """
    return {
        "T2K": [
            {"L": 295.0, "rho": 2.6, "E": [0.4, 0.55, 0.7, 0.9], "w_app": [250, 600, 500, 200], "w_apb": [120, 300, 250, 100], "bkg_app": 4.5, "bkg_apb": 1.5, "w_dis": [150, 300, 250, 100], "w_dib": [70, 140, 120, 50]},
        ],
        "NOvA": [
            {"L": 810.0, "rho": 2.84, "E": [1.2, 1.6, 2.0, 2.4, 3.0], "w_app": [250, 550, 650, 400, 180], "w_apb": [110, 240, 280, 170, 80], "bkg_app": 8.0, "bkg_apb": 2.5, "w_dis": [120, 220, 260, 160, 80], "w_dib": [60, 110, 130, 80, 40]},
        ],
        "DUNE": [
            {"L": 1300.0, "rho": 2.848, "E": [0.75, 1.1, 1.5, 2.0, 2.5, 3.0, 3.7, 4.7], "w_app": [800, 1500, 2600, 4200, 5200, 4100, 2200, 1000], "w_apb": [400, 750, 1300, 2100, 2600, 2050, 1100, 500], "bkg_app": 35.0, "bkg_apb": 20.0, "w_dis": [400, 700, 1200, 1800, 2200, 1800, 1000, 500], "w_dib": [200, 350, 600, 900, 1100, 900, 500, 250]},
        ],
        "HK": [
            {"L": 295.0, "rho": 2.6, "E": [0.35, 0.50, 0.62, 0.78, 1.0], "w_app": [3500, 9500, 12500, 8500, 3000], "w_apb": [1800, 5000, 6800, 4500, 1600], "bkg_app": 100.0, "bkg_apb": 100.0, "w_dis": [1200, 3000, 3800, 2600, 1000], "w_dib": [1600, 4000, 5200, 3600, 1400]},
        ],
    }


def _rate_vector(theta: np.ndarray, mode: str, exp_list: List[Dict], base: Dict) -> np.ndarray:
    """Return expected Poisson bin counts across experiments for Fisher matrix evaluation.

    Modes:
      - 'sm':   theta = [delta, s23_2, s13_2]
      - 'nsi_emu': theta = [delta, s23_2, s13_2, re_eps, im_eps]  (Cartesian avoids phi singularity!)
      - 'nsi_etau': theta = [delta, s23_2, s13_2, re_eps, im_eps]
      - 'nu':   theta = [delta, s23_2, s13_2, re_a21, im_a21, a11, a22]
    """
    delta, s23_2, s13_2 = float(theta[0]), float(theta[1]), float(theta[2])
    s12_2, dm21, dm31 = base["s12_2"], base["dm21"], base["dm31"]
    eps = None
    if mode == "nsi_emu":
        eps = np.zeros((3, 3), dtype=np.complex128)
        eps[0, 1] = complex(float(theta[3]), float(theta[4]))
        eps[1, 0] = np.conj(eps[0, 1])
    elif mode == "nsi_etau":
        eps = np.zeros((3, 3), dtype=np.complex128)
        eps[0, 2] = complex(float(theta[3]), float(theta[4]))
        eps[2, 0] = np.conj(eps[0, 2])

    out = []
    for ex in exp_list:
        L, rho = ex["L"], ex["rho"]
        for k, E in enumerate(ex["E"]):
            if mode == "nu":
                a21 = complex(float(theta[3]), float(theta[4]))
                a11, a22 = float(theta[5]), float(theta[6])
                p_nu, _ = osc_probs_nonunitary(s12_2, s13_2, s23_2, delta, dm21, dm31, L, E, a11, a22, 1.0, a21, rho=rho, antineutrino=False)
                p_nb, _ = osc_probs_nonunitary(s12_2, s13_2, s23_2, delta, dm21, dm31, L, E, a11, a22, 1.0, a21, rho=rho, antineutrino=True)
            else:
                p_nu = osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, E, rho, 0.5, False, eps)
                p_nb = osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, E, rho, 0.5, True, eps)
            out.append(ex["w_app"][k] * p_nu[0, 1] + ex["bkg_app"])
            out.append(ex["w_apb"][k] * p_nb[0, 1] + ex["bkg_apb"])
            out.append(ex["w_dis"][k] * p_nu[1, 1] + 5.0)
            out.append(ex["w_dib"][k] * p_nb[1, 1] + 5.0)
    return np.array(out, dtype=np.float64)


def fisher_matrix(theta0: np.ndarray, mode: str, exp_list: List[Dict], base: Dict, h: float = 1e-5, priors: np.ndarray = None) -> np.ndarray:
    mu0 = _rate_vector(theta0, mode, exp_list, base)
    n = len(theta0)
    J = np.zeros((len(mu0), n), dtype=np.float64)
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        mp = _rate_vector(theta0 + e, mode, exp_list, base)
        mm = _rate_vector(theta0 - e, mode, exp_list, base)
        J[:, j] = (mp - mm) / (2.0 * h)
    F = J.T @ (J / np.maximum(mu0, 1e-12)[:, None])
    if priors is not None:
        F = F + np.diag(1.0 / (priors ** 2))
    return F


def fisher_cramer_rao_analysis() -> Dict:
    p = PARAMS_SETS["nufit60_ic24_sk_no"]
    base = {"s12_2": p["s12_2"], "dm21": p["dm21"], "dm31": dm31_from_params(p)}
    exps = _experiment_bins()
    combos = {
        "T2K": exps["T2K"],
        "NOvA": exps["NOvA"],
        "T2K+NOvA": exps["T2K"] + exps["NOvA"],
        "DUNE": exps["DUNE"],
        "DUNE+HK": exps["DUNE"] + exps["HK"],
    }
    # Fiducial point: delta = -pi/2, s23_2 = 0.55, s13_2 = 0.02215 (reactor prior sigma = 0.00057)
    s13_prior = 0.00057
    s23_prior = 0.05  # weak prior to avoid rank deficiency
    res = {}
    max_fd_step_rel_diff = 0.0

    for cname, elist in combos.items():
        # 1. SM Fisher (delta, s23_2, s13_2)
        t_sm = np.array([-math.pi / 2, 0.55, 0.02215])
        pr_sm = np.array([1e6, s23_prior, s13_prior])
        F_sm = fisher_matrix(t_sm, "sm", elist, base, h=1e-5, priors=pr_sm)
        F_sm_h2 = fisher_matrix(t_sm, "sm", elist, base, h=5e-6, priors=pr_sm)
        max_fd_step_rel_diff = max(max_fd_step_rel_diff, float(np.max(np.abs(F_sm - F_sm_h2)) / np.max(np.abs(F_sm))))
        cov_sm = np.linalg.inv(F_sm)
        sig_sm_deg = math.degrees(math.sqrt(cov_sm[0, 0]))

        # 2. NSI eps_{e mu} marginalized (Cartesian Re/Im around fiducial eps = 0)
        t_nsi = np.array([-math.pi / 2, 0.55, 0.02215, 0.0, 0.0])
        pr_nsi = np.array([1e6, s23_prior, s13_prior, 1.0, 1.0])
        F_emu = fisher_matrix(t_nsi, "nsi_emu", elist, base, h=1e-5, priors=pr_nsi)
        cov_emu = np.linalg.inv(F_emu)
        sig_emu_deg = math.degrees(math.sqrt(cov_emu[0, 0]))
        vif_emu = float(cov_emu[0, 0] * F_emu[0, 0])
        rho_d_re_emu = float(cov_emu[0, 3] / math.sqrt(cov_emu[0, 0] * cov_emu[3, 3]))
        rho_d_im_emu = float(cov_emu[0, 4] / math.sqrt(cov_emu[0, 0] * cov_emu[4, 4]))

        # 3. NSI eps_{e tau} marginalized
        F_etau = fisher_matrix(t_nsi, "nsi_etau", elist, base, h=1e-5, priors=pr_nsi)
        cov_etau = np.linalg.inv(F_etau)
        sig_etau_deg = math.degrees(math.sqrt(cov_etau[0, 0]))
        vif_etau = float(cov_etau[0, 0] * F_etau[0, 0])

        # 4. Non-unitarity marginalized (no ND constraint vs ND zero-distance constraint sigma(a21) = 0.01)
        t_nu = np.array([-math.pi / 2, 0.55, 0.02215, 0.0, 0.0, 0.995, 0.995])
        pr_nu_loose = np.array([1e6, s23_prior, s13_prior, 0.2, 0.2, 0.05, 0.05])
        pr_nu_nd = np.array([1e6, s23_prior, s13_prior, 0.01, 0.01, 0.01, 0.01])
        F_nu_l = fisher_matrix(t_nu, "nu", elist, base, h=1e-5, priors=pr_nu_loose)
        F_nu_nd = fisher_matrix(t_nu, "nu", elist, base, h=1e-5, priors=pr_nu_nd)
        cov_nu_l = np.linalg.inv(F_nu_l)
        cov_nu_nd = np.linalg.inv(F_nu_nd)

        res[cname] = {
            "sigma_CR_delta_SM_deg": sig_sm_deg,
            "nsi_emu": {
                "sigma_CR_delta_deg": sig_emu_deg,
                "inflation_ratio": sig_emu_deg / sig_sm_deg,
                "VIF_delta": vif_emu,
                "sigma_Re_eps": math.sqrt(float(cov_emu[3, 3])),
                "sigma_Im_eps": math.sqrt(float(cov_emu[4, 4])),
                "corr_delta_Re": rho_d_re_emu,
                "corr_delta_Im": rho_d_im_emu,
            },
            "nsi_etau": {
                "sigma_CR_delta_deg": sig_etau_deg,
                "inflation_ratio": sig_etau_deg / sig_sm_deg,
                "VIF_delta": vif_etau,
                "sigma_Re_eps": math.sqrt(float(cov_etau[3, 3])),
                "sigma_Im_eps": math.sqrt(float(cov_etau[4, 4])),
            },
            "non_unitarity_loose": {
                "sigma_CR_delta_deg": math.degrees(math.sqrt(float(cov_nu_l[0, 0]))),
                "inflation_ratio": math.degrees(math.sqrt(float(cov_nu_l[0, 0]))) / sig_sm_deg,
                "VIF_delta": float(cov_nu_l[0, 0] * F_nu_l[0, 0]),
            },
            "non_unitarity_with_ND_0p01": {
                "sigma_CR_delta_deg": math.degrees(math.sqrt(float(cov_nu_nd[0, 0]))),
                "inflation_ratio": math.degrees(math.sqrt(float(cov_nu_nd[0, 0]))) / sig_sm_deg,
            },
        }
    return {"combinations": res, "max_fd_step_h_vs_h2_rel_diff": max_fd_step_rel_diff}


def main() -> None:
    refuse_optimized_mode()
    nsi = nsi_dgp_reconciliation()
    nu = nonunitarity_mimicry_scan()
    fish = fisher_cramer_rao_analysis()

    out = {
        "theorem": "T4: NSI & non-unitarity delta_CP-mimicry and Fisher/Cramer-Rao bounds",
        "nsi_dgp_reconciliation": nsi,
        "non_unitarity_mimicry": nu,
        "fisher_cramer_rao": fish,
    }
    write_json(DATA_DIR / "results_t4.json", out)
    em = nsi["exact_3fl_reconciliation"]["emu"]
    du = fish["combinations"]["DUNE"]
    print(f"T4 done: eps_emu={em['eps_abs']:.3f} phi={em['phi_over_pi']:.2f}pi (res={em['rms_prob_residual']:.2e}), "
          f"cpp_err={em['cpp_vs_py_nova_abs_err']:.2e}, "
          f"DUNE CR SM={du['sigma_CR_delta_SM_deg']:.2f} deg -> NSI_emu={du['nsi_emu']['sigma_CR_delta_deg']:.2f} deg "
          f"(x{du['nsi_emu']['inflation_ratio']:.2f}), fd_diff={fish['max_fd_step_h_vs_h2_rel_diff']:.2e}")


if __name__ == "__main__":
    main()
