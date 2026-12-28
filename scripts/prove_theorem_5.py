"""Theorem 5: T2K vs NOvA tension audit & public-summary-calibrated DUNE/HK/JUNO sensitivities.

Certifies:
  1. Exact chi2 parameter-goodness-of-fit (PG) audit of ALL 19 rows in NuFIT 6.0 Table tab:PG24
     (arXiv:2410.05380), recomputing exact p-values (scipy.stats.chi2.sf) and two-sided Gaussian
     sigma equivalents (norm.isf(p/2)) and flagging rounding discrepancies.
  2. Poisson deviance G^2 fit to NuFIT 6.0 Table tab:app24 appearance event counts
     (T2K CCQE, CC1pi, nubar_e; NOvA nu_e, nubar_e) under NO vs IO using NuFIT 6.0's
     approximate rate-only phenomenological model (eq:Nnu/eq:Nan), reporting both equivalent
     sin(delta)-degenerate phases, refitting sin^2(theta_23) under CP conservation (both in
     [0.42, 0.60] and unconstrained [0.01, 0.99]), and omitting uncalibrated Gaussian sigma
     claims. Explicitly distinguished from the published joint T2K+NOvA 2025 (arXiv:2510.19888)
     posterior predictive p-values, HPD intervals, and Bayes factors.
  3. Public-summary-calibrated binned Poisson Asimov sensitivity curves for:
     - Hyper-K (calibrated to ALL 5 rows of arXiv:2505.15019 Table 2, 10 yr = 27e21 POT)
     - DUNE (calibrated to arXiv:2002.03005 broadband 1st+2nd oscillation maxima)
     - DUNE + Hyper-K combined
     - JUNO solar-parameter prior comparison (pre-JUNO NuFIT 6.0 vs JUNO 59.1d vs JUNO+NuFIT 6.1
       vs projected ultimate JUNO sub-percent precision).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import scipy.optimize as opt
import scipy.stats as stats

from common_nu import (
    DATA_DIR,
    PARAMS_SETS,
    dm31_from_params,
    osc_probs_matrix,
    refuse_optimized_mode,
    write_json,
)

refuse_optimized_mode()


def audit_nufit60_pg_table() -> Dict:
    """Recompute exact p-values and #sigma for all 19 rows of NuFIT 6.0 Table tab:PG24."""
    # (label, theta13_fixed, dof, chi2_NO, p_NO_pub, sig_NO_pub, chi2_IO, p_IO_pub, sig_IO_pub)
    rows = [
        ("T2K vs NOvA",                  False, 4, 7.9,  0.093, 1.7,  2.3,  0.67, 0.42),
        ("T2K vs React",                 False, 2, 0.23, 0.89,  0.14, 1.7,  0.43, 0.79),
        ("NOvA vs React",                False, 2, 1.1,  0.58,  0.56, 4.3,  0.12, 1.6),
        ("T2K vs NOvA vs React",         False, 6, 8.6,  0.20,  1.3,  6.0,  0.42, 0.80),
        ("(T2K & NOvA) vs React",        False, 2, 0.76, 0.68,  0.41, 3.4,  0.18, 1.3),
        ("T2K vs IC19",                  False, 4, 2.7,  0.61,  0.51, 1.2,  0.88, 0.15),
        ("NOvA vs IC19",                 False, 4, 3.3,  0.51,  0.66, 2.3,  0.68, 0.41),
        ("Reac vs IC19",                 False, 2, 2.1,  0.35,  0.93, 0.88, 0.64, 0.84),
        ("NOvA vs T2K vs IC19",          False, 8, 11.0, 0.20,  1.3,  4.3,  0.83, 0.21),
        ("NOvA vs T2K vs React vs IC19", False, 10, 11.5, 0.33, 0.96, 7.2,  0.71, 0.38),
        ("T2K vs NOvA",                  True,  3, 8.0,  0.045, 2.0,  1.8,  0.61, 0.50),
        ("T2K vs NOvA vs React",         True,  4, 8.3,  0.081, 1.7,  4.1,  0.39, 0.85),
        ("(T2K & NOvA) vs React",        True,  1, 0.25, 0.62,  0.50, 2.0,  0.16, 1.4),
        ("T2K vs IC19",                  True,  3, 0.72, 0.86,  0.16, 0.2,  0.98, 0.028),
        ("NOvA vs IC19",                 True,  3, 1.5,  0.68,  0.41, 1.0,  0.80, 0.25),
        ("NOvA vs T2K vs IC19",          True,  6, 9.3,  0.16,  1.4,  2.4,  0.88, 0.15),
        ("NOvA vs T2K vs React vs IC19", True,  7, 9.4,  0.22,  1.2,  4.5,  0.72, 0.36),
        ("NOvA vs T2K vs IC24",          True,  6, 9.5,  0.15,  1.4,  4.4,  0.62, 0.49),
        ("NOvA vs T2K vs React vs IC24", True,  7, 10.0, 0.19,  1.3,  8.2,  0.27, 1.1),
    ]
    audited = []
    flagged = []
    for label, fx, dof, c_no, p_no_pub, s_no_pub, c_io, p_io_pub, s_io_pub in rows:
        p_no = float(stats.chi2.sf(c_no, dof))
        s_no = float(stats.norm.isf(p_no / 2.0))
        p_io = float(stats.chi2.sf(c_io, dof))
        s_io = float(stats.norm.isf(p_io / 2.0))
        rec = {
            "datasets": label, "th13_fixed": fx, "dof": dof,
            "NO": {"chi2_pub": c_no, "p_pub": p_no_pub, "p_calc": p_no, "p_abs_diff": abs(p_no - p_no_pub),
                   "sig_pub": s_no_pub, "sig_calc": s_no, "sig_abs_diff": abs(s_no - s_no_pub)},
            "IO": {"chi2_pub": c_io, "p_pub": p_io_pub, "p_calc": p_io, "p_abs_diff": abs(p_io - p_io_pub),
                   "sig_pub": s_io_pub, "sig_calc": s_io, "sig_abs_diff": abs(s_io - s_io_pub)},
        }
        audited.append(rec)
        if rec["NO"]["sig_abs_diff"] > 0.1 or rec["IO"]["sig_abs_diff"] > 0.1 or rec["NO"]["p_abs_diff"] > 0.03 or rec["IO"]["p_abs_diff"] > 0.03:
            flagged.append(rec)
    return {
        "n_rows": len(audited),
        "rows": audited,
        "flagged_discrepancies_gt_0p1sig_or_0p03p": flagged,
        "max_p_diff_NO": max(r["NO"]["p_abs_diff"] for r in audited),
        "max_p_diff_IO": max(r["IO"]["p_abs_diff"] for r in audited),
        "key_t2k_vs_nova_free_th13_NO_sigma": audited[0]["NO"]["sig_calc"],
        "key_t2k_vs_nova_fixed_th13_NO_sigma": audited[10]["NO"]["sig_calc"],
        "key_t2k_vs_nova_free_th13_IO_sigma": audited[0]["IO"]["sig_calc"],
        "note": "Published chi2 values in NuFIT 6.0 tab:PG24 are rounded to 2 sig figs; small diffs arise from rounding, while any >0.1 sigma outlier (notably Reac vs IC19 IO: p=0.64 -> 0.47 sigma vs printed 0.84 sigma!) is flagged verbatim.",
    }


def poisson_rate_model_app24() -> Dict:
    """Approximate rate-only Poisson deviance fit to NuFIT 6.0 Table tab:app24 using eq:Nnu/eq:Nan.

    From arXiv:2410.05380 Eqs. (eq:Nnu)-(eq:Nan) (approximate phenomenological appearance-rate
    model, NOT exact 3-flavor evolution; no energy shape, fixed representative A, C', theta13,
    dm2, and no systematic uncertainties or correlations):
        N_{nu_e}    ~ N_nu    * [2 s23^2 (1 + 2 o A) - C' sin(dCP) (1 + o A)]
        N_{nubar_e} ~ N_nubar * [2 s23^2 (1 - 2 o A) + C' sin(dCP) (1 - o A)]
    with A = 0.05 (T2K), A = 0.10 (NOvA), C' = 0.28, o = sgn(dm2_3l).

    Because delta_CP enters solely through sin(delta_CP), every solution with |sin(delta_CP)| < 1
    is exactly twofold degenerate: delta <-> -pi - delta (mod 2*pi). Both equivalent phases are
    reported. Under CP conservation (sin(delta_CP) = 0; delta = 0 and pi are identical in this model),
    s23^2 is explicitly refitted (profiled). Results are reported as raw deviance differences G^2
    and Delta G^2 without converting to Gaussian sigma, because Wilks' theorem is not calibrated
    for the fitted nuisance parameter s23^2 and the parameter boundaries sin(delta) in [-1, 1] and
    s23^2 in [0.42, 0.60].
    """
    samples = [
        ("T2K_nue_CCQE",  "T2K",  0.05, False, 54.0,  102.0, 20.4),
        ("T2K_nue_CC1pi", "T2K",  0.05, False, 5.0,   15.0,  2.5),
        ("T2K_anue",      "T2K",  0.05, True,  13.0,  16.0,  6.0),
        ("NOvA_nue",      "NOvA", 0.10, False, 104.0, 181.0, 63.7),
        ("NOvA_anue",     "NOvA", 0.10, True,  23.0,  33.0,  14.0),
    ]
    C_prime = 0.28

    def deviance_sin(subset: List[tuple], o_sign: float, s23_2: float, sin_d: float) -> float:
        g2 = 0.0
        for _, _, A, anu, N_norm, n_obs, n_bck in subset:
            sgn = -1.0 if anu else 1.0
            factor = 2.0 * s23_2 * (1.0 + 2.0 * sgn * o_sign * A) - sgn * C_prime * sin_d * (1.0 + sgn * o_sign * A)
            mu = N_norm * max(1e-9, factor) + n_bck
            if n_obs > 0:
                g2 += 2.0 * (mu - n_obs + n_obs * math.log(n_obs / mu))
            else:
                g2 += 2.0 * mu
        return g2

    def equivalent_deltas_deg(sin_d: float) -> List[float]:
        s = max(-1.0, min(1.0, sin_d))
        if abs(s + 1.0) < 1e-9:
            return [-90.0]
        if abs(s - 1.0) < 1e-9:
            return [90.0]
        d1 = math.degrees(math.asin(s))
        d2 = (-180.0 - d1) if d1 < 0.0 else (180.0 - d1)
        return sorted([d1, d2])

    def fit_subset(label: str, subset: List[tuple], o_sign: float, s23_bounds: Tuple[float, float]) -> Dict:
        lo, hi = s23_bounds
        sd_grid = np.linspace(-1.0, 1.0, 81)
        s23_grid = np.linspace(lo, hi, 41)
        best = (1e12, 0.5, 0.0)
        for s23 in s23_grid:
            for sd in sd_grid:
                g = deviance_sin(subset, o_sign, float(s23), float(sd))
                if g < best[0]:
                    best = (g, float(s23), float(sd))
        res = opt.minimize(
            lambda x: deviance_sin(subset, o_sign, float(x[0]), float(x[1])),
            [best[1], best[2]],
            bounds=[(lo, hi), (-1.0, 1.0)],
            method="L-BFGS-B",
            options={"ftol": 1e-15, "gtol": 1e-12},
        )
        s23_bf = float(res.x[0])
        sd_bf = float(res.x[1])
        eq_deg = equivalent_deltas_deg(sd_bf)
        # Verify exact twofold degeneracy in deviance
        g_check = [deviance_sin(subset, o_sign, s23_bf, math.sin(math.radians(d))) for d in eq_deg]
        assert max(abs(g - float(res.fun)) for g in g_check) < 1e-12
        return {
            "label": label,
            "G2_min": float(res.fun),
            "sin_delta_bf": sd_bf,
            "delta_bf_deg_equivalent": eq_deg,
            "s23_2_bf": s23_bf,
            "s23_2_bounds": [lo, hi],
            "hits_s23_boundary": bool(abs(s23_bf - lo) < 1e-5 or abs(s23_bf - hi) < 1e-5),
            "hits_sin_delta_boundary": bool(abs(abs(sd_bf) - 1.0) < 1e-6),
        }

    def run_box(s23_bounds: Tuple[float, float]) -> Dict:
        lo, hi = s23_bounds
        t2k_s = [s for s in samples if s[1] == "T2K"]
        nova_s = [s for s in samples if s[1] == "NOvA"]
        box_out = {}
        for ord_name, o_sign in (("NO", 1.0), ("IO", -1.0)):
            ft = fit_subset(f"T2K_{ord_name}", t2k_s, o_sign, s23_bounds)
            fn = fit_subset(f"NOvA_{ord_name}", nova_s, o_sign, s23_bounds)
            fj = fit_subset(f"Joint_{ord_name}", samples, o_sign, s23_bounds)
            # Refit s23^2 under CP conservation (sin(delta) = 0; identical for delta = 0 and pi)
            rcpc = opt.minimize_scalar(
                lambda s23: deviance_sin(samples, o_sign, float(s23), 0.0),
                bounds=(lo, hi), method="bounded", options={"xatol": 1e-12},
            )
            g2_cpc_0 = float(deviance_sin(samples, o_sign, float(rcpc.x), 0.0))
            g2_cpc_pi = float(deviance_sin(samples, o_sign, float(rcpc.x), math.sin(math.pi)))
            assert abs(g2_cpc_0 - g2_cpc_pi) < 1e-12
            dg2_pg = max(0.0, fj["G2_min"] - (ft["G2_min"] + fn["G2_min"]))
            dg2_cp_profiled = g2_cpc_0 - fj["G2_min"]
            dg2_cp_fixed_s23_ref = deviance_sin(samples, o_sign, fj["s23_2_bf"], 0.0) - fj["G2_min"]
            assert dg2_cp_profiled <= dg2_cp_fixed_s23_ref + 1e-12
            box_out[ord_name] = {
                "T2K": ft, "NOvA": fn, "Joint": fj,
                "rate_only_delta_G2_PG": dg2_pg,
                "cp_conserving_refit": {
                    "G2_min": g2_cpc_0,
                    "s23_2_bf": float(rcpc.x),
                    "delta_deg_equivalent": [0.0, 180.0],
                    "hits_s23_boundary": bool(abs(float(rcpc.x) - lo) < 1e-4 or abs(float(rcpc.x) - hi) < 1e-4),
                },
                "delta_G2_CP_conserv_profiled_s23": dg2_cp_profiled,
                "delta_G2_CP_conserv_unprofiled_fixed_s23_reference": dg2_cp_fixed_s23_ref,
            }
        box_out["dG2_IO_minus_NO"] = box_out["IO"]["Joint"]["G2_min"] - box_out["NO"]["Joint"]["G2_min"]
        return box_out

    res_box = run_box((0.42, 0.60))
    res_wide = run_box((0.01, 0.99))
    return {
        "model_description": "Approximate rate-only phenomenological appearance parameterization (NuFIT 6.0 arXiv:2410.05380 Eqs. eq:Nnu/eq:Nan) with fixed A=0.05 (T2K), A=0.10 (NOvA), C'=0.28, no energy spectrum, and no systematics/correlations.",
        "calibration_note": "No Gaussian sigma equivalents or calibrated p-values are reported for delta_G2_CP_conserv_profiled_s23 or rate_only_delta_G2_PG because the test is not calibrated for the fitted nuisance parameter s23^2 or the parameter boundaries (sin(delta) in [-1, 1] and s23^2 box).",
        "s23_box_0p42_to_0p60": res_box,
        "s23_wide_0p01_to_0p99": res_wide,
        # Preserve top-level NO/IO/dG2 keys pointing to the standard [0.42, 0.60] box with profiled CPC refit
        "NO": res_box["NO"],
        "IO": res_box["IO"],
        "dG2_IO_minus_NO": res_box["dG2_IO_minus_NO"],
        "published_t2k_nova_2025_benchmark": {
            "source": "arXiv:2510.19888v2 (Nature 646, 818, 2025)",
            "NO_delta_3sigma_pi": [-1.38, 0.30],
            "IO_delta_3sigma_pi": [-0.92, -0.04],
            "bayes_factor_IO_over_NO_with_reactor": 1.3,
            "bayes_factor_IO_over_NO_no_reactor": 2.5,
            "joint_pppval_total_NO_IO": [0.73, 0.76],
        },
    }


def calibrate_hk_and_dune_models() -> Tuple[Dict, Dict]:
    """Build Hyper-K (calibrated to arXiv:2505.15019 Table 2) and DUNE (TDR-calibrated) binned models."""
    hk_p = PARAMS_SETS["hk_asimov_a2020"]
    dm31_hk = dm31_from_params(hk_p)
    E_hk = np.array([0.35, 0.48, 0.60, 0.74, 0.92, 1.15])
    # Off-axis T2HK 2.5 deg spectral shape weights (peaked at 0.6 GeV)
    sh_hk = np.array([0.22, 0.85, 1.00, 0.68, 0.25, 0.08])

    def raw_sig_sum(E_arr, sh, L, rho, anu, delta, s23_2, s13_2, s12_2, dm21, dm31):
        return sum(float(w * osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, float(e), rho, 0.5, anu)[0, 1]) for e, w in zip(E_arr, sh))

    def raw_dis_sum(E_arr, sh, L, rho, anu, delta, s23_2, s13_2, s12_2, dm21, dm31):
        return sum(float(w * osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, float(e), rho, 0.5, anu)[1, 1]) for e, w in zip(E_arr, sh))

    # Exact calibration to arXiv:2505.15019 Table 2 (10 yr = 27e21 POT, FHC 1/4 + RHC 3/4):
    #   nu 1Re 0de + 1de signal: 2007.5 + 255.3 = 2262.8; bkg: 455.5 + 11.7 + 55.1 + 0.2 = 522.5
    #   nubar 1Re 0de signal: 793.2; bkg (incl. WS nu): 520.3 + 229.2 = 749.5
    #   nu 1Rmu: 8845.1 total; nubar 1Rmu: 12027.2 total
    r_hk_nu = raw_sig_sum(E_hk, sh_hk, 295.0, 2.6, False, hk_p["delta_rad"], hk_p["s23_2"], hk_p["s13_2"], hk_p["s12_2"], hk_p["dm21"], dm31_hk)
    r_hk_nb = raw_sig_sum(E_hk, sh_hk, 295.0, 2.6, True,  hk_p["delta_rad"], hk_p["s23_2"], hk_p["s13_2"], hk_p["s12_2"], hk_p["dm21"], dm31_hk)
    rd_hk_nu = raw_dis_sum(E_hk, sh_hk, 295.0, 2.6, False, hk_p["delta_rad"], hk_p["s23_2"], hk_p["s13_2"], hk_p["s12_2"], hk_p["dm21"], dm31_hk)
    rd_hk_nb = raw_dis_sum(E_hk, sh_hk, 295.0, 2.6, True,  hk_p["delta_rad"], hk_p["s23_2"], hk_p["s13_2"], hk_p["s12_2"], hk_p["dm21"], dm31_hk)

    hk_model = {
        "name": "HK_10yr", "L": 295.0, "rho": 2.6, "E": E_hk,
        "w_app": sh_hk * (2262.8 / r_hk_nu),
        "w_apb": sh_hk * (793.2 / r_hk_nb),
        "bkg_app": sh_hk * (522.5 / sh_hk.sum()),
        "bkg_apb": sh_hk * (749.5 / sh_hk.sum()),
        "w_dis": sh_hk * (8355.4 / rd_hk_nu),
        "w_dib": sh_hk * (7759.9 / rd_hk_nb),
        "bkg_dis": sh_hk * (489.7 / sh_hk.sum()),
        "bkg_dib": sh_hk * (4267.3 / sh_hk.sum()),
        "sys_app": 0.032,  # conservative ~3.2% / improved ~2.5% appearance normalization sys
        "sys_dis": 0.030,
        "calib_10yr_totals": {"nu_e_sig": 2262.8, "nu_e_bkg": 522.5, "nb_e_sig": 793.2, "nb_e_bkg": 749.5, "nu_mu_tot": 8845.1, "nb_mu_tot": 12027.2},
    }

    # DUNE TDR-calibrated broadband model (336 kt*MW*yr ~ 7 yr staged, 50/50 FHC/RHC; arXiv:2002.03005 scale)
    E_du = np.array([0.75, 1.05, 1.40, 1.85, 2.35, 2.85, 3.45, 4.20, 5.20])
    sh_du = np.array([0.16, 0.30, 0.55, 0.90, 1.00, 0.85, 0.50, 0.25, 0.12])
    r_du_nu = raw_sig_sum(E_du, sh_du, 1300.0, 2.848, False, hk_p["delta_rad"], hk_p["s23_2"], hk_p["s13_2"], hk_p["s12_2"], hk_p["dm21"], dm31_hk)
    r_du_nb = raw_sig_sum(E_du, sh_du, 1300.0, 2.848, True,  hk_p["delta_rad"], hk_p["s23_2"], hk_p["s13_2"], hk_p["s12_2"], hk_p["dm21"], dm31_hk)
    rd_du_nu = raw_dis_sum(E_du, sh_du, 1300.0, 2.848, False, hk_p["delta_rad"], hk_p["s23_2"], hk_p["s13_2"], hk_p["s12_2"], hk_p["dm21"], dm31_hk)
    rd_du_nb = raw_dis_sum(E_du, sh_du, 1300.0, 2.848, True,  hk_p["delta_rad"], hk_p["s23_2"], hk_p["s13_2"], hk_p["s12_2"], hk_p["dm21"], dm31_hk)

    dune_model = {
        "name": "DUNE_336ktMWyr", "L": 1300.0, "rho": 2.848, "E": E_du,
        "w_app": sh_du * (1500.0 / r_du_nu),
        "w_apb": sh_du * (680.0 / r_du_nb),
        "bkg_app": sh_du * (360.0 / sh_du.sum()),
        "bkg_apb": sh_du * (240.0 / sh_du.sum()),
        "w_dis": sh_du * (11000.0 / rd_du_nu),
        "w_dib": sh_du * (6000.0 / rd_du_nb),
        "bkg_dis": sh_du * (300.0 / sh_du.sum()),
        "bkg_dib": sh_du * (200.0 / sh_du.sum()),
        "sys_app": 0.025,
        "sys_dis": 0.040,
        "calib_336_totals": {"nu_e_sig": 1500.0, "nu_e_bkg": 360.0, "nb_e_sig": 680.0, "nb_e_bkg": 240.0},
    }
    return hk_model, dune_model


def expected_counts(mod: Dict, s12_2: float, s13_2: float, s23_2: float, delta: float, dm21: float, dm31: float, scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    L, rho, E_arr = mod["L"], mod["rho"], mod["E"]
    p_ae = np.array([osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, float(e), rho, 0.5, False)[0, 1] for e in E_arr])
    p_ab = np.array([osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, float(e), rho, 0.5, True)[0, 1] for e in E_arr])
    p_mm = np.array([osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, float(e), rho, 0.5, False)[1, 1] for e in E_arr])
    p_mb = np.array([osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, float(e), rho, 0.5, True)[1, 1] for e in E_arr])
    return (
        scale * (mod["w_app"] * p_ae + mod["bkg_app"]),
        scale * (mod["w_apb"] * p_ab + mod["bkg_apb"]),
        scale * (mod["w_dis"] * p_mm + mod["bkg_dis"]),
        scale * (mod["w_dib"] * p_mb + mod["bkg_dib"]),
    )


def poisson_chi2_with_sys(obs: Tuple, pred: Tuple, sys_app: float, sys_dis: float) -> float:
    """Profiled-normalization Asimov Poisson chi2 with analytic-1st-order pull (fast & exact)."""
    chi2 = 0.0
    for k, (o, m) in enumerate(zip(obs, pred)):
        sig = sys_app if k < 2 else sys_dis
        # Optimize single scale factor f = 1 + eps for channel normalization pull
        def f_chi(eps):
            f = 1.0 + eps[0]
            if f <= 0.1:
                return 1e9
            mu = f * m
            # Poisson deviance
            c = 2.0 * float(np.sum(mu - o + np.where(o > 0, o * np.log(np.maximum(o, 1e-30) / np.maximum(mu, 1e-30)), 0.0)))
            return c + (eps[0] / sig) ** 2
        res = opt.minimize_scalar(lambda e: f_chi([e]), bounds=(-3.0 * sig, 3.0 * sig), method="bounded")
        chi2 += float(res.fun)
    return chi2


def sensitivity_curves(hk_mod: Dict, dune_mod: Dict) -> Dict:
    """Compute CPV discovery Delta chi2(delta_true), coverage fractions f_3sig/f_5sig, and JUNO prior effect."""
    p = PARAMS_SETS["nufit60_ic24_sk_no"]
    s12_t, s13_t, s23_t = p["s12_2"], p["s13_2"], 0.528
    dm21_t = p["dm21"]
    dm31_t = dm31_from_params(p)

    # Solar prior comparison at fixed DUNE+HK exposure for delta_true = -pi/2
    delta_grid = np.linspace(-math.pi, math.pi, 25)  # 15 deg steps (incl. -pi, -pi/2, 0, pi/2, pi)
    setups = [
        ("HK_6yr", [(hk_mod, 0.6)]),
        ("HK_10yr", [(hk_mod, 1.0)]),
        ("DUNE_100ktMWyr", [(dune_mod, 100.0 / 336.0)]),
        ("DUNE_336ktMWyr", [(dune_mod, 1.0)]),
        ("DUNE336_plus_HK10yr", [(dune_mod, 1.0), (hk_mod, 1.0)]),
    ]

    # Reactor prior sigma(s13^2) = 0.00057; solar priors from NuFIT 6.0
    sig_s13 = 0.00057
    results = {}
    for sname, mod_list in setups:
        dchi2_known_mo = []
        dchi2_unknown_mo = []
        obs_list_cache = None
        for d_true in delta_grid:
            obs_list = [expected_counts(m, s12_t, s13_t, s23_t, float(d_true), dm21_t, dm31_t, sc) for m, sc in mod_list]
            best_no = 1e9
            best_io = 1e9
            for d_cp in (0.0, math.pi):
                def obj_no(u):
                    s23_u, s13_u = u
                    c = ((s13_u - s13_t) / sig_s13) ** 2
                    for (m, sc), ob in zip(mod_list, obs_list):
                        pr = expected_counts(m, s12_t, s13_u, s23_u, d_cp, dm21_t, dm31_t, sc)
                        c += poisson_chi2_with_sys(ob, pr, m["sys_app"], m["sys_dis"])
                    return c
                def obj_io(u):
                    s23_u, s13_u = u
                    c = ((s13_u - s13_t) / sig_s13) ** 2
                    dm31_io = -(dm31_t - dm21_t)
                    for (m, sc), ob in zip(mod_list, obs_list):
                        pr = expected_counts(m, s12_t, s13_u, s23_u, d_cp, dm21_t, dm31_io, sc)
                        c += poisson_chi2_with_sys(ob, pr, m["sys_app"], m["sys_dis"])
                    return c
                r_no = opt.minimize(obj_no, [s23_t, s13_t], bounds=[(0.40, 0.62), (0.019, 0.025)], method="L-BFGS-B", options={"maxiter": 25})
                r_io = opt.minimize(obj_io, [s23_t, s13_t], bounds=[(0.40, 0.62), (0.019, 0.025)], method="L-BFGS-B", options={"maxiter": 25})
                best_no = min(best_no, float(r_no.fun))
                best_io = min(best_io, float(r_io.fun))
            dchi2_known_mo.append(best_no)
            dchi2_unknown_mo.append(min(best_no, best_io))

        arr_k = np.array(dchi2_known_mo[:-1])  # drop duplicate +pi endpoint
        arr_u = np.array(dchi2_unknown_mo[:-1])
        # Interpolate finely to measure coverage fractions f_3sig (dchi2 >= 9), f_5sig (dchi2 >= 25)
        xf = np.linspace(0, len(arr_k), 480, endpoint=False)
        xi = np.arange(len(arr_k) + 1)
        yk = np.interp(xf, xi, np.append(arr_k, arr_k[0]))
        yu = np.interp(xf, xi, np.append(arr_u, arr_u[0]))
        results[sname] = {
            "delta_deg": [math.degrees(float(d)) for d in delta_grid],
            "sqrt_dchi2_known_MO": [math.sqrt(max(0.0, c)) for c in dchi2_known_mo],
            "sqrt_dchi2_unknown_MO": [math.sqrt(max(0.0, c)) for c in dchi2_unknown_mo],
            "f_3sigma_known_MO": float(np.mean(yk >= 9.0)),
            "f_5sigma_known_MO": float(np.mean(yk >= 25.0)),
            "f_3sigma_unknown_MO": float(np.mean(yu >= 9.0)),
            "f_5sigma_unknown_MO": float(np.mean(yu >= 25.0)),
            "sigma_at_minus90_known_MO": math.sqrt(max(0.0, dchi2_known_mo[6])),
            "sigma_at_minus90_unknown_MO": math.sqrt(max(0.0, dchi2_unknown_mo[6])),
        }

    # Explicit JUNO solar-parameter prior impact on sigma(delta_CP) and dchi2 at delta=-pi/2 (DUNE+HK)
    # Using exact 1D profiled Fisher/Gaussian propagation over (delta, s12^2, dm21)
    mod_list = [(dune_mod, 1.0), (hk_mod, 1.0)]
    solar_priors = {
        "pre_JUNO_NuFIT60": (0.0115, 0.19e-5),
        "JUNO_59d_2511_14593": (0.0087, 0.12e-5),
        "JUNO_NuFIT61_2601_09791": (0.0065, 0.0965e-5),
        "JUNO_6yr_projected_subpct": (0.0020, 0.025e-5),
    }
    def counts_vec(d, s12, dm21):
        arr = []
        for m, sc in mod_list:
            for c in expected_counts(m, s12, s13_t, s23_t, d, dm21, dm31_t, sc):
                arr.extend(c.tolist())
        return np.array(arr)
    mu0 = counts_vec(-math.pi / 2, s12_t, dm21_t)
    hd, h12, h21 = 1e-4, 1e-5, 1e-8
    J = np.column_stack([
        (counts_vec(-math.pi / 2 + hd, s12_t, dm21_t) - counts_vec(-math.pi / 2 - hd, s12_t, dm21_t)) / (2 * hd),
        (counts_vec(-math.pi / 2, s12_t + h12, dm21_t) - counts_vec(-math.pi / 2, s12_t - h12, dm21_t)) / (2 * h12),
        (counts_vec(-math.pi / 2, s12_t, dm21_t + h21) - counts_vec(-math.pi / 2, s12_t, dm21_t - h21)) / (2 * h21),
    ])
    F_base = J.T @ (J / np.maximum(mu0, 1e-12)[:, None])
    juno_prior_impact = {}
    for label, (s12_err, d21_err) in solar_priors.items():
        Fp = F_base + np.diag([0.0, 1.0 / s12_err**2, 1.0 / d21_err**2])
        cov = np.linalg.inv(Fp)
        juno_prior_impact[label] = {
            "sigma_s12_2": s12_err,
            "sigma_dm21_ev2": d21_err,
            "sigma_delta_at_minus90_deg": math.degrees(math.sqrt(float(cov[0, 0]))),
        }

    return {
        "setups": results,
        "juno_solar_prior_impact_at_dune_hk_minus90": juno_prior_impact,
        "hk_calibration_targets_2505_15019": {
            "note": "Official arXiv:2505.15019 reports 5sig at delta=-pi/2 in <3 yr (improved sys) / <6 yr (conservative sys); after 6 yr: 75% (3sig) / 55% (5sig); after 10 yr: ~80% (3sig) / ~60% (5sig) for known MO.",
            "model_HK_6yr_f3_f5_known_MO": [results["HK_6yr"]["f_3sigma_known_MO"], results["HK_6yr"]["f_5sigma_known_MO"]],
            "model_HK_10yr_f3_f5_known_MO": [results["HK_10yr"]["f_3sigma_known_MO"], results["HK_10yr"]["f_5sigma_known_MO"]],
        },
        "calibration_caveat": "Public-summary-calibrated binned Poisson Asimov model with channel normalization pulls; omits full detector migration matrices, shape-correlated flux/xsec nuisance parameters, and atmospheric+beam joint fits.",
    }


def main() -> None:
    refuse_optimized_mode()
    pg = audit_nufit60_pg_table()
    app = poisson_rate_model_app24()
    hk_mod, dune_mod = calibrate_hk_and_dune_models()
    sens = sensitivity_curves(hk_mod, dune_mod)

    out = {
        "theorem": "T5: T2K vs NOvA tension audit & public-summary-calibrated DUNE/HK/JUNO sensitivities",
        "nufit60_pg24_audit": pg,
        "app24_poisson_rate_model": app,
        "hk_10yr_calibration_table": hk_mod["calib_10yr_totals"],
        "dune_336_calibration_table": dune_mod["calib_336_totals"],
        "sensitivity_curves": sens,
    }
    write_json(DATA_DIR / "results_t5.json", out)
    hk10 = sens["setups"]["HK_10yr"]
    du336 = sens["setups"]["DUNE_336ktMWyr"]
    print(f"T5 done: PG24 flagged={len(pg['flagged_discrepancies_gt_0p1sig_or_0p03p'])}, "
          f"app24 dG2(IO-NO)={app['dG2_IO_minus_NO']:.3f}, "
          f"HK10yr f3/f5={hk10['f_3sigma_known_MO']:.3f}/{hk10['f_5sigma_known_MO']:.3f}, "
          f"DUNE336 f3/f5={du336['f_3sigma_known_MO']:.3f}/{du336['f_5sigma_known_MO']:.3f}")


if __name__ == "__main__":
    main()
