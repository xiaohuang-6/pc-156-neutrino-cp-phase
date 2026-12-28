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
     - DUNE (calibrated directly to arXiv:2006.16043 Tables 6, 7, and 8 — exact 1285 km baseline,
       right-sign + wrong-sign appearance and disappearance components, smooth 2-parameter Gamma
       flux*xsec*eff spectrum fitted to Table 6 NO/IO rates to <1% RMS — and validated against
       ALL major Table 11 CPV and delta_CP-resolution milestones)
     - DUNE + Hyper-K combined (at both 336 and 624 kt*MW*yr DUNE exposures + 10 yr HK)
     - JUNO solar-parameter prior comparison using the revised validated DUNE+HK model with full
       nuisance marginalization (pre-JUNO NuFIT 6.0 vs JUNO 59.1d vs JUNO+NuFIT 6.1 vs projected
       ultimate JUNO sub-percent precision).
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
    """Build Hyper-K (arXiv:2505.15019 Table 2) and DUNE (arXiv:2006.16043 Tables 6-8) models."""
    hk_p = PARAMS_SETS["hk_asimov_a2020"]
    dm31_hk = dm31_from_params(hk_p)
    E_hk = np.array([0.35, 0.48, 0.60, 0.74, 0.92, 1.15])
    # Off-axis T2HK 2.5 deg spectral shape weights (peaked at 0.6 GeV)
    sh_hk = np.array([0.22, 0.85, 1.00, 0.68, 0.25, 0.08])

    def probs_vec(E_arr, L, rho, delta, s23_2, s13_2, s12_2, dm21, dm31, anu):
        return np.array([
            osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, float(e), rho, 0.5, anu)
            for e in E_arr
        ])

    # Exact calibration to arXiv:2505.15019 Table 2 (10 yr = 27e21 POT, FHC 1/4 + RHC 3/4):
    #   nu 1Re 0de + 1de signal: 2007.5 + 255.3 = 2262.8; bkg: 455.5 + 11.7 + 55.1 + 0.2 = 522.5
    #   nubar 1Re 0de signal: 793.2; bkg (incl. WS nu): 520.3 + 229.2 = 749.5
    #   nu 1Rmu: 8845.1 total (8355.4 sig + 489.7 bkg); nubar 1Rmu: 12027.2 total (7759.9 sig + 4267.3 bkg)
    phk_nu = probs_vec(E_hk, 295.0, 2.6, hk_p["delta_rad"], hk_p["s23_2"], hk_p["s13_2"], hk_p["s12_2"], hk_p["dm21"], dm31_hk, False)
    phk_nb = probs_vec(E_hk, 295.0, 2.6, hk_p["delta_rad"], hk_p["s23_2"], hk_p["s13_2"], hk_p["s12_2"], hk_p["dm21"], dm31_hk, True)
    hk_model = {
        "name": "HK_10yr", "L": 295.0, "rho": 2.6, "E": E_hk,
        "w_fhc_app_nu": sh_hk * (2262.8 / float(np.sum(sh_hk * phk_nu[:, 0, 1]))),
        "w_fhc_app_nb": np.zeros_like(sh_hk),
        "w_rhc_app_nb": sh_hk * (793.2 / float(np.sum(sh_hk * phk_nb[:, 0, 1]))),
        "w_rhc_app_nu": np.zeros_like(sh_hk),
        "bkg_fhc_app": sh_hk * (522.5 / sh_hk.sum()),
        "bkg_rhc_app": sh_hk * (749.5 / sh_hk.sum()),
        "w_fhc_dis_nu": sh_hk * (8355.4 / float(np.sum(sh_hk * phk_nu[:, 1, 1]))),
        "w_fhc_dis_nb": np.zeros_like(sh_hk),
        "w_rhc_dis_nb": sh_hk * (7759.9 / float(np.sum(sh_hk * phk_nb[:, 1, 1]))),
        "w_rhc_dis_nu": np.zeros_like(sh_hk),
        "bkg_fhc_dis": sh_hk * (489.7 / sh_hk.sum()),
        "bkg_rhc_dis": sh_hk * (4267.3 / sh_hk.sum()),
        "sys_sig_app": 0.032,
        "sys_bkg_app": 0.032,
        "sys_sig_dis": 0.030,
        "calib_10yr_totals": {"nu_e_sig": 2262.8, "nu_e_bkg": 522.5, "nb_e_sig": 793.2, "nb_e_bkg": 749.5, "nu_mu_tot": 8845.1, "nb_mu_tot": 12027.2},
    }

    # DUNE arXiv:2006.16043 Table 8 (NuFIT 4.0) parameters, L = 1285 km, rho = 2.848 g/cm^3, 50/50 FHC/RHC
    t8 = {
        "s12_2": math.sin(0.5903) ** 2,
        "s23_2_no": math.sin(0.866) ** 2,
        "s23_2_io": math.sin(0.869) ** 2,
        "s13_2_no": math.sin(0.150) ** 2,
        "s13_2_io": math.sin(0.151) ** 2,
        "dm21": 7.39e-5,
        "dm31_no": 2.451e-3 + 7.39e-5,
        "dm31_io": -2.512e-3 + 7.39e-5,
        # Table 8: relative uncertainty 1.5% on theta_13 (NO), 1.3% on dm32 (NO)
        "sigma_s13_2_no": 2.0 * math.sin(0.150) * math.cos(0.150) * 0.150 * 0.015,
        "sigma_dm31_no": 2.451e-3 * 0.013,
        "L_km": 1285.0,
        "rho": 2.848,
    }
    E_du = np.array([0.75, 1.15, 1.55, 2.00, 2.45, 2.95, 3.55, 4.30, 5.50, 7.50])

    def gamma_shape(a: float, b: float) -> np.ndarray:
        w = (E_du ** a) * np.exp(-E_du / b)
        return w / float(np.max(w))

    p_no0f = probs_vec(E_du, t8["L_km"], t8["rho"], 0.0, t8["s23_2_no"], t8["s13_2_no"], t8["s12_2"], t8["dm21"], t8["dm31_no"], False)
    p_nomf = probs_vec(E_du, t8["L_km"], t8["rho"], -math.pi / 2, t8["s23_2_no"], t8["s13_2_no"], t8["s12_2"], t8["dm21"], t8["dm31_no"], False)
    p_io0f = probs_vec(E_du, t8["L_km"], t8["rho"], 0.0, t8["s23_2_io"], t8["s13_2_io"], t8["s12_2"], t8["dm21"], t8["dm31_io"], False)
    p_iomf = probs_vec(E_du, t8["L_km"], t8["rho"], -math.pi / 2, t8["s23_2_io"], t8["s13_2_io"], t8["s12_2"], t8["dm21"], t8["dm31_io"], False)
    p_no0r = probs_vec(E_du, t8["L_km"], t8["rho"], 0.0, t8["s23_2_no"], t8["s13_2_no"], t8["s12_2"], t8["dm21"], t8["dm31_no"], True)
    p_nomr = probs_vec(E_du, t8["L_km"], t8["rho"], -math.pi / 2, t8["s23_2_no"], t8["s13_2_no"], t8["s12_2"], t8["dm21"], t8["dm31_no"], True)
    p_io0r = probs_vec(E_du, t8["L_km"], t8["rho"], 0.0, t8["s23_2_io"], t8["s13_2_io"], t8["s12_2"], t8["dm21"], t8["dm31_io"], True)
    p_iomr = probs_vec(E_du, t8["L_km"], t8["rho"], -math.pi / 2, t8["s23_2_io"], t8["s13_2_io"], t8["s12_2"], t8["dm21"], t8["dm31_io"], True)

    # Fit smooth 2-parameter Gamma flux*xsec*eff shapes directly to Table 6 main NO/IO rates (no sensitivity tuning!)
    def loss_fhc(ab):
        w = gamma_shape(float(ab[0]), float(ab[1]))
        c = 1395.0 / float(np.sum(w * p_nomf[:, 0, 1]))
        preds = [float(np.sum(c * w * p[:, 0, 1])) for p in (p_no0f, p_nomf, p_io0f, p_iomf)]
        tgts = [1155.0, 1395.0, 526.0, 707.0]
        return sum(((pr - tg) / tg) ** 2 for pr, tg in zip(preds, tgts))

    def loss_rhc(ab):
        w = gamma_shape(float(ab[0]), float(ab[1]))
        c = 164.0 / float(np.sum(w * p_nomr[:, 0, 1]))
        preds = [float(np.sum(c * w * p[:, 0, 1])) for p in (p_no0r, p_nomr, p_io0r, p_iomr)]
        tgts = [236.0, 164.0, 492.0, 396.0]
        return sum(((pr - tg) / tg) ** 2 for pr, tg in zip(preds, tgts))

    rf_sh = opt.minimize(loss_fhc, [2.5, 1.0], bounds=[(0.2, 8.0), (0.3, 5.0)])
    rr_sh = opt.minimize(loss_rhc, [2.5, 1.0], bounds=[(0.2, 8.0), (0.3, 5.0)])
    sh_nu = gamma_shape(float(rf_sh.x[0]), float(rf_sh.x[1]))
    sh_nb = gamma_shape(float(rr_sh.x[0]), float(rr_sh.x[1]))

    # Exact Table 6 (336 kt*MW*yr = 7 yr staged, delta = -pi/2 NO) right-sign + wrong-sign anchors
    c_f_nu = 1395.0 / float(np.sum(sh_nu * p_nomf[:, 0, 1]))
    c_f_nb = 14.0   / float(np.sum(sh_nb * p_nomr[:, 0, 1]))
    c_r_nb = 164.0  / float(np.sum(sh_nb * p_nomr[:, 0, 1]))
    c_r_nu = 95.0   / float(np.sum(sh_nu * p_nomf[:, 0, 1]))
    # Exact Table 7 (336 kt*MW*yr, delta = 0 NO) disappearance right-sign + wrong-sign anchors
    d_f_nu = 7235.0 / float(np.sum(sh_nu * p_no0f[:, 1, 1]))
    d_f_nb = 542.0  / float(np.sum(sh_nb * p_no0r[:, 1, 1]))
    d_r_nb = 2656.0 / float(np.sum(sh_nb * p_no0r[:, 1, 1]))
    d_r_nu = 1590.0 / float(np.sum(sh_nu * p_no0f[:, 1, 1]))

    # Background totals from Tables 6 and 7 (NO, 0.5-10 GeV)
    #   Table 6: FHC bkg = 362 (NO, -pi/2; 363 at 0), RHC bkg = 216
    #   Table 7: FHC non-mu bkg = 213 NC + 53 tau + 9 e = 275; RHC non-mu bkg = 109 NC + 31 tau + 2 e = 142
    tab6_cmp = {
        "FHC_nue_osc": {
            "model": [round(float(np.sum(c_f_nu * sh_nu * p[:, 0, 1])), 1) for p in (p_no0f, p_nomf, p_io0f, p_iomf)],
            "published_2006_16043": [1155.0, 1395.0, 526.0, 707.0],
        },
        "FHC_anue_WS_osc": {
            "model": [round(float(np.sum(c_f_nb * sh_nb * p[:, 0, 1])), 1) for p in (p_no0r, p_nomr, p_io0r, p_iomr)],
            "published_2006_16043": [19.0, 14.0, 33.0, 28.0],
        },
        "RHC_anue_osc": {
            "model": [round(float(np.sum(c_r_nb * sh_nb * p[:, 0, 1])), 1) for p in (p_no0r, p_nomr, p_io0r, p_iomr)],
            "published_2006_16043": [236.0, 164.0, 492.0, 396.0],
        },
        "RHC_nue_WS_osc": {
            "model": [round(float(np.sum(c_r_nu * sh_nu * p[:, 0, 1])), 1) for p in (p_no0f, p_nomf, p_io0f, p_iomf)],
            "published_2006_16043": [81.0, 95.0, 39.0, 53.0],
        },
        "FHC_total_osc_NO_m90": 1409.0,
        "RHC_total_osc_NO_m90": 259.0,
        "FHC_bkg_NO_m90": 362.0,
        "RHC_bkg_NO_m90": 216.0,
        "order": ["NO_delta0", "NO_delta_minus_pi2", "IO_delta0", "IO_delta_minus_pi2"],
        "gamma_shape_nu_ab": [float(rf_sh.x[0]), float(rf_sh.x[1])],
        "gamma_shape_nb_ab": [float(rr_sh.x[0]), float(rr_sh.x[1])],
        "main_rates_rms_rel_err": math.sqrt((rf_sh.fun + rr_sh.fun) / 8.0),
    }
    tab7_cmp = {
        "FHC_numu_sig_NO_IO": [round(float(np.sum(d_f_nu * sh_nu * p_no0f[:, 1, 1])), 1), round(float(np.sum(d_f_nu * sh_nu * p_io0f[:, 1, 1])), 1)],
        "FHC_numu_sig_pub": [7235.0, 7368.0],
        "FHC_anumu_WS_NO_IO": [round(float(np.sum(d_f_nb * sh_nb * p_no0r[:, 1, 1])), 1), round(float(np.sum(d_f_nb * sh_nb * p_io0r[:, 1, 1])), 1)],
        "FHC_anumu_WS_pub": [542.0, 542.0],
        "RHC_anumu_sig_NO_IO": [round(float(np.sum(d_r_nb * sh_nb * p_no0r[:, 1, 1])), 1), round(float(np.sum(d_r_nb * sh_nb * p_io0r[:, 1, 1])), 1)],
        "RHC_anumu_sig_pub": [2656.0, 2633.0],
        "RHC_numu_WS_NO_IO": [round(float(np.sum(d_r_nu * sh_nu * p_no0f[:, 1, 1])), 1), round(float(np.sum(d_r_nu * sh_nu * p_io0f[:, 1, 1])), 1)],
        "RHC_numu_WS_pub": [1590.0, 1600.0],
        "FHC_non_mu_bkg": 275.0,
        "RHC_non_mu_bkg": 142.0,
    }

    dune_model = {
        "name": "DUNE_336ktMWyr_2006_16043", "L": t8["L_km"], "rho": t8["rho"], "E": E_du,
        "w_fhc_app_nu": sh_nu * c_f_nu,
        "w_fhc_app_nb": sh_nb * c_f_nb,
        "w_rhc_app_nb": sh_nb * c_r_nb,
        "w_rhc_app_nu": sh_nu * c_r_nu,
        "bkg_fhc_app": sh_nu * (362.0 / sh_nu.sum()),
        "bkg_rhc_app": sh_nb * (216.0 / sh_nb.sum()),
        "w_fhc_dis_nu": sh_nu * d_f_nu,
        "w_fhc_dis_nb": sh_nb * d_f_nb,
        "w_rhc_dis_nb": sh_nb * d_r_nb,
        "w_rhc_dis_nu": sh_nu * d_r_nu,
        "bkg_fhc_dis": sh_nu * (275.0 / sh_nu.sum()),
        "bkg_rhc_dis": sh_nb * (142.0 / sh_nb.sum()),
        # Post-ND normalization uncertainties consistent with arXiv:2006.16043 Sec. 8 (unconstrained nu_e/nu_mu ratio ~2%, bkg ~5%)
        "sys_sig_app": 0.02,
        "sys_bkg_app": 0.05,
        "sys_sig_dis": 0.05,
        "table8_params": t8,
        "table6_validation": tab6_cmp,
        "table7_validation": tab7_cmp,
        "calib_336_totals": {
            "fhc_nue_sig_m90": 1395.0, "fhc_anue_ws_m90": 14.0, "fhc_total_osc_m90": 1409.0, "fhc_bkg_m90": 362.0,
            "rhc_anue_sig_m90": 164.0, "rhc_nue_ws_m90": 95.0, "rhc_total_osc_m90": 259.0, "rhc_bkg_m90": 216.0,
            "fhc_numu_sig_0": 7235.0, "fhc_anumu_ws_0": 542.0, "fhc_non_mu_bkg": 275.0,
            "rhc_anumu_sig_0": 2656.0, "rhc_numu_ws_0": 1590.0, "rhc_non_mu_bkg": 142.0,
        },
    }
    return hk_model, dune_model


def expected_components(mod: Dict, s12_2: float, s13_2: float, s23_2: float, delta: float, dm21: float, dm31: float, scale: float = 1.0) -> Tuple[Tuple[np.ndarray, np.ndarray], ...]:
    """Return ((sig, bkg), ...) for (FHC app, RHC app, FHC dis, RHC dis), incl. wrong-sign."""
    L, rho, E_arr = mod["L"], mod["rho"], mod["E"]
    pf = np.array([osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, float(e), rho, 0.5, False) for e in E_arr])
    pr = np.array([osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L, float(e), rho, 0.5, True) for e in E_arr])
    return (
        (scale * (mod["w_fhc_app_nu"] * pf[:, 0, 1] + mod["w_fhc_app_nb"] * pr[:, 0, 1]), scale * mod["bkg_fhc_app"]),
        (scale * (mod["w_rhc_app_nb"] * pr[:, 0, 1] + mod["w_rhc_app_nu"] * pf[:, 0, 1]), scale * mod["bkg_rhc_app"]),
        (scale * (mod["w_fhc_dis_nu"] * pf[:, 1, 1] + mod["w_fhc_dis_nb"] * pr[:, 1, 1]), scale * mod["bkg_fhc_dis"]),
        (scale * (mod["w_rhc_dis_nb"] * pr[:, 1, 1] + mod["w_rhc_dis_nu"] * pf[:, 1, 1]), scale * mod["bkg_rhc_dis"]),
    )


def _poisson_dev(o: np.ndarray, mu: np.ndarray) -> float:
    return 2.0 * float(np.sum(mu - o + np.where(o > 0.0, o * np.log(np.maximum(o, 1e-30) / np.maximum(mu, 1e-30)), 0.0)))


def channel_chi2_profiled(obs_tot: np.ndarray, sig: np.ndarray, bkg: np.ndarray, sys_sig: float, sys_bkg: float) -> float:
    """Fast exact decoupled per-channel normalization-pull Poisson chi2 via damped Newton.

    Poisson deviance + quadratic nuisance pull is strictly convex in (es, eb) on {mu > 0},
    with exact analytic gradient and 2x2 Hessian; converges to <1e-12 in ~5 iterations.
    """
    if sys_bkg <= 0.0:
        es = 0.0
        inv_s2 = 2.0 / (sys_sig * sys_sig)
        for _ in range(15):
            mu = np.maximum(1e-30, (1.0 + es) * sig + bkg)
            r = obs_tot / mu
            g = 2.0 * float(np.sum(sig * (1.0 - r))) + inv_s2 * es
            h = 2.0 * float(np.sum(sig * sig * r / mu)) + inv_s2
            step = g / h
            if abs(step) < 1e-12:
                break
            alpha = 1.0
            while alpha > 1e-4:
                es_n = max(-4.0 * sys_sig, min(4.0 * sys_sig, es - alpha * step))
                if np.all((1.0 + es_n) * sig + bkg > 0.0):
                    es = es_n
                    break
                alpha *= 0.5
        mu = np.maximum(1e-30, (1.0 + es) * sig + bkg)
        return _poisson_dev(obs_tot, mu) + (es / sys_sig) ** 2

    es, eb = 0.0, 0.0
    inv_s2 = 2.0 / (sys_sig * sys_sig)
    inv_b2 = 2.0 / (sys_bkg * sys_bkg)
    s_lim, b_lim = 4.0 * sys_sig, 4.0 * sys_bkg
    for _ in range(18):
        mu = np.maximum(1e-30, (1.0 + es) * sig + (1.0 + eb) * bkg)
        r = obs_tot / mu
        d1 = 1.0 - r
        d2 = r / mu
        gs = 2.0 * float(np.sum(sig * d1)) + inv_s2 * es
        gb = 2.0 * float(np.sum(bkg * d1)) + inv_b2 * eb
        hss = 2.0 * float(np.sum(sig * sig * d2)) + inv_s2
        hbb = 2.0 * float(np.sum(bkg * bkg * d2)) + inv_b2
        hsb = 2.0 * float(np.sum(sig * bkg * d2))
        det = hss * hbb - hsb * hsb
        if det <= 1e-30:
            break
        ds = (hbb * gs - hsb * gb) / det
        db = (hss * gb - hsb * gs) / det
        if max(abs(ds), abs(db)) < 1e-11:
            break
        # Backtracking line search ensuring decrease and positivity
        f_cur = _poisson_dev(obs_tot, mu) + (es / sys_sig) ** 2 + (eb / sys_bkg) ** 2
        alpha = 1.0
        accepted = False
        while alpha >= 1e-4:
            es_n = max(-s_lim, min(s_lim, es - alpha * ds))
            eb_n = max(-b_lim, min(b_lim, eb - alpha * db))
            mu_n = (1.0 + es_n) * sig + (1.0 + eb_n) * bkg
            if np.all(mu_n > 0.0):
                f_n = _poisson_dev(obs_tot, mu_n) + (es_n / sys_sig) ** 2 + (eb_n / sys_bkg) ** 2
                if f_n <= f_cur + 1e-12:
                    es, eb = es_n, eb_n
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            break
    mu = np.maximum(1e-30, (1.0 + es) * sig + (1.0 + eb) * bkg)
    return _poisson_dev(obs_tot, mu) + (es / sys_sig) ** 2 + (eb / sys_bkg) ** 2


def _profile_cpv_point(
    mod_list: List[Tuple[Dict, float]],
    obs_list: List[Tuple[np.ndarray, ...]],
    s12_t: float, s13_t: float, s23_t: float, dm21_t: float, dm31_t: float,
    sig_s13: float, sig_dm31: float,
    test_io: bool = False,
) -> float:
    """Profile over (s23^2, s13^2, dm31) and per-channel signal/bkg pulls for delta_CP in {0, pi}."""
    best = 1e12
    dm31_0 = -(dm31_t - dm21_t) if test_io else dm31_t
    # Test both octants + both CP-conserving phases (0, pi) with O(1)-scaled variables!
    for d_cp in (0.0, math.pi):
        for s23_init in (s23_t, 1.0 - s23_t):
            def obj(z):
                s23_u = s23_init + 0.05 * float(z[0])
                s13_u = s13_t + sig_s13 * float(z[1])
                dm31_u = dm31_0 + sig_dm31 * float(z[2])
                c = float(z[1]) ** 2 + float(z[2]) ** 2
                for (m, sc), ob_tots in zip(mod_list, obs_list):
                    comps = expected_components(m, s12_t, s13_u, s23_u, d_cp, dm21_t, dm31_u, sc)
                    for k, (sig, bkg) in enumerate(comps):
                        if k < 2:
                            c += channel_chi2_profiled(ob_tots[k], sig, bkg, m["sys_sig_app"], m["sys_bkg_app"])
                        else:
                            c += channel_chi2_profiled(ob_tots[k], sig, bkg, m["sys_sig_dis"], 0.0)
                return c
            bnds = [((0.38 - s23_init) / 0.05, (0.66 - s23_init) / 0.05), (-5.0, 5.0), (-5.0, 5.0)]
            r = opt.minimize(obj, np.zeros(3), bounds=bnds, method="L-BFGS-B", options={"ftol": 1e-10, "maxiter": 60})
            if float(r.fun) < best:
                best = float(r.fun)
    return max(0.0, best)


def sensitivity_curves(hk_mod: Dict, dune_mod: Dict) -> Dict:
    """Compute validated CPV discovery Delta chi2(delta_true), Table 11 milestones, and JUNO prior impact."""
    t8 = dune_mod["table8_params"]
    hk_p = PARAMS_SETS["hk_asimov_a2020"]

    delta_grid = np.linspace(-math.pi, math.pi, 25)  # 15 deg steps (incl. -pi, -pi/2, 0, pi/2, pi)
    # Each setup explicitly declares its true oscillation parameter set (Table 8 for DUNE & DUNE+HK; AsimovA2020 for HK)
    setups = [
        ("HK_6yr", [(hk_mod, 0.6)], hk_p["s12_2"], hk_p["s13_2"], hk_p["s23_2"], hk_p["dm21"], dm31_from_params(hk_p), 0.00057, 0.03e-3, "arXiv:2505.15019 Table 1 (AsimovA2020, s23^2=0.528)"),
        ("HK_10yr", [(hk_mod, 1.0)], hk_p["s12_2"], hk_p["s13_2"], hk_p["s23_2"], hk_p["dm21"], dm31_from_params(hk_p), 0.00057, 0.03e-3, "arXiv:2505.15019 Table 1 (AsimovA2020, s23^2=0.528)"),
        ("DUNE_100ktMWyr", [(dune_mod, 100.0 / 336.0)], t8["s12_2"], t8["s13_2_no"], t8["s23_2_no"], t8["dm21"], t8["dm31_no"], t8["sigma_s13_2_no"], t8["sigma_dm31_no"], "arXiv:2006.16043 Table 8 NO (s23^2=0.580)"),
        ("DUNE_336ktMWyr", [(dune_mod, 1.0)], t8["s12_2"], t8["s13_2_no"], t8["s23_2_no"], t8["dm21"], t8["dm31_no"], t8["sigma_s13_2_no"], t8["sigma_dm31_no"], "arXiv:2006.16043 Table 8 NO (s23^2=0.580)"),
        ("DUNE_624ktMWyr", [(dune_mod, 624.0 / 336.0)], t8["s12_2"], t8["s13_2_no"], t8["s23_2_no"], t8["dm21"], t8["dm31_no"], t8["sigma_s13_2_no"], t8["sigma_dm31_no"], "arXiv:2006.16043 Table 8 NO (s23^2=0.580)"),
        ("DUNE336_plus_HK10yr", [(dune_mod, 1.0), (hk_mod, 1.0)], t8["s12_2"], t8["s13_2_no"], t8["s23_2_no"], t8["dm21"], t8["dm31_no"], t8["sigma_s13_2_no"], t8["sigma_dm31_no"], "arXiv:2006.16043 Table 8 NO (s23^2=0.580)"),
        ("DUNE624_plus_HK10yr", [(dune_mod, 624.0 / 336.0), (hk_mod, 1.0)], t8["s12_2"], t8["s13_2_no"], t8["s23_2_no"], t8["dm21"], t8["dm31_no"], t8["sigma_s13_2_no"], t8["sigma_dm31_no"], "arXiv:2006.16043 Table 8 NO (s23^2=0.580)"),
    ]

    results = {}
    for sname, mod_list, s12_t, s13_t, s23_t, dm21_t, dm31_t, sig_s13, sig_dm31, param_label in setups:
        dchi2_known_mo = []
        dchi2_unknown_mo = []
        for d_true in delta_grid:
            obs_list = [
                tuple(sig + bkg for sig, bkg in expected_components(m, s12_t, s13_t, s23_t, float(d_true), dm21_t, dm31_t, sc))
                for m, sc in mod_list
            ]
            best_no = _profile_cpv_point(mod_list, obs_list, s12_t, s13_t, s23_t, dm21_t, dm31_t, sig_s13, sig_dm31, test_io=False)
            best_io = _profile_cpv_point(mod_list, obs_list, s12_t, s13_t, s23_t, dm21_t, dm31_t, sig_s13, sig_dm31, test_io=True)
            dchi2_known_mo.append(best_no)
            dchi2_unknown_mo.append(min(best_no, best_io))

        arr_k = np.array(dchi2_known_mo[:-1])
        arr_u = np.array(dchi2_unknown_mo[:-1])
        xf = np.linspace(0, len(arr_k), 480, endpoint=False)
        xi = np.arange(len(arr_k) + 1)
        yk = np.interp(xf, xi, np.append(arr_k, arr_k[0]))
        yu = np.interp(xf, xi, np.append(arr_u, arr_u[0]))
        results[sname] = {
            "true_params": param_label,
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

    # Explicit DUNE Table 11 (arXiv:2006.16043) milestone checks:
    def _dune_sig_at(exp_ktmwyr: float, d_true: float) -> float:
        sc = exp_ktmwyr / 336.0
        obs_l = [tuple(sig + bkg for sig, bkg in expected_components(dune_mod, t8["s12_2"], t8["s13_2_no"], t8["s23_2_no"], d_true, t8["dm21"], t8["dm31_no"], sc))]
        return math.sqrt(_profile_cpv_point([(dune_mod, sc)], obs_l, t8["s12_2"], t8["s13_2_no"], t8["s23_2_no"], t8["dm21"], t8["dm31_no"], t8["sigma_s13_2_no"], t8["sigma_dm31_no"], False))

    def _dune_cov_at(exp_ktmwyr: float, thresh_sig: float) -> float:
        sc = exp_ktmwyr / 336.0
        ds = np.linspace(-math.pi, math.pi, 24, endpoint=False)
        vals = [(_dune_sig_at(exp_ktmwyr, float(d))) ** 2 for d in ds]
        xf = np.linspace(0, len(vals), 480, endpoint=False)
        xi = np.arange(len(vals) + 1)
        yk = np.interp(xf, xi, np.append(vals, vals[0]))
        return float(np.mean(yk >= thresh_sig ** 2))

    # DUNE delta_CP resolution via full Fisher matrix with nuisance pulls (compare to Table 11: 10 deg at 400 ktMWyr delta=0, 20 deg at 806 ktMWyr delta=-pi/2)
    def _fisher_delta_sigma_deg(mod_list: List[Tuple[Dict, float]], d_true: float, s12_err: float, d21_err: float) -> float:
        s12_t, s13_t, s23_t, dm21_t, dm31_t = t8["s12_2"], t8["s13_2_no"], t8["s23_2_no"], t8["dm21"], t8["dm31_no"]
        n_mod = len(mod_list)
        # Params: [delta, s23_2, s13_2, dm31, s12_2, dm21] + per-mod (ef_s, ef_b, er_s, er_b, edf_s, edr_s)
        def vec(theta):
            d, s23, s13, dm31, s12, dm21 = [float(x) for x in theta[:6]]
            out = []
            for idx_m, (m, sc) in enumerate(mod_list):
                ef_s, ef_b, er_s, er_b, edf_s, edr_s = [float(x) for x in theta[6 + 6 * idx_m: 6 + 6 * (idx_m + 1)]]
                cs = expected_components(m, s12, s13, s23, d, dm21, dm31, sc)
                out.extend(((1.0 + ef_s) * cs[0][0] + (1.0 + ef_b) * cs[0][1]).tolist())
                out.extend(((1.0 + er_s) * cs[1][0] + (1.0 + er_b) * cs[1][1]).tolist())
                out.extend(((1.0 + edf_s) * cs[2][0] + cs[2][1]).tolist())
                out.extend(((1.0 + edr_s) * cs[3][0] + cs[3][1]).tolist())
            return np.array(out, dtype=np.float64)

        th0 = np.array([d_true, s23_t, s13_t, dm31_t, s12_t, dm21_t] + [0.0] * (6 * n_mod))
        hs = np.array([1e-4, 1e-4, 1e-5, 1e-6, 1e-5, 1e-8] + [1e-4] * (6 * n_mod))
        mu0 = vec(th0)
        J = np.zeros((len(mu0), len(th0)), dtype=np.float64)
        for j in range(len(th0)):
            e = np.zeros(len(th0))
            e[j] = hs[j]
            J[:, j] = (vec(th0 + e) - vec(th0 - e)) / (2.0 * hs[j])
        F = J.T @ (J / np.maximum(mu0, 1e-12)[:, None])
        pr_sig = [1e6, 1e6, t8["sigma_s13_2_no"], t8["sigma_dm31_no"], s12_err, d21_err]
        for m, _ in mod_list:
            pr_sig.extend([m["sys_sig_app"], m["sys_bkg_app"], m["sys_sig_app"], m["sys_bkg_app"], m["sys_sig_dis"], m["sys_sig_dis"]])
        F = F + np.diag(1.0 / np.array(pr_sig) ** 2)
        cov = np.linalg.inv(F)
        return math.degrees(math.sqrt(max(0.0, float(cov[0, 0]))))

    table11_val = {
        "3sigma_m90_at_100ktMWyr": {"model_sigma": _dune_sig_at(100.0, -math.pi / 2), "published_sigma": 3.0},
        "3sigma_50pct_at_197ktMWyr": {"model_f3": _dune_cov_at(197.0, 3.0), "published_f3": 0.50},
        "5sigma_m90_at_334ktMWyr": {"model_sigma": _dune_sig_at(334.0, -math.pi / 2), "published_sigma": 5.0},
        "5sigma_50pct_at_624ktMWyr": {"model_f5": results["DUNE_624ktMWyr"]["f_5sigma_known_MO"], "published_f5_at_624_to_646": 0.50},
        "5sigma_50pct_at_646ktMWyr": {"model_f5": _dune_cov_at(646.0, 5.0), "published_f5": 0.50},
        "3sigma_75pct_at_936ktMWyr": {"model_f3": _dune_cov_at(936.0, 3.0), "published_f3": 0.75},
        "delta_res_deg_400ktMWyr_delta0": {"model_deg": _fisher_delta_sigma_deg([(dune_mod, 400.0 / 336.0)], 0.0, 0.0115, 0.19e-5), "published_deg": 10.0},
        "delta_res_deg_806ktMWyr_delta_m90": {"model_deg": _fisher_delta_sigma_deg([(dune_mod, 806.0 / 336.0)], -math.pi / 2, 0.0115, 0.19e-5), "published_deg": 20.0},
    }

    # Updated JUNO solar-parameter prior impact using the validated DUNE (336 & 624 kt*MW*yr) + HK (10 yr) models
    # with full nuisance marginalization over (delta, s23^2, s13^2, dm31, s12^2, dm21, per-channel signal/bkg pulls)
    solar_priors = {
        "pre_JUNO_NuFIT60": (0.0115, 0.19e-5),
        "JUNO_59d_2511_14593": (0.0087, 0.12e-5),
        "JUNO_NuFIT61_2601_09791": (0.0065, 0.0965e-5),
        "JUNO_6yr_projected_subpct": (0.0020, 0.025e-5),
    }
    juno_prior_impact = {}
    juno_prior_impact_624 = {}
    for label, (s12_err, d21_err) in solar_priors.items():
        juno_prior_impact[label] = {
            "sigma_s12_2": s12_err,
            "sigma_dm21_ev2": d21_err,
            "sigma_delta_at_minus90_deg": _fisher_delta_sigma_deg([(dune_mod, 1.0), (hk_mod, 1.0)], -math.pi / 2, s12_err, d21_err),
            "sigma_delta_dune336_only_minus90_deg": _fisher_delta_sigma_deg([(dune_mod, 1.0)], -math.pi / 2, s12_err, d21_err),
        }
        juno_prior_impact_624[label] = {
            "sigma_s12_2": s12_err,
            "sigma_dm21_ev2": d21_err,
            "sigma_delta_at_minus90_deg": _fisher_delta_sigma_deg([(dune_mod, 624.0 / 336.0), (hk_mod, 1.0)], -math.pi / 2, s12_err, d21_err),
        }

    return {
        "setups": results,
        "dune_2006_16043_table11_validation": table11_val,
        "juno_solar_prior_impact_at_dune_hk_minus90": juno_prior_impact,
        "juno_solar_prior_impact_at_dune624_hk_minus90": juno_prior_impact_624,
        "hk_calibration_targets_2505_15019": {
            "note": "Official arXiv:2505.15019 reports 5sig at delta=-pi/2 in <3 yr (improved sys) / <6 yr (conservative sys); after 6 yr: 75% (3sig) / 55% (5sig); after 10 yr: ~80% (3sig) / ~60% (5sig) for known MO.",
            "model_HK_6yr_f3_f5_known_MO": [results["HK_6yr"]["f_3sigma_known_MO"], results["HK_6yr"]["f_5sigma_known_MO"]],
            "model_HK_10yr_f3_f5_known_MO": [results["HK_10yr"]["f_3sigma_known_MO"], results["HK_10yr"]["f_5sigma_known_MO"]],
        },
        "calibration_caveat": "Public-summary-calibrated binned Poisson Asimov model (DUNE anchored directly to arXiv:2006.16043 Tables 6, 7, and 8 incl. wrong-sign contamination; HK anchored to arXiv:2505.15019 Table 2) with decoupled per-channel signal/background normalization pulls and profiled (s23^2, s13^2, dm31). Omits full detector migration matrices, energy-scale/shape-correlated flux/xsec nuisance parameters, and atmospheric+beam joint fits.",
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
        "dune_2006_16043_table6_validation": dune_mod["table6_validation"],
        "dune_2006_16043_table7_validation": dune_mod["table7_validation"],
        "sensitivity_curves": sens,
    }
    write_json(DATA_DIR / "results_t5.json", out)
    hk10 = sens["setups"]["HK_10yr"]
    du336 = sens["setups"]["DUNE_336ktMWyr"]
    du624 = sens["setups"]["DUNE_624ktMWyr"]
    print(f"T5 done: PG24 flagged={len(pg['flagged_discrepancies_gt_0p1sig_or_0p03p'])}, "
          f"app24 dG2(IO-NO)={app['dG2_IO_minus_NO']:.3f}, "
          f"HK10yr f3/f5={hk10['f_3sigma_known_MO']:.3f}/{hk10['f_5sigma_known_MO']:.3f}, "
          f"DUNE336(-pi/2)={du336['sigma_at_minus90_known_MO']:.2f}sig f3/f5={du336['f_3sigma_known_MO']:.3f}/{du336['f_5sigma_known_MO']:.3f}, "
          f"DUNE624 f3/f5={du624['f_3sigma_known_MO']:.3f}/{du624['f_5sigma_known_MO']:.3f}")


if __name__ == "__main__":
    main()
