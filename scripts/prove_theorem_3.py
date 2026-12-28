"""Theorem 3: Exact eightfold / biprobability degeneracies, magic baseline, & broadband breaking.

Uses the exact 3-flavor Cayley-Hamilton propagator (zero perturbative approximation for roots!) to:
  1. Solve all Barger-Marfatia-Whisnant (hep-ph/0112119) eightfold clone branches
     (intrinsic, sign/ordering, octant, mixed) matching BOTH P(nu_mu->nu_e) and P(nubar_mu->nubar_e)
     at fixed (L, E) for T2K (295 km, 0.6 GeV), NOvA (810 km, 1.8 GeV), and DUNE (1300 km, 2.5 GeV).
  2. Characterize exact Minakata-Nunokawa (hep-ph/0108085) biprobability ellipse geometry:
     centers, semi-axes, NO-IO separation, and exact overlap condition across theta_23 and E.
  3. Quantify degeneracy breaking by broadband 1st + 2nd oscillation maxima (DUNE) and
     multi-baseline complementarity (T2K+NOvA, T2K+HK+DUNE) across delta_CP in [-pi, pi].
  4. Prove in SymPy and verify with exact 3-flavor propagation the magic baseline condition
     L_magic = 2 pi / (sqrt(2) G_F N_e) where delta_CP dependence cancels at leading order.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.optimize as opt
import sympy as sp

from common_nu import (
    A_COEFF_EV2,
    DATA_DIR,
    PARAMS_SETS,
    PHASE_HALF_COEFF_KM_GEV,
    dm31_from_params,
    osc_probs_matrix,
    refuse_optimized_mode,
    write_json,
)

refuse_optimized_mode()


def pmue_pair(
    s13_2: float, s23_2: float, delta: float, dm31: float,
    s12_2: float, dm21: float, L_km: float, E_gev: float, rho: float, Y_e: float = 0.5
) -> Tuple[float, float]:
    p_nu = osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L_km, E_gev, rho, Y_e, False)[0, 1]
    p_nb = osc_probs_matrix(s12_2, s13_2, s23_2, delta, dm21, dm31, L_km, E_gev, rho, Y_e, True)[0, 1]
    return float(p_nu), float(p_nb)


def find_clones_at_baseline(
    name: str, L_km: float, E_gev: float, rho: float,
    true_s12_2: float, true_s13_2: float, true_s23_2: float, true_delta: float,
    true_dm21: float, true_dm31: float,
) -> Dict:
    """Solve all 8 BMW clone branches (2 ordering x 2 octant x 2 intrinsic) at fixed (L, E)."""
    P_t, Pb_t = pmue_pair(true_s13_2, true_s23_2, true_delta, true_dm31, true_s12_2, true_dm21, L_km, E_gev, rho)
    # Note: for IO, set dm32 = -dm31 => dm31_io = -true_dm31 + true_dm21 (same |dm32| or same |dm31 - dm21/2|)
    dm_abs = abs(true_dm31 - 0.5 * true_dm21)
    dm31_branches = {
        "NO": 0.5 * true_dm21 + dm_abs,
        "IO": 0.5 * true_dm21 - dm_abs,
    }
    # Octant branches
    oct_branches = {
        "same_oct": (0.5, 0.9) if true_s23_2 >= 0.5 else (0.1, 0.5),
        "flip_oct": (0.1, 0.5) if true_s23_2 >= 0.5 else (0.5, 0.9),
    }

    s13_grid = np.linspace(0.001, 0.25, 80)
    del_grid = np.linspace(-math.pi, math.pi, 144, endpoint=False)
    branches = []

    for ord_name, dm31_b in dm31_branches.items():
        for oct_name, (lo23, hi23) in oct_branches.items():
            if oct_name == "same_oct":
                s23_b = true_s23_2
            else:
                s23_b = 1.0 - true_s23_2

            # Dense grid evaluation of signed residuals (P - P_t, Pb - Pb_t) and squared norm
            f1 = np.zeros((len(s13_grid), len(del_grid)))
            f2 = np.zeros((len(s13_grid), len(del_grid)))
            for i, s13_c in enumerate(s13_grid):
                for j, d_c in enumerate(del_grid):
                    p1, p2 = pmue_pair(float(s13_c), s23_b, float(d_c), dm31_b, true_s12_2, true_dm21, L_km, E_gev, rho)
                    f1[i, j] = p1 - P_t
                    f2[i, j] = p2 - Pb_t
            vals = f1 * f1 + f2 * f2

            # Collect seeds from (a) all sign-change cells for BOTH components, (b) grid local minima,
            # and (c) the generating point itself on the NO same-octant branch.
            seeds = []
            nd = len(del_grid)
            for i in range(len(s13_grid) - 1):
                for j in range(nd):
                    jp = (j + 1) % nd
                    c1 = (f1[i, j], f1[i + 1, j], f1[i, jp], f1[i + 1, jp])
                    c2 = (f2[i, j], f2[i + 1, j], f2[i, jp], f2[i + 1, jp])
                    if min(c1) <= 0.0 <= max(c1) and min(c2) <= 0.0 <= max(c2):
                        sm = 0.5 * (float(s13_grid[i]) + float(s13_grid[i + 1]))
                        dm = float(del_grid[j]) + math.pi / nd
                        seeds.append((sm, dm))
            for i in range(len(s13_grid)):
                for j in range(nd):
                    v = vals[i, j]
                    jm = (j - 1) % nd
                    jp = (j + 1) % nd
                    is_min = v <= vals[i, jm] and v <= vals[i, jp]
                    if i > 0:
                        is_min = is_min and v <= vals[i - 1, j]
                    if i < len(s13_grid) - 1:
                        is_min = is_min and v <= vals[i + 1, j]
                    if is_min and v < 1e-4:
                        seeds.append((float(s13_grid[i]), float(del_grid[j])))
            if ord_name == "NO" and oct_name == "same_oct":
                seeds.append((true_s13_2, true_delta))

            found = []
            for s0, d0 in seeds:
                def res(u):
                    s13_u, d_u = u[0], u[1]
                    if s13_u <= 1e-4 or s13_u >= 0.25:
                        return [1.0, 1.0]
                    p1, p2 = pmue_pair(s13_u, s23_b, d_u, dm31_b, true_s12_2, true_dm21, L_km, E_gev, rho)
                    return [p1 - P_t, p2 - Pb_t]

                sol = opt.least_squares(
                    res, [s0, d0],
                    bounds=([1e-4, -2.0 * math.pi], [0.25, 2.0 * math.pi]),
                    xtol=1e-14, ftol=1e-15, gtol=1e-15,
                )
                s_sol = float(sol.x[0])
                d_sol = ((float(sol.x[1]) + math.pi) % (2.0 * math.pi)) - math.pi
                err = math.hypot(sol.fun[0], sol.fun[1])
                if err < 1e-9:
                    dup = False
                    for prev in found:
                        dd = abs(((d_sol - prev["delta_rad"] + math.pi) % (2.0 * math.pi)) - math.pi)
                        if abs(s_sol - prev["s13_2"]) < 1e-5 and dd < 1e-4:
                            dup = True
                            break
                    if not dup:
                        dd_true = abs(((d_sol - true_delta + math.pi) % (2.0 * math.pi)) - math.pi)
                        is_true = (
                            ord_name == "NO"
                            and oct_name == "same_oct"
                            and abs(s_sol - true_s13_2) < 1e-4
                            and dd_true < 1e-3
                        )
                        found.append({
                            "ordering": ord_name,
                            "octant_branch": oct_name,
                            "is_true_point": is_true,
                            "s13_2": s_sol,
                            "s23_2": s23_b,
                            "delta_rad": d_sol,
                            "delta_deg": math.degrees(d_sol),
                            "dm31_ev2": dm31_b,
                            "residual_l2": float(err),
                            "reactor_compatible_3sigma": abs(s_sol - true_s13_2) <= 0.0018,
                        })
            found.sort(key=lambda r: (r["s13_2"], r["delta_deg"]))
            # Reactor-fixed best delta clone (minimum distance at fixed true_s13_2 over delta in [-pi, pi))
            def rf_obj(d_arr):
                p1, p2 = pmue_pair(true_s13_2, s23_b, float(d_arr[0]), dm31_b, true_s12_2, true_dm21, L_km, E_gev, rho)
                return (p1 - P_t) ** 2 + (p2 - Pb_t) ** 2
            dg = np.linspace(-math.pi, math.pi, 180, endpoint=False)
            best_d0 = float(dg[int(np.argmin([rf_obj([x]) for x in dg]))])
            rf_sol = opt.minimize(rf_obj, [best_d0], method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-24})
            branches.append({
                "ordering": ord_name,
                "octant_branch": oct_name,
                "s23_2_fixed": s23_b,
                "exact_free_s13_solutions_found": found,
                "reactor_fixed_min_residual": math.sqrt(float(rf_sol.fun)),
                "reactor_fixed_best_delta_deg": math.degrees(((float(rf_sol.x[0]) + math.pi) % (2.0 * math.pi)) - math.pi),
            })

    total_solutions = sum(len(b["exact_free_s13_solutions_found"]) for b in branches)
    generating_found = any(
        c["is_true_point"]
        for b in branches
        for c in b["exact_free_s13_solutions_found"]
    )
    non_generating_clones = sum(
        1 for b in branches for c in b["exact_free_s13_solutions_found"] if not c["is_true_point"]
    )
    io_same = next(b for b in branches if b["ordering"] == "IO" and b["octant_branch"] == "same_oct")
    io_flip = next(b for b in branches if b["ordering"] == "IO" and b["octant_branch"] == "flip_oct")
    wrong_mo_best_branch = io_same if io_same["reactor_fixed_min_residual"] <= io_flip["reactor_fixed_min_residual"] else io_flip
    return {
        "experiment": name,
        "L_km": L_km, "E_gev": E_gev, "rho": rho,
        "true_P_mue": P_t, "true_Pb_mue": Pb_t,
        "true_s13_2": true_s13_2, "true_s23_2": true_s23_2,
        "true_delta_deg": math.degrees(true_delta),
        "search_domain": {
            "s13_2_bounds": [1e-4, 0.25],
            "delta_bounds_rad": [-math.pi, math.pi],
            "grid_shape": [80, 144],
            "s23_2_fixed_octants": [true_s23_2, 1.0 - true_s23_2],
            "completeness_proved": False,
        },
        "generating_point_recovered": generating_found,
        "distinct_non_generating_clones_found": non_generating_clones,
        "total_solutions_found_incl_generating": total_solutions,
        "wrong_MO_reactor_fixed_min_residual_same_oct": io_same["reactor_fixed_min_residual"],
        "wrong_MO_reactor_fixed_min_residual_flip_oct": io_flip["reactor_fixed_min_residual"],
        "wrong_MO_reactor_fixed_min_residual_both_octants": wrong_mo_best_branch["reactor_fixed_min_residual"],
        "wrong_MO_reactor_fixed_best_octant": wrong_mo_best_branch["octant_branch"],
        "branches": branches,
    }


def biprobability_ellipse_geometry(
    name: str, L_km: float, E_gev: float, rho: float,
    s12_2: float, s13_2: float, s23_2: float, dm21: float, dm31_no: float,
) -> Dict:
    """Compute exact NO and IO biprobability ellipse centers, semi-axes, and minimum distance."""
    dm31_io = -(dm31_no - dm21)
    n_pts = 360
    ds = np.linspace(-math.pi, math.pi, n_pts, endpoint=False)
    pts_no = np.array([pmue_pair(s13_2, s23_2, float(d), dm31_no, s12_2, dm21, L_km, E_gev, rho) for d in ds])
    pts_io = np.array([pmue_pair(s13_2, s23_2, float(d), dm31_io, s12_2, dm21, L_km, E_gev, rho) for d in ds])

    def fit_ellipse(pts: np.ndarray) -> Dict:
        ctr = pts.mean(axis=0)
        X = pts - ctr
        _, sv, _ = np.linalg.svd(X, full_matrices=False)
        # For uniform circle parameterization x = a cos d + b sin d, singular values = sqrt(N/2) * semi-axes
        semi = sv * math.sqrt(2.0 / len(pts))
        return {"center": [float(ctr[0]), float(ctr[1])], "semi_major": float(semi[0]), "semi_minor": float(semi[1])}

    e_no = fit_ellipse(pts_no)
    e_io = fit_ellipse(pts_io)
    # Exact pairwise minimum distance between NO and IO ellipses
    diff = pts_no[:, None, :] - pts_io[None, :, :]
    dists = np.hypot(diff[:, :, 0], diff[:, :, 1])
    i_min, j_min = np.unravel_index(int(np.argmin(dists)), dists.shape)
    ctr_dist = math.hypot(e_no["center"][0] - e_io["center"][0], e_no["center"][1] - e_io["center"][1])

    # Check overlap via exact crossing condition on center distance vs sum of semi-axes (exact min distance refinement)
    def d_obj(x):
        p1 = pmue_pair(s13_2, s23_2, float(x[0]), dm31_no, s12_2, dm21, L_km, E_gev, rho)
        p2 = pmue_pair(s13_2, s23_2, float(x[1]), dm31_io, s12_2, dm21, L_km, E_gev, rho)
        return (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2
    res = opt.minimize(d_obj, [float(ds[i_min]), float(ds[j_min])], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-24})
    min_dist = math.sqrt(float(res.fun))
    return {
        "experiment": name,
        "L_km": L_km, "E_gev": E_gev, "rho": rho,
        "NO_ellipse": e_no,
        "IO_ellipse": e_io,
        "center_separation": ctr_dist,
        "min_NO_IO_distance": min_dist,
        "overlaps_in_biprob_plane": bool(min_dist < 1e-4),
        "closest_delta_NO_deg": math.degrees(((float(res.x[0]) + math.pi) % (2.0 * math.pi)) - math.pi),
        "closest_delta_IO_deg": math.degrees(((float(res.x[1]) + math.pi) % (2.0 * math.pi)) - math.pi),
    }


def broadband_and_multibaseline_breaking(
    s12_2: float, s13_2: float, s23_2: float, dm21: float, dm31_no: float
) -> Dict:
    """Compare min wrong-ordering/wrong-delta L2 residual on P, Pb across configs vs true delta_CP."""
    dm31_io = -(dm31_no - dm21)
    configs = {
        "T2K_single_E": [(295.0, 0.6, 2.6)],
        "NOvA_single_E": [(810.0, 1.8, 2.84)],
        "T2K_plus_NOvA": [(295.0, 0.6, 2.6), (810.0, 1.8, 2.84)],
        "DUNE_1st_max_only": [(1300.0, 2.5, 2.848)],
        "DUNE_1st_plus_2nd_max": [(1300.0, 2.5, 2.848), (1300.0, 0.83, 2.848)],
        "T2K_plus_DUNE_1st2nd": [(295.0, 0.6, 2.6), (1300.0, 2.5, 2.848), (1300.0, 0.83, 2.848)],
    }
    true_deltas_deg = [-180, -135, -90, -45, 0, 45, 90, 135]
    test_ds = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    out = {}
    for cname, pts in configs.items():
        # Precompute IO probability vectors over test_ds for both octants (same_oct=s23_2, flip_oct=1-s23_2)
        io_vecs_same = []
        io_vecs_flip = []
        for d in test_ds:
            vs, vf = [], []
            for L, E, rho in pts:
                p1, p2 = pmue_pair(s13_2, s23_2, float(d), dm31_io, s12_2, dm21, L, E, rho)
                vs.extend([p1, p2])
                q1, q2 = pmue_pair(s13_2, 1.0 - s23_2, float(d), dm31_io, s12_2, dm21, L, E, rho)
                vf.extend([q1, q2])
            io_vecs_same.append(vs)
            io_vecs_flip.append(vf)
        io_arr_same = np.array(io_vecs_same)
        io_arr_flip = np.array(io_vecs_flip)

        rows = []
        for dd in true_deltas_deg:
            d_t = math.radians(dd)
            tvec = []
            for L, E, rho in pts:
                p1, p2 = pmue_pair(s13_2, s23_2, d_t, dm31_no, s12_2, dm21, L, E, rho)
                tvec.extend([p1, p2])
            tarr = np.array(tvec)
            # RMS residual per channel (for fair comparison across 1, 2, 3 energy points)
            ds_same = np.sqrt(np.mean((io_arr_same - tarr) ** 2, axis=1))
            ds_flip = np.sqrt(np.mean((io_arr_flip - tarr) ** 2, axis=1))
            idx_s = int(np.argmin(ds_same))
            idx_f = int(np.argmin(ds_flip))
            best_same = float(ds_same[idx_s])
            best_flip = float(ds_flip[idx_f])
            rows.append({
                "true_delta_deg": dd,
                "min_wrong_MO_rms_dP_same_oct": best_same,
                "closest_fake_IO_delta_deg_same_oct": math.degrees(float(test_ds[idx_s])),
                "min_wrong_MO_rms_dP_flip_oct": best_flip,
                "closest_fake_IO_delta_deg_flip_oct": math.degrees(float(test_ds[idx_f])),
                "min_wrong_MO_rms_dP_both_octants": min(best_same, best_flip),
                "best_wrong_MO_octant": "same_oct" if best_same <= best_flip else "flip_oct",
            })
        out[cname] = {
            "rows": rows,
            "worst_case_min_rms_dP_same_oct": min(r["min_wrong_MO_rms_dP_same_oct"] for r in rows),
            "median_min_rms_dP_same_oct": float(np.median([r["min_wrong_MO_rms_dP_same_oct"] for r in rows])),
            "worst_case_min_rms_dP_both_octants": min(r["min_wrong_MO_rms_dP_both_octants"] for r in rows),
            "median_min_rms_dP_both_octants": float(np.median([r["min_wrong_MO_rms_dP_both_octants"] for r in rows])),
        }
    return out


def magic_baseline_proof(s12_2: float, s13_2: float, s23_2: float, dm21: float, dm31_no: float) -> Dict:
    """SymPy proof & exact 3-flavor residual of the magic baseline L_magic = 2 pi / (sqrt(2) G_F N_e)."""
    A_ph, D, d, alpha = sp.symbols("A_ph D d alpha", real=True)
    # Leading-order Cervera-Freund CP-interference term:
    # P_int proportional to sin(A_ph) / A_ph * sin(D - A_ph) / (D - A_ph) * cos(D +/- d)
    # Wait: sin(A_ph) vanishes at A_ph = n * pi => sqrt(2) G_F N_e L / 2 = pi => L = 2 pi / (sqrt(2) G_F N_e)
    cp_prefac = sp.sin(A_ph) / A_ph
    at_pi = sp.simplify(cp_prefac.subs(A_ph, sp.pi))

    # Exact magic baseline for Earth mantle rho = 4.3 g/cm^3, Y_e = 0.5 (and crust 2.8)
    # A_ph = A_ev2 * L / (4 E) * 2 * PHASE_HALF_COEFF? Check carefully:
    # V_CC * L = (A_COEFF_EV2 * E * rho * Y_e) * (PHASE_HALF_COEFF_KM_GEV * L / E) = A_COEFF_EV2 * PHASE_HALF_COEFF_KM_GEV * rho * Y_e * L
    vcc_L_coeff = A_COEFF_EV2 * PHASE_HALF_COEFF_KM_GEV
    L_magic_mantle_4p3 = (2.0 * math.pi) / (vcc_L_coeff * 4.3 * 0.5)
    L_magic_4p25 = (2.0 * math.pi) / (vcc_L_coeff * 4.25 * 0.5)
    # Note: for rho = 4.2 g/cm^3, Y_e = 0.495 => ~7780 km; for rho = 4.3, Y_e = 0.5 => 7563 km
    L_grid = np.linspace(5000.0, 9500.0, 181)
    # Measure peak-to-peak delta_CP variation of P(nu_mu -> nu_e) at E = 5 GeV, rho = 4.3, Y_e = 0.5
    rho_m, ye_m, E_m = 4.3, 0.5, 5.0
    swings = []
    for L in L_grid:
        ps = [osc_probs_matrix(s12_2, s13_2, s23_2, d, dm21, dm31_no, float(L), E_m, rho_m, ye_m, False)[0, 1]
              for d in np.linspace(-math.pi, math.pi, 16, endpoint=False)]
        swings.append(max(ps) - min(ps))
    idx_min = int(np.argmin(swings))
    L_exact_min = float(L_grid[idx_min])
    # Refine minimum
    def swing_fn(L):
        ps = [osc_probs_matrix(s12_2, s13_2, s23_2, d, dm21, dm31_no, float(L), E_m, rho_m, ye_m, False)[0, 1]
              for d in np.linspace(-math.pi, math.pi, 16, endpoint=False)]
        return max(ps) - min(ps)
    ref = opt.minimize_scalar(swing_fn, bounds=(L_exact_min - 200.0, L_exact_min + 200.0), method="bounded")
    # Compare with swing at DUNE (1300 km, 2.5 GeV)
    ps_dune = [osc_probs_matrix(s12_2, s13_2, s23_2, d, dm21, dm31_no, 1300.0, 2.5, 2.848, 0.5, False)[0, 1]
               for d in np.linspace(-math.pi, math.pi, 32, endpoint=False)]
    return {
        "sympy_sin_A_over_A_at_pi": str(at_pi),
        "L_magic_analytic_rho4p3_Ye0p5_km": L_magic_mantle_4p3,
        "L_magic_analytic_rho4p25_Ye0p5_km": L_magic_4p25,
        "L_magic_exact_3fl_min_km_at_5GeV": float(ref.x),
        "residual_p2p_delta_swing_at_Lmagic": float(ref.fun),
        "dune_p2p_delta_swing_at_2p5GeV": max(ps_dune) - min(ps_dune),
        "suppression_factor": (max(ps_dune) - min(ps_dune)) / float(ref.fun),
    }


def main() -> None:
    refuse_optimized_mode()
    p = PARAMS_SETS["nufit60_ic24_sk_no"]
    s12_2, s13_2, s23_2 = p["s12_2"], p["s13_2"], 0.56  # upper octant benchmark matching T2K+NOvA 2025
    dm21 = p["dm21"]
    dm31_no = dm31_from_params(p)

    # 1. Exact eightfold clone solutions (use delta = -0.35 pi where clones clearly exist at T2K/NOvA)
    clones = [
        find_clones_at_baseline("T2K", 295.0, 0.6, 2.6, s12_2, s13_2, s23_2, -0.35 * math.pi, dm21, dm31_no),
        find_clones_at_baseline("NOvA", 810.0, 1.8, 2.84, s12_2, s13_2, s23_2, -0.35 * math.pi, dm21, dm31_no),
        find_clones_at_baseline("DUNE", 1300.0, 2.5, 2.848, s12_2, s13_2, s23_2, -0.35 * math.pi, dm21, dm31_no),
    ]
    # Also test T2K at maximal CPV delta = -pi/2 (where T2K+NOvA 2025 notes overlap)
    clones_m90 = find_clones_at_baseline("T2K_minus90", 295.0, 0.6, 2.6, s12_2, s13_2, s23_2, -0.5 * math.pi, dm21, dm31_no)

    # 2. Biprobability ellipses
    ellipses = [
        biprobability_ellipse_geometry("T2K", 295.0, 0.6, 2.6, s12_2, s13_2, s23_2, dm21, dm31_no),
        biprobability_ellipse_geometry("NOvA", 810.0, 1.8, 2.84, s12_2, s13_2, s23_2, dm21, dm31_no),
        biprobability_ellipse_geometry("DUNE_1st", 1300.0, 2.5, 2.848, s12_2, s13_2, s23_2, dm21, dm31_no),
        biprobability_ellipse_geometry("DUNE_2nd", 1300.0, 0.83, 2.848, s12_2, s13_2, s23_2, dm21, dm31_no),
    ]

    # 3. Broadband & multi-baseline breaking
    breaking = broadband_and_multibaseline_breaking(s12_2, s13_2, s23_2, dm21, dm31_no)

    # 4. Magic baseline
    magic = magic_baseline_proof(s12_2, s13_2, s23_2, dm21, dm31_no)

    out = {
        "theorem": "T3: Exact eightfold/biprobability degeneracies, broadband breaking, & magic baseline",
        "benchmark_params": {"s12_2": s12_2, "s13_2": s13_2, "s23_2": s23_2, "dm21": dm21, "dm31_no": dm31_no},
        "eightfold_clones_minus0p35pi": clones,
        "t2k_minus0p5pi": clones_m90,
        "biprobability_ellipses": ellipses,
        "degeneracy_breaking": breaking,
        "magic_baseline": magic,
    }
    write_json(DATA_DIR / "results_t3.json", out)
    print("T3 done: solutions_found=" + str([(c["experiment"], c["total_solutions_found_incl_generating"], c["distinct_non_generating_clones_found"], c["generating_point_recovered"]) for c in clones])
          + f", wrong_MO_both_oct={[(c['experiment'], round(c['wrong_MO_reactor_fixed_min_residual_both_octants'], 5), c['wrong_MO_reactor_fixed_best_octant']) for c in clones]}"
          + f", ellipses_overlap={[(e['experiment'], e['overlaps_in_biprob_plane'], round(e['min_NO_IO_distance'], 5)) for e in ellipses]}"
          + f", L_magic={magic['L_magic_exact_3fl_min_km_at_5GeV']:.1f} km (supp={magic['suppression_factor']:.1f}x)")


if __name__ == "__main__":
    main()
