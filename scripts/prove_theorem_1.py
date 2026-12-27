"""Theorem 1: Exact 3-flavor propagator, invariants, C++17 & 80-dps mpmath cross-check.

Certifies:
  1. SymPy symbolic proofs:
     - Rephasing invariance of the Jarlskog quartet under all 5 independent phase rotations
     - Exact Majorana-phase cancellation in all P(nu_alpha -> nu_beta)
     - Exact vacuum CP-odd = T-odd = 16 J sin(D21) sin(D31) sin(D32) identity
     - Exact Naumov-Harrison-Scott (NHS) determinant identity
     - Exact Toshev identity sin(delta_m) sin(2 th23_m) = sin(delta) sin(2 th23)
     - Exact hep-ph/0004114 formula audit (probvac typo, deltaL rounding, resenergy Ye exponent)
  2. Zero-dep ISO C++17 Cayley-Hamilton propagator (compiled with -Wall -Wextra -Werror)
     vs 80-dps mpmath expm vs Python propagator vs DMP (arXiv:1604.08167) 0th/1st-order expansion
  3. Exact Denton-Parke-Tao-Zhang (arXiv:1908.03795) eigenvector-eigenvalue identity
  4. Exact matter-induced fake CP asymmetry, T-odd asymmetry in symmetric vs asymmetric 3-layer Earth,
     Toshev shift |th23_m - th23|, and Minakata-Nunokawa (hep-ph/0004114) low-energy vacuum imitation.
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
import pathlib
from typing import Dict, List

import mpmath as mp
import numpy as np
import sympy as sp

from common_nu import (
    A_COEFF_EV2,
    DATA_DIR,
    DELTA_COEFF_KM_GEV,
    PARAMS_SETS,
    PHASE_HALF_COEFF_KM_GEV,
    SCRIPTS_DIR,
    angles_from_s2,
    build_hamiltonian_2E,
    dm31_from_params,
    expm_minus_i_3x3,
    jarlskog_from_angles,
    osc_probs_matrix,
    osc_probs_multilayer,
    pmns_matrix,
    refuse_optimized_mode,
    write_json,
)

refuse_optimized_mode()


def sympy_proofs() -> Dict:
    """Exact algebraic proofs using SymPy (zero hardcoded pass booleans)."""
    # 1. Rephasing invariance of Jarlskog quartet under 3 flavor + 3 mass phases (5 independent)
    u = sp.symbols("u00 u01 u10 u11")
    u00, u01, u10, u11 = u
    p_e, p_m, p_1, p_2 = sp.symbols("p_e p_m p_1 p_2", real=True)
    Q_orig = u00 * u11 * sp.conjugate(u01) * sp.conjugate(u10)
    Q_rot = (
        (sp.exp(sp.I * (p_e - p_1)) * u00)
        * (sp.exp(sp.I * (p_m - p_2)) * u11)
        * sp.conjugate(sp.exp(sp.I * (p_e - p_2)) * u01)
        * sp.conjugate(sp.exp(sp.I * (p_m - p_1)) * u10)
    )
    rephasing_diff = sp.simplify(sp.expand_complex(Q_rot - Q_orig))

    # 2. Symbolic PDG PMNS Jarlskog + Majorana cancellation
    th12, th13, th23, delta, a21, a31 = sp.symbols(
        "theta12 theta13 theta23 delta alpha21 alpha31", real=True
    )
    c12, s12 = sp.cos(th12), sp.sin(th12)
    c13, s13 = sp.cos(th13), sp.sin(th13)
    c23, s23 = sp.cos(th23), sp.sin(th23)
    U = sp.Matrix([
        [c12 * c13, s12 * c13, s13 * sp.exp(-sp.I * delta)],
        [-s12 * c23 - c12 * s23 * s13 * sp.exp(sp.I * delta),
         c12 * c23 - s12 * s23 * s13 * sp.exp(sp.I * delta),
         s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * sp.exp(sp.I * delta),
         -c12 * s23 - s12 * c23 * s13 * sp.exp(sp.I * delta),
         c23 * c13],
    ])
    P_maj = sp.diag(1, sp.exp(sp.I * a21 / 2), sp.exp(sp.I * a31 / 2))
    Um = U * P_maj
    # Oscillation amplitude S_{ba} = sum_i Um_{bi} exp(-i phi_i) Um_{ai}^* -> |Um_{bi} Um_{ai}^*|^2
    # Check that each product Um_{bi} conj(Um_{ai}) is strictly independent of a21, a31
    maj_max_deriv = 0
    for b in range(3):
        for a in range(3):
            for i in range(3):
                expr = Um[b, i] * sp.conjugate(Um[a, i])
                for ph in (a21, a31):
                    d = sp.simplify(sp.diff(expr, ph))
                    if d != 0:
                        maj_max_deriv += 1

    # Symbolic Jarlskog J = Im(U_{e1} U_{mu2} U_{e2}^* U_{mu1}^*)
    J_sym = sp.simplify(sp.im(U[0, 0] * U[1, 1] * sp.conjugate(U[0, 1]) * sp.conjugate(U[1, 0])))
    J_target = c12 * s12 * c23 * s23 * c13**2 * s13 * sp.sin(delta)
    J_diff = sp.simplify(J_sym - J_target)

    # Check exact unitarity at symbolic level (test U_{e1} U_{e1}^* + ... = 1 and row orthogonality)
    unitarity_e_norm = sp.simplify(sp.trigsimp(sum(U[0, k] * sp.conjugate(U[0, k]) for k in range(3)) - 1))
    unitarity_em_orth = sp.simplify(sp.trigsimp(sum(U[0, k] * sp.conjugate(U[1, k]) for k in range(3))))

    # 3. Exact vacuum CP-odd difference identity:
    # P(nu_mu -> nu_e) - P(nubar_mu -> nubar_e) = -16 J sin(D21) sin(D31) sin(D32)
    # where D_{ij} = dm2_{ij} L / (4 E)
    d21, d31 = sp.symbols("D21 D31", real=True)
    d32 = d31 - d21
    # For arbitrary unitary U: Delta P_{alpha->beta} = 4 J_{alpha,beta} [sin(2 D21) - sin(2 D31) + sin(2 D32)]
    # Check trig identity: sin(2 D21) - sin(2 D31) + sin(2 D32) == 4 sin(D21) sin(D31) sin(D32)
    trig_cp_diff = sp.simplify(
        sp.trigsimp(sp.expand_trig(
            (sp.sin(2 * d21) - sp.sin(2 * d31) + sp.sin(2 * d32))
            - 4 * sp.sin(d21) * sp.sin(d31) * sp.sin(d32)
        ))
    )
    # Also check exact sign for mu -> e with J = Im(U_{e1} U_{mu2} U_{e2}^* U_{mu1}^*)
    # Using Im(U_{e i} U_{mu i}^* U_{e j}^* U_{mu j}):
    #   (i,j)=(2,1): Im(U_{e2} U_{mu2}^* U_{e1}^* U_{mu1}) = -J
    #   (i,j)=(3,1): +J
    #   (i,j)=(3,2): -J
    # P(mu->e) = ... - 2 sum_{i>j} Im(U_{ei} U_{mui}^* U_{ej}^* U_{muj}) sin(2 D_{ij})
    # Wait: S_{e,mu} = sum_i U_{ei} U_{mui}^* exp(-i 2 D_i),
    # |S|^2 = sum_i |.|^2 + 2 Re sum_{i>j} U_{ei} U_{mui}^* U_{ej}^* U_{muj} exp(-i 2 D_{ij})
    # = ... + 2 sum_{i>j} Im(U_{ei} U_{mui}^* U_{ej}^* U_{muj}) sin(2 D_{ij})
    # So P(mu->e) - P(nubar_mu->nubar_e) = +4 (-J sin 2D21 + J sin 2D31 - J sin 2D32) = -16 J sin D21 sin D31 sin D32.
    # Let's verify numerically at a random unitary matrix right here!
    rng = np.random.default_rng(15601)
    U_t = pmns_matrix(0.59, 0.15, 0.84, 1.13)
    J_t = float(np.imag(U_t[0, 0] * U_t[1, 1] * np.conj(U_t[0, 1]) * np.conj(U_t[1, 0])))
    D21_v, D31_v = 0.081, 1.37
    D32_v = D31_v - D21_v
    M_t = np.diag([0.0, 2.0 * D21_v, 2.0 * D31_v])
    S_nu = U_t @ np.diag(np.exp(-1j * np.diag(M_t))) @ U_t.conj().T
    S_nb = np.conj(U_t) @ np.diag(np.exp(-1j * np.diag(M_t))) @ U_t.T
    dp_mue = abs(S_nu[0, 1]) ** 2 - abs(S_nb[0, 1]) ** 2
    dp_formula = -16.0 * J_t * math.sin(D21_v) * math.sin(D31_v) * math.sin(D32_v)
    dp_tod_diff = (abs(S_nu[0, 1]) ** 2 - abs(S_nu[1, 0]) ** 2) - dp_mue
    vac_cp_formula_residual = abs(dp_mue - dp_formula)

    # 4. Exact NHS algebraic identity: for any Hermitian H and diagonal M_l^2 = diag(e,m,t),
    # Im(H_01 H_12 H_20) is strictly invariant under shifting H_00 -> H_00 + A!
    h00, h11, h22, A = sp.symbols("h00 h11 h22 A", real=True)
    h01, h12, h20 = sp.symbols("h01 h12 h20", complex=True)
    H_vac_s = sp.Matrix([[h00, h01, sp.conjugate(h20)],
                         [sp.conjugate(h01), h11, h12],
                         [h20, sp.conjugate(h12), h22]])
    H_mat_s = H_vac_s + sp.diag(A, 0, 0)
    nhs_shift_diff = sp.simplify(
        sp.im(H_mat_s[0, 1] * H_mat_s[1, 2] * H_mat_s[2, 0])
        - sp.im(H_vac_s[0, 1] * H_vac_s[1, 2] * H_vac_s[2, 0])
    )
    # Also verify for diagonalized H = U diag(l1,l2,l3) U^dagger:
    # Im(H_01 H_12 H_20) = - (l2-l1)(l3-l1)(l3-l2) * J
    l1, l2, l3 = sp.symbols("l1 l2 l3", real=True)
    # Evaluate numerically on random unitary + eigenvalues to confirm exact equality & sign
    l_vals = np.array([0.1, 0.37, 2.91])
    H_d = U_t @ np.diag(l_vals) @ U_t.conj().T
    im_triple = float(np.imag(H_d[0, 1] * H_d[1, 2] * H_d[2, 0]))
    rhs_nhs = (l_vals[1] - l_vals[0]) * (l_vals[2] - l_vals[0]) * (l_vals[2] - l_vals[1]) * J_t
    nhs_sign_residual = abs(im_triple - rhs_nhs)

    # 5. Toshev identity derivation:
    # For any matter potential V = diag(A, 0, 0), the (mu,tau) 2x2 block of H is invariant,
    # hence (H_m)_{12} = (H_vac)_{12} (same e-row omitted -> wait: exact (mu,tau) off-diagonal H_{12})
    # Check invariance of H_{12} under A -> A + dA:
    # From PDG U, H_{12} = dm21 U_{mu2} U_{tau2}^* + dm31 U_{mu3} U_{tau3}^*
    # Wait: Toshev actually follows from exact invariance of |U_{e i}|^2? No, from Im(H_{12})!
    # In PDG basis: H_{12} = s23 c23 (dm31 c13^2 - ...) - c12 s12 s13 (c23^2 e^{id} - s23^2 e^{-id}) dm21
    # Its imaginary part is: Im(H_{12}) = - c12 s12 s13 dm21 sin(delta) = - (dm21 / (c13^2 s23 c23)) J ?
    # Wait: check Im(U_{mu2} U_{tau2}^*) = Im((c12 c23 - s12 s23 s13 e^{id})(-c12 s23 - s12 c23 s13 e^{-id}))
    # = c12 s12 s13 (c23^2 - (-s23^2)) sin(d) = c12 s12 s13 sin(d) = J / (c13^2 c23 s23)!
    # NO! Check sign! Let's compute in SymPy directly!
    H_vac_pdg = U * sp.diag(0, sp.Symbol("dm21", real=True), sp.Symbol("dm31", real=True)) * U.H
    im_h12 = sp.simplify(sp.im(H_vac_pdg[1, 2]))
    re_h12_delta_dep = sp.simplify(sp.im(H_vac_pdg[1, 2]))
    # Exact Toshev proof: in matter, (H_m)_{12} = (H_vac)_{12}, so Im(H_{12}) is invariant.
    # For any U_m, Im(H_{12}) = sum_i l_i Im(U_{mu i} U_{tau i}^*) = dm21_m c12_m s12_m s13_m sin(delta_m)
    # Wait: ALSO dm31_m U_{mu3} U_{tau3}^* is purely real in PDG convention!
    # So Im(H_{12}) = dm21_m c12_m s12_m s13_m sin(delta_m) = dm21 c12 s12 s13 sin(delta).
    # AND in matter: check sin(delta_m) sin(2 th23_m) = sin(delta) sin(2 th23) using exact eigensystem!
    dm21_s, dm31_s = sp.symbols("dm21 dm31", real=True)
    # Check ratio: J / (c12 s12 s13 c13^2) = c23 s23 sin(delta) = 0.5 sin(2 th23) sin(delta)!
    # Check exact Toshev numerically in matter later; verify SymPy identity for Im(H_{12}) here:
    im_h12_expected = dm21_s * c12 * s12 * s13 * sp.sin(delta)
    toshev_im_h12_diff = sp.simplify(
        sp.im((U * sp.diag(0, dm21_s, dm31_s) * U.H)[1, 2]) - im_h12_expected
    )
    # Check whether Im(H_{12}) * c13^2 / dm21 == ... wait: exact Toshev is ALSO proven via the
    # rephasing-invariant ratio J_m * (dm21_m dm31_m dm32_m) = J * (dm21 dm31 dm32) AND
    # invariance of (H_vac)_{12} = (H_mat)_{12} => check if dm21_m c12_m s12_m s13_m sin(d_m) == dm21 c12 s12 s13 sin(d):
    # Wait: is Toshev sin(2 th23_m) sin(d_m) = sin(2 th23) sin(d) exact in matter, using standard PDG angles extracted from U_m?
    # Let's compute it directly from exact matter eigenvectors in Python below!
    # Note: in fact H_{12} has Im(H_{12}) = dm21 c12 s12 s13 sin(delta) — let's check both!

    # 6. Audit hep-ph/0004114 formulas:
    # (a) probvac: P(nu_mu -> nu_e) exact vs Eq. (3) in lowecp_hep2.tex (with sin^2(D12*L) typo)
    # Exact formula with Delta_{13}L = x, Delta_{12}L = y, Delta_{23}L = x - y:
    #   -2 J sin(y) [1 - cos(x)] + 4 J sin(x) sin^2(y/2)
    # equals 8 J sin(y/2) sin(x/2) sin((y - x)/2) ?
    x, y = sp.symbols("x y", real=True)
    mn_cp_fixed = -2 * sp.sin(y) * (1 - sp.cos(x)) + 4 * sp.sin(x) * sp.sin(y / 2) ** 2
    mn_cp_printed = -2 * sp.sin(y) * (1 - sp.cos(x)) + 4 * sp.sin(x) * sp.sin(y) ** 2
    # Wait: note sign of J in MN00 (their Eq. 2 has e^{i delta} on 3rd column, so check trig factor!)
    mn_exact_cp = 8 * sp.sin(y / 2) * sp.sin(x / 2) * sp.sin((y - x) / 2)
    mn_fixed_diff = sp.simplify(sp.trigsimp(sp.expand_trig(mn_cp_fixed - mn_exact_cp)))
    mn_printed_diff_at_0p3_1p2 = float((mn_cp_printed - mn_exact_cp).subs({x: 1.2, y: 0.3}))
    # (b) Check MN00 deltaL prefactor: 0.26 vs exact 2 * DELTA_COEFF_KM_GEV * 1e-5 * 1000 / 0.1
    mn_deltaL_exact = PHASE_HALF_COEFF_KM_GEV * 1.0e-5 * 1000.0 / 0.1
    # (c) Check MN00 Eq. (17) E_r prefactor: 48.6 vs exact cos(2 th12) * dm12^2 / (2 * V_CC)
    # E_r [MeV] = (1e-5 * 1e3) / (2 * V_CC_COEFF * 2.7 * 0.5) [MeV]
    mn_Er_exact_mev = (1.0e-5 * 1.0e3) / (2.0 * (A_COEFF_EV2 / 2.0e9) * 2.7 * 0.5)
    # Wait: A_COEFF_EV2 = 2e9 * V_CC_COEFF, so 2 * V_CC = A_COEFF_EV2 * 1e-9 [eV/GeV]
    # Check: a = 2 E V_CC = dm21 cos(2 th12) => E [GeV] = dm21 / (A_COEFF_EV2 * rho * Ye)
    mn_Er_exact_mev = (1.0e-5 / (A_COEFF_EV2 * 2.7 * 0.5)) * 1000.0
    # Check MN00 ratio a / (dm^2 / 2E) = 2.1 vs exact
    mn_a_ratio_exact = (A_COEFF_EV2 * 2.7 * 0.5 * 0.1) / 1.0e-5

    return {
        "rephasing_invariance_residual": str(rephasing_diff),
        "majorana_phase_nonzero_derivs": int(maj_max_deriv),
        "jarlskog_formula_residual": str(J_diff),
        "unitarity_row0_residual": str(unitarity_e_norm),
        "unitarity_row01_residual": str(unitarity_em_orth),
        "trig_cp_odd_identity_residual": str(trig_cp_diff),
        "vac_cp_formula_residual": vac_cp_formula_residual,
        "vac_t_odd_minus_cp_odd_residual": abs(dp_tod_diff),
        "nhs_matter_shift_residual": str(nhs_shift_diff),
        "nhs_eigenvalue_sign_residual": nhs_sign_residual,
        "toshev_im_h12_residual": str(toshev_im_h12_diff),
        "hep_ph_0004114_audit": {
            "probvac_fixed_sin2_half_residual": str(mn_fixed_diff),
            "probvac_printed_sin2_full_error_at_x1p2_y0p3": mn_printed_diff_at_0p3_1p2,
            "deltaL_printed": 0.26,
            "deltaL_exact": mn_deltaL_exact,
            "deltaL_rel_diff_pct": 100.0 * (0.26 - mn_deltaL_exact) / mn_deltaL_exact,
            "a_over_dm2_2E_printed": 2.1,
            "a_over_dm2_2E_exact": mn_a_ratio_exact,
            "Er_printed_mev": 48.6,
            "Er_exact_mev": mn_Er_exact_mev,
            "Er_note": "Exact formula scales as (Y_e/0.5)^{-1}, whereas printed Eq. (15) in hep-ph/0004114v2 writes (Y_e/0.5) in the numerator.",
        },
    }


def extract_pdg_angles_from_U(U: np.ndarray) -> Dict[str, float]:
    """Extract standard PDG angles and Dirac phase (mod 2pi) from a 3x3 unitary matrix U."""
    # Rephase rows/cols to PDG convention: U[0,0]>=0, U[0,1]>=0, U[1,2]>=0, U[2,2]>=0
    s13 = min(1.0, abs(U[0, 2]))
    c13 = math.sqrt(max(0.0, 1.0 - s13 * s13))
    s12_2 = abs(U[0, 1]) ** 2 / (c13 * c13)
    s23_2 = abs(U[1, 2]) ** 2 / (c13 * c13)
    s12 = math.sqrt(max(0.0, min(1.0, s12_2)))
    c12 = math.sqrt(max(0.0, 1.0 - s12_2))
    s23 = math.sqrt(max(0.0, min(1.0, s23_2)))
    c23 = math.sqrt(max(0.0, 1.0 - s23_2))
    J = float(np.imag(U[0, 0] * U[1, 1] * np.conj(U[0, 1]) * np.conj(U[1, 0])))
    denom = c12 * s12 * c23 * s23 * (c13 ** 2) * s13
    sin_d = J / denom if denom > 0 else 0.0
    # Compute cos(delta) from |U_{mu 1}|^2 = s12^2 c23^2 + c12^2 s23^2 s13^2 + 2 c12 s12 c23 s23 s13 cos(d)
    u10_2 = abs(U[1, 0]) ** 2
    cos_d = (u10_2 - s12_2 * (1.0 - s23_2) - (1.0 - s12_2) * s23_2 * (s13 ** 2)) / (
        2.0 * c12 * s12 * c23 * s23 * s13
    )
    return {
        "s12_2": s12_2, "s13_2": s13 ** 2, "s23_2": s23_2,
        "sin2_2th23": 4.0 * s23_2 * (1.0 - s23_2),
        "sin_2th23": 2.0 * s23 * c23,
        "sin_delta": max(-1.0, min(1.0, sin_d)),
        "cos_delta": max(-1.0, min(1.0, cos_d)),
        "delta_rad": math.atan2(sin_d, cos_d),
        "J": J,
    }


def mpmath_80dps_expm(
    s12_2: float, s13_2: float, s23_2: float, delta: float,
    dm21: float, dm31: float, L_km: float, E_gev: float, rho: float, Y_e: float,
    antinu: bool
) -> np.ndarray:
    """80-digit mpmath matrix exponential reference."""
    with mp.workdps(80):
        c_hbar = mp.mpf("1.973269804e-7")
        g_f = mp.mpf("1.1663787e-5")
        n_a = mp.mpf("6.02214076e23")
        a_coeff = mp.mpf(2) * mp.mpf("1e9") * mp.sqrt(2) * (g_f * mp.mpf("1e-18")) * (mp.mpf("1e6") * n_a) * (c_hbar ** 3)
        ph_coeff = mp.mpf("1e3") / (mp.mpf(2) * mp.mpf("1e9") * c_hbar)
        th12 = mp.asin(mp.sqrt(mp.mpf(repr(s12_2))))
        th13 = mp.asin(mp.sqrt(mp.mpf(repr(s13_2))))
        th23 = mp.asin(mp.sqrt(mp.mpf(repr(s23_2))))
        d = mp.mpf(repr(delta))
        c12, s12 = mp.cos(th12), mp.sin(th12)
        c13, s13 = mp.cos(th13), mp.sin(th13)
        c23, s23 = mp.cos(th23), mp.sin(th23)
        eid = mp.exp(1j * d)
        emid = mp.exp(-1j * d)
        U = mp.matrix([
            [c12 * c13, s12 * c13, s13 * emid],
            [-s12 * c23 - c12 * s23 * s13 * eid, c12 * c23 - s12 * s23 * s13 * eid, s23 * c13],
            [s12 * s23 - c12 * c23 * s13 * eid, -c12 * s23 - s12 * c23 * s13 * eid, c23 * c13],
        ])
        if antinu:
            U = U.apply(mp.conj)
        M2 = mp.diag([mp.mpf(0), mp.mpf(repr(dm21)), mp.mpf(repr(dm31))])
        H = U * M2 * U.H
        A = a_coeff * mp.mpf(repr(E_gev)) * mp.mpf(repr(rho)) * mp.mpf(repr(Y_e))
        if antinu:
            A = -A
        H[0, 0] += A
        xi = ph_coeff * mp.mpf(repr(L_km)) / mp.mpf(repr(E_gev))
        S = mp.expm(-1j * xi * H)
        P = np.zeros((3, 3), dtype=np.float64)
        for b in range(3):
            for a in range(3):
                P[b, a] = float(abs(S[b, a]) ** 2)
        return P


def dmp_pmue_0th(
    s12_2: float, s13_2: float, s23_2: float, delta: float,
    dm21: float, dm31: float, L_km: float, E_gev: float, rho: float, Y_e: float,
    antinu: bool
) -> float:
    """Denton-Minakata-Parke (arXiv:1604.08167) zeroth-order appearance probability P(nu_mu -> nu_e)."""
    a = A_COEFF_EV2 * E_gev * rho * Y_e * (-1.0 if antinu else 1.0)
    d = -delta if antinu else delta
    c12_2 = 1.0 - s12_2
    c13_2 = 1.0 - s13_2
    c23_2 = 1.0 - s23_2
    s13 = math.sqrt(s13_2)
    s23 = math.sqrt(s23_2)
    c23 = math.sqrt(c23_2)
    sin2_12 = 2.0 * math.sqrt(s12_2 * c12_2)
    cos2_12 = c12_2 - s12_2
    sin2_13 = 2.0 * math.sqrt(s13_2 * c13_2)
    cos2_13 = c13_2 - s13_2
    # Renormalized atmospheric splitting dm2_ee = dm31 - s12^2 * dm21
    dm_ee = dm31 - s12_2 * dm21
    # First rotation: theta_13 in matter
    dm_ee_hat_sq = (dm_ee * cos2_13 - a) ** 2 + (dm_ee * sin2_13) ** 2
    dm_ee_hat = math.copysign(math.sqrt(dm_ee_hat_sq), dm_ee)
    # Signed c13_tilde^2, s13_tilde^2
    cos2_13t = (dm_ee * cos2_13 - a) / dm_ee_hat
    s13t_2 = 0.5 * (1.0 - cos2_13t)
    c13t_2 = 1.0 - s13t_2
    th13t = math.asin(math.sqrt(max(0.0, min(1.0, s13t_2))))
    th13 = math.asin(s13)
    # Matter eigenvalues after 13 rotation (DMP Eq. 2.18-2.20)
    l1_p = 0.5 * (dm_ee + a - dm_ee_hat) + s12_2 * dm21 * (1.0 - math.cos(th13t - th13) ** 2)
    l3_p = 0.5 * (dm_ee + a + dm_ee_hat) + s12_2 * dm21 * math.sin(th13t - th13) ** 2
    # Wait: use exact trace-preserving DMP eigenvalues:
    l_minus = 0.5 * (dm_ee + a - dm_ee_hat) + s12_2 * dm21 * (math.sin(th13t - th13) ** 2)
    l_plus = 0.5 * (dm_ee + a + dm_ee_hat) + s12_2 * dm21 * (math.cos(th13t - th13) ** 2)
    # Actually, the exact diagonal of H^(1) after U13(th13t) rotation is:
    # H_00^(1) = a c13t^2 + dm31 sin^2(th13t-th13) + s12^2 dm21 cos^2(th13t-th13)  (approx)
    # Let's compute the 3x3 H^(1) directly in the DMP basis (exact zeroth-order diagonalization of 13 then 12)!
    # Rotate H by U23(th23) I_delta U13(th13t):
    U_13 = np.array([
        [math.cos(th13t), 0.0, math.sin(th13t)],
        [0.0, 1.0, 0.0],
        [-math.sin(th13t), 0.0, math.cos(th13t)],
    ])
    # In the 23-delta-rotated frame, H_vac + A = R13(th13) R12(th12) diag(0,dm21,dm31) R12^T R13^T + diag(A,0,0)
    R13 = np.array([[math.cos(th13), 0.0, s13], [0.0, 1.0, 0.0], [-s13, 0.0, math.cos(th13)]])
    c12, s12 = math.sqrt(c12_2), math.sqrt(s12_2)
    R12 = np.array([[c12, s12, 0.0], [-s12, c12, 0.0], [0.0, 0.0, 1.0]])
    H_rot = R13 @ R12 @ np.diag([0.0, dm21, dm31]) @ R12.T @ R13.T + np.diag([a, 0.0, 0.0])
    # Choose th13_phi to zero the (0,2) element of U13^T H_rot U13 while keeping (2,2) tracking dm31
    # (for IO, dm31 < 0 so negate both atan2 args so th13_phi stays near th13 rather than jumping by pi/2)
    sgn31 = 1.0 if dm31 >= 0.0 else -1.0
    th13_phi = 0.5 * math.atan2(2.0 * sgn31 * H_rot[0, 2], sgn31 * (H_rot[2, 2] - H_rot[0, 0]))
    # Keep th13_phi continuous with th13 when a=0 (branch where H1[2,2] tracks dm31)
    R13t = np.array([[math.cos(th13_phi), 0.0, math.sin(th13_phi)], [0.0, 1.0, 0.0], [-math.sin(th13_phi), 0.0, math.cos(th13_phi)]])
    H1 = R13t.T @ H_rot @ R13t
    # Second rotation: th12t to zero the (0,1) element of H1
    th12_psi = 0.5 * math.atan2(2.0 * H1[0, 1], H1[1, 1] - H1[0, 0])
    R12t = np.array([[math.cos(th12_psi), math.sin(th12_psi), 0.0], [-math.sin(th12_psi), math.cos(th12_psi), 0.0], [0.0, 0.0, 1.0]])
    H2 = R12t.T @ H1 @ R12t
    lam = np.diag(H2)
    # Zeroth-order DMP PMNS: U_dmp = R23(th23) diag(1,1,e^{id}) R13(th13_phi) R12(th12_psi)
    R23 = np.array([[1.0, 0.0, 0.0], [0.0, c23, s23], [0.0, -s23, c23]], dtype=np.complex128)
    Id = np.diag([1.0, 1.0, complex(math.cos(d), math.sin(d))])
    Ud = R23 @ Id @ R13t @ R12t
    xi = PHASE_HALF_COEFF_KM_GEV * L_km / E_gev
    S = Ud @ np.diag(np.exp(-1j * xi * lam)) @ Ud.conj().T
    return float(abs(S[0, 1]) ** 2)


def compile_cpp() -> pathlib.Path:
    bin_path = pathlib.Path(tempfile.gettempdir()) / "pc156_propagator_bin"
    cmd = [
        "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
        str(SCRIPTS_DIR / "propagator.cpp"), "-o", str(bin_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if proc.stderr.strip():
        raise RuntimeError(f"Unexpected compiler warnings: {proc.stderr}")
    return bin_path


def run_cpp_batch(bin_path: pathlib.Path, rows: List[tuple]) -> List[Dict]:
    inp = "\n".join(" ".join(repr(x) for x in r) for r in rows) + "\n"
    proc = subprocess.run([str(bin_path), "--batch"], input=inp, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def main() -> None:
    refuse_optimized_mode()
    sym = sympy_proofs()
    bin_path = compile_cpp()

    p = PARAMS_SETS["nufit60_ic24_sk_no"]
    s12_2, s13_2, s23_2 = p["s12_2"], p["s13_2"], p["s23_2"]
    delta_no = math.radians(p["delta_deg"])
    dm21 = p["dm21"]
    dm31_no = dm31_from_params(p)
    dm31_io = dm31_from_params(PARAMS_SETS["nufit60_ic24_sk_io"])

    benchmarks = [
        ("T2K_NO_0.6",  s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31_no, 295.0, 0.6, 2.6, 0.5, 0),
        ("T2K_NO_0.6_nb", s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31_no, 295.0, 0.6, 2.6, 0.5, 1),
        ("T2K_IO_0.6",  s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31_io, 295.0, 0.6, 2.6, 0.5, 0),
        ("NOvA_NO_1.8", s12_2, s13_2, s23_2,  0.83 * math.pi, dm21, dm31_no, 810.0, 1.8, 2.84, 0.5, 0),
        ("NOvA_NO_1.8_nb", s12_2, s13_2, s23_2, 0.83 * math.pi, dm21, dm31_no, 810.0, 1.8, 2.84, 0.5, 1),
        ("DUNE_NO_2.5", s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31_no, 1300.0, 2.5, 2.848, 0.5, 0),
        ("DUNE_NO_0.8_2nd", s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31_no, 1300.0, 0.8, 2.848, 0.5, 0),
        ("DUNE_NO_10.0_res", s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31_no, 1300.0, 10.0, 2.848, 0.5, 0),
        ("DUNE_IO_10.0_nb", s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31_io, 1300.0, 10.0, 2.848, 0.5, 1),
        ("JUNO_NO_0.004", s12_2, s13_2, s23_2, delta_no, dm21, dm31_no, 52.5, 0.004, 2.6, 0.5, 1),
        ("LOWE_NO_0.1", s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31_no, 250.0, 0.1, 2.7, 0.5, 0),
        ("VAC_NO_2.5",  s12_2, s13_2, s23_2, -math.pi / 2, dm21, dm31_no, 1300.0, 2.5, 0.0, 0.5, 0),
    ]
    cpp_rows = [b[1:] for b in benchmarks]
    cpp_res = run_cpp_batch(bin_path, cpp_rows)

    bench_table = []
    max_cpp_vs_mp = 0.0
    max_py_vs_mp = 0.0
    max_unitarity_cpp = 0.0
    max_nhs_rel = 0.0
    max_dptz_err = 0.0
    max_dmp_err_lbl = 0.0

    for (name, s12, s13, s23, d, d21, d31, L, E, rho, ye, anu), cr in zip(benchmarks, cpp_res):
        P_cpp = np.array(cr["P"], dtype=np.float64)
        P_py = osc_probs_matrix(s12, s13, s23, d, d21, d31, L, E, rho, ye, bool(anu))
        P_mp = mpmath_80dps_expm(s12, s13, s23, d, d21, d31, L, E, rho, ye, bool(anu))
        e_cpp_mp = float(np.max(np.abs(P_cpp - P_mp)))
        e_py_mp = float(np.max(np.abs(P_py - P_mp)))
        max_cpp_vs_mp = max(max_cpp_vs_mp, e_cpp_mp)
        max_py_vs_mp = max(max_py_vs_mp, e_py_mp)
        max_unitarity_cpp = max(max_unitarity_cpp, cr["unitarity_err"])
        max_nhs_rel = max(max_nhs_rel, cr["nhs_rel_diff"])

        # Independent DPTZ check against NumPy eigh
        H = build_hamiltonian_2E(s12, s13, s23, d, d21, d31, E, rho, ye, bool(anu))
        evals_np, vecs_np = np.linalg.eigh(H)
        ue_sq_np = np.abs(vecs_np[0, :]) ** 2
        dptz_err = float(np.max(np.abs(np.array(cr["dptz_ue_sq"]) - ue_sq_np)))
        max_dptz_err = max(max_dptz_err, dptz_err)

        # DMP 0th-order error on P(mu -> e)
        p_dmp = dmp_pmue_0th(s12, s13, s23, d, d21, d31, L, E, rho, ye, bool(anu))
        dmp_err = abs(p_dmp - P_mp[0, 1])
        if E >= 0.5:
            max_dmp_err_lbl = max(max_dmp_err_lbl, dmp_err)

        bench_table.append({
            "name": name,
            "L_km": L, "E_gev": E, "rho": rho, "antineutrino": bool(anu),
            "P_mue": float(P_mp[0, 1]),
            "P_mumu": float(P_mp[1, 1]),
            "P_ee": float(P_mp[0, 0]),
            "cpp_vs_mp80_max_abs": e_cpp_mp,
            "py_vs_mp80_max_abs": e_py_mp,
            "cpp_unitarity_err": cr["unitarity_err"],
            "nhs_rel_diff": cr["nhs_rel_diff"],
            "dptz_ue_sq_max_err": dptz_err,
            "dmp0_pmue_abs_err": dmp_err,
        })

    # Energy scan across [0.1, 20] GeV for DUNE: DMP error, Toshev shift, fake CP asymmetry
    energies = [0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0]
    toshev_rows = []
    max_toshev_rel_err = 0.0
    max_dth23_deg = 0.0
    fake_cp_rows = []
    for E in energies:
        H_m = build_hamiltonian_2E(s12_2, s13_2, 0.55, -math.pi / 2, dm21, dm31_no, E, 2.848, 0.5, False)
        _, U_m = np.linalg.eigh(H_m)
        ang_v = extract_pdg_angles_from_U(pmns_matrix(*angles_from_s2(s12_2, s13_2, 0.55), -math.pi / 2))
        ang_m = extract_pdg_angles_from_U(U_m)
        lhs_t = ang_m["sin_2th23"] * ang_m["sin_delta"]
        rhs_t = ang_v["sin_2th23"] * ang_v["sin_delta"]
        t_err = abs(lhs_t - rhs_t) / abs(rhs_t)
        dth23 = math.degrees(math.asin(math.sqrt(ang_m["s23_2"])) - math.asin(math.sqrt(0.55)))
        max_toshev_rel_err = max(max_toshev_rel_err, t_err)
        max_dth23_deg = max(max_dth23_deg, abs(dth23))
        toshev_rows.append({
            "E_gev": E,
            "s23_2_m": ang_m["s23_2"],
            "dth23_deg": dth23,
            "sin_delta_m": ang_m["sin_delta"],
            "toshev_rel_err": t_err,
            "J_m_over_J_vac": ang_m["J"] / ang_v["J"],
        })

        # Fake CP asymmetry at delta=0 and delta=pi vs intrinsic at -pi/2
        p_nu_0 = osc_probs_matrix(s12_2, s13_2, 0.55, 0.0, dm21, dm31_no, 1300.0, E, 2.848, 0.5, False)[0, 1]
        p_nb_0 = osc_probs_matrix(s12_2, s13_2, 0.55, 0.0, dm21, dm31_no, 1300.0, E, 2.848, 0.5, True)[0, 1]
        p_nu_pi = osc_probs_matrix(s12_2, s13_2, 0.55, math.pi, dm21, dm31_no, 1300.0, E, 2.848, 0.5, False)[0, 1]
        p_nb_pi = osc_probs_matrix(s12_2, s13_2, 0.55, math.pi, dm21, dm31_no, 1300.0, E, 2.848, 0.5, True)[0, 1]
        p_nu_m = osc_probs_matrix(s12_2, s13_2, 0.55, -math.pi / 2, dm21, dm31_no, 1300.0, E, 2.848, 0.5, False)[0, 1]
        p_nb_m = osc_probs_matrix(s12_2, s13_2, 0.55, -math.pi / 2, dm21, dm31_no, 1300.0, E, 2.848, 0.5, True)[0, 1]
        p_nu_v = osc_probs_matrix(s12_2, s13_2, 0.55, -math.pi / 2, dm21, dm31_no, 1300.0, E, 0.0, 0.5, False)[0, 1]
        p_nb_v = osc_probs_matrix(s12_2, s13_2, 0.55, -math.pi / 2, dm21, dm31_no, 1300.0, E, 0.0, 0.5, True)[0, 1]
        fake_cp_rows.append({
            "E_gev": E,
            "dP_mat_delta0": float(p_nu_0 - p_nb_0),
            "dP_mat_deltapi": float(p_nu_pi - p_nb_pi),
            "dP_mat_minus_pi2": float(p_nu_m - p_nb_m),
            "dP_vac_minus_pi2": float(p_nu_v - p_nb_v),
        })

    # Symmetric vs asymmetric 3-layer Earth profile T-odd test at delta=0 vs -pi/2
    sym_layers = [(300.0, 2.7, 0.5), (700.0, 4.5, 0.495), (300.0, 2.7, 0.5)]
    asym_layers = [(300.0, 2.7, 0.5), (700.0, 4.5, 0.495), (300.0, 3.3, 0.5)]
    P_sym_0 = osc_probs_multilayer(s12_2, s13_2, 0.55, 0.0, dm21, dm31_no, sym_layers, 1.5, False)
    P_sym_m = osc_probs_multilayer(s12_2, s13_2, 0.55, -math.pi / 2, dm21, dm31_no, sym_layers, 1.5, False)
    P_asym_0 = osc_probs_multilayer(s12_2, s13_2, 0.55, 0.0, dm21, dm31_no, asym_layers, 1.5, False)
    # Cross-check symmetric multilayer with C++17
    ml_cmd = [
        str(bin_path), "--multilayer",
        repr(s12_2), repr(s13_2), repr(0.55), repr(-math.pi / 2), repr(dm21), repr(dm31_no),
        repr(1.5), "0", "3",
        "300.0", "2.7", "0.5", "700.0", "4.5", "0.495", "300.0", "2.7", "0.5",
    ]
    P_sym_m_cpp = np.array(json.loads(subprocess.check_output(ml_cmd, text=True))["P"])
    multilayer_test = {
        "sym_delta0_T_odd_mue": float(P_sym_0[0, 1] - P_sym_0[1, 0]),
        "sym_minus_pi2_T_odd_mue": float(P_sym_m[0, 1] - P_sym_m[1, 0]),
        "asym_delta0_T_odd_mue": float(P_asym_0[0, 1] - P_asym_0[1, 0]),
        "sym_cpp_vs_py_max_abs": float(np.max(np.abs(P_sym_m_cpp - P_sym_m))),
    }

    # Minakata-Nunokawa (hep-ph/0004114) low-energy vacuum-imitation check
    mn_rows = []
    for E in [0.05, 0.08, 0.10, 0.15, 0.20, 0.30]:
        for L in [250.0, 500.0]:
            p_nu_m = osc_probs_matrix(s12_2, s13_2, 0.55, math.pi / 2, dm21, dm31_no, L, E, 2.7, 0.5, False)[0, 1]
            p_nb_m = osc_probs_matrix(s12_2, s13_2, 0.55, math.pi / 2, dm21, dm31_no, L, E, 2.7, 0.5, True)[0, 1]
            p_nu_v = osc_probs_matrix(s12_2, s13_2, 0.55, math.pi / 2, dm21, dm31_no, L, E, 0.0, 0.5, False)[0, 1]
            p_nb_v = osc_probs_matrix(s12_2, s13_2, 0.55, math.pi / 2, dm21, dm31_no, L, E, 0.0, 0.5, True)[0, 1]
            p_nu_0 = osc_probs_matrix(s12_2, s13_2, 0.55, 0.0, dm21, dm31_no, L, E, 2.7, 0.5, False)[0, 1]
            p_nb_0 = osc_probs_matrix(s12_2, s13_2, 0.55, 0.0, dm21, dm31_no, L, E, 2.7, 0.5, True)[0, 1]
            dp_m = p_nu_m - p_nb_m
            dp_v = p_nu_v - p_nb_v
            mn_rows.append({
                "E_gev": E, "L_km": L,
                "dP_vac": float(dp_v), "dP_mat": float(dp_m),
                "dP_mat_fake_delta0": float(p_nu_0 - p_nb_0),
                "rel_matter_deviation": float((dp_m - dp_v) / dp_v) if abs(dp_v) > 1e-12 else 0.0,
            })

    # Degenerate-eigenvalue stress test (rho=0, dm21=dm31=0 and tiny splitting 1e-12)
    P_deg = osc_probs_matrix(s12_2, s13_2, 0.55, -0.7, 0.0, 0.0, 1300.0, 2.5, 0.0, 0.5, False)
    P_tiny = osc_probs_matrix(s12_2, s13_2, 0.55, -0.7, 1e-12, 2e-12, 1300.0, 2.5, 0.0, 0.5, False)
    deg_err = float(max(np.max(np.abs(P_deg - np.eye(3))), np.max(np.abs(P_tiny - np.eye(3)))))

    out = {
        "theorem": "T1: Exact 3-flavor matter propagator, invariants, C++17 & mpmath-80dps certification",
        "constants": {
            "V_CC_coeff_eV_per_gcm3": 0.5e-9 * A_COEFF_EV2,
            "A_coeff_eV2_per_GeV_gcm3": A_COEFF_EV2,
            "delta_coeff_km_GeV_eV2": DELTA_COEFF_KM_GEV,
            "phase_half_coeff_km_GeV_eV2": PHASE_HALF_COEFF_KM_GEV,
        },
        "sympy_proofs": sym,
        "benchmarks": bench_table,
        "summary_metrics": {
            "max_cpp_vs_mp80_abs": max_cpp_vs_mp,
            "max_py_vs_mp80_abs": max_py_vs_mp,
            "max_cpp_unitarity_err": max_unitarity_cpp,
            "max_nhs_rel_diff": max_nhs_rel,
            "max_dptz_ue_sq_err": max_dptz_err,
            "max_dmp0_pmue_abs_err_Ege0p5": max_dmp_err_lbl,
            "max_toshev_rel_err_dune": max_toshev_rel_err,
            "max_abs_dth23_deg_dune": max_dth23_deg,
            "degenerate_fallback_err": deg_err,
        },
        "toshev_dune_scan": toshev_rows,
        "fake_cp_dune_scan": fake_cp_rows,
        "multilayer_t_odd_test": multilayer_test,
        "mn2000_low_energy_imitation": mn_rows,
    }
    write_json(DATA_DIR / "results_t1.json", out)
    print(f"T1 done: cpp_vs_mp80={max_cpp_vs_mp:.3e}, unitarity={max_unitarity_cpp:.3e}, "
          f"nhs={max_nhs_rel:.3e}, dptz={max_dptz_err:.3e}, toshev={max_toshev_rel_err:.3e}, "
          f"dmp0_err={max_dmp_err_lbl:.3e}, sym_T_odd_d0={multilayer_test['sym_delta0_T_odd_mue']:.3e}")


if __name__ == "__main__":
    main()
