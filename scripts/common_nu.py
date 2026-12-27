"""Shared constants, exact 3-flavor matter propagator, and primary-source datasets for PC-156.

Zero hardcoded verification booleans. Refuses optimized mode (`python3 -O`).
All fundamental constants follow exact SI / CODATA / PDG values.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np


def refuse_optimized_mode() -> None:
    """Refuse execution under `python3 -O` / `-OO` so assertions cannot be stripped."""
    if not __debug__:
        sys.stderr.write("ERROR: Optimized Python mode (-O/-OO) is refused for PC-156.\n")
        raise SystemExit(2)


refuse_optimized_mode()

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
SCRIPTS_DIR = REPO_ROOT / "scripts"

# Fundamental constants (SI exact 2019 definitions + PDG 2024/2026 G_F)
HBAR_C_EV_M = 1.973269804e-7        # eV * m  (exact from h, c, e in 2019 SI)
G_F_GEV_M2 = 1.1663787e-5           # GeV^-2  (PDG)
N_A_MOL_M1 = 6.02214076e23          # mol^-1  (exact 2019 SI)
# Convert (rho [g/cm^3] * Y_e) to electron number density in eV^3:
# n_e [m^-3] = rho * 1e6 * N_A * Y_e;  1 m^-1 = HBAR_C_EV_M eV
_M3_TO_EV3_INV = HBAR_C_EV_M ** 3
# V_CC [eV] = sqrt(2) * (G_F * 1e-18 [eV^-2]) * n_e [eV^3]
V_CC_COEFF_EV_PER_GCM3 = (
    math.sqrt(2.0) * (G_F_GEV_M2 * 1e-18) * (1.0e6 * N_A_MOL_M1) * _M3_TO_EV3_INV
)
# Phase conversion: (dm2 [eV^2] * L [km]) / (2 * E [GeV]) in radians
# dm2 [eV^2] * (L*1e3 [m]) / (2 * E*1e9 [eV] * HBAR_C_EV_M [eV*m])
PHASE_HALF_COEFF_KM_GEV = 1.0e3 / (2.0 * 1.0e9 * HBAR_C_EV_M)  # ~ 2.533865616
DELTA_COEFF_KM_GEV = PHASE_HALF_COEFF_KM_GEV / 2.0             # ~ 1.266932808 (dm2*L/(4E))
# A [eV^2] = 2 * E [eV] * V_CC [eV] = A_COEFF * E[GeV] * rho[g/cm^3] * Y_e
A_COEFF_EV2 = 2.0e9 * V_CC_COEFF_EV_PER_GCM3                   # ~ 1.526495e-4

# Primary-source oscillation parameter sets (explicitly cited)
# Note: dm2_3l = dm2_31 (NO) or dm2_32 (IO).
PARAMS_SETS: Dict[str, Dict] = {
    "nufit60_ic19_no": {
        "source": "NuFIT 6.0 (arXiv:2410.05380, Table 1, IC19 w/o SK-ATM, NO)",
        "ordering": "NO",
        "s12_2": 0.307, "s12_2_err": (0.011, 0.012),
        "s23_2": 0.561, "s23_2_err": (0.015, 0.012),
        "s13_2": 0.02195, "s13_2_err": (0.00058, 0.00054),
        "delta_deg": 177.0, "delta_err_deg": (20.0, 19.0),
        "dm21": 7.49e-5, "dm21_err": (0.19e-5, 0.19e-5),
        "dm3l": 2.534e-3, "dm3l_err": (0.023e-3, 0.025e-3),
    },
    "nufit60_ic19_io": {
        "source": "NuFIT 6.0 (arXiv:2410.05380, Table 1, IC19 w/o SK-ATM, IO)",
        "ordering": "IO",
        "s12_2": 0.308, "s12_2_err": (0.011, 0.012),
        "s23_2": 0.562, "s23_2_err": (0.015, 0.012),
        "s13_2": 0.02224, "s13_2_err": (0.00057, 0.00056),
        "delta_deg": 285.0, "delta_err_deg": (28.0, 25.0),
        "dm21": 7.49e-5, "dm21_err": (0.19e-5, 0.19e-5),
        "dm3l": -2.510e-3, "dm3l_err": (0.025e-3, 0.024e-3),
    },
    "nufit60_ic24_sk_no": {
        "source": "NuFIT 6.0 (arXiv:2410.05380, Table 1, IC24 with SK-ATM, NO)",
        "ordering": "NO",
        "s12_2": 0.308, "s12_2_err": (0.011, 0.012),
        "s23_2": 0.470, "s23_2_err": (0.013, 0.017),
        "s13_2": 0.02215, "s13_2_err": (0.00058, 0.00056),
        "delta_deg": 212.0, "delta_err_deg": (41.0, 26.0),
        "dm21": 7.49e-5, "dm21_err": (0.19e-5, 0.19e-5),
        "dm3l": 2.513e-3, "dm3l_err": (0.019e-3, 0.021e-3),
    },
    "nufit60_ic24_sk_io": {
        "source": "NuFIT 6.0 (arXiv:2410.05380, Table 1, IC24 with SK-ATM, IO)",
        "ordering": "IO",
        "s12_2": 0.308, "s12_2_err": (0.011, 0.012),
        "s23_2": 0.550, "s23_2_err": (0.015, 0.012),
        "s13_2": 0.02231, "s13_2_err": (0.00056, 0.00056),
        "delta_deg": 274.0, "delta_err_deg": (25.0, 22.0),
        "dm21": 7.49e-5, "dm21_err": (0.19e-5, 0.19e-5),
        "dm3l": -2.484e-3, "dm3l_err": (0.020e-3, 0.020e-3),
    },
    "t2k_nova_2025_no": {
        "source": "T2K+NOvA joint (arXiv:2510.19888v2, Nature 646, 818, 2025, NO)",
        "ordering": "NO",
        "s12_2": 0.307, "s12_2_err": (0.013, 0.013),   # external prior used by joint fit
        "s23_2": 0.561, "s23_2_err": (0.039, 0.021),
        "sin2_2th13": 0.0855, "sin2_2th13_err": (0.0027, 0.0027),
        "s13_2": 0.5 * (1.0 - math.sqrt(1.0 - 0.0855)),
        "s13_2_err": (0.00070, 0.00070),
        "delta_deg": -0.87 * 180.0, "delta_err_deg": (0.21 * 180.0, 0.35 * 180.0),
        "delta_3sigma_pi": (-1.38, 0.30),
        "dm21": 7.53e-5, "dm21_err": (0.18e-5, 0.18e-5),
        # Note: table quotes |dm32| = 2.43 (+0.04/-0.03) e-3; convert dm31 = dm32 + dm21
        "dm32": 2.43e-3, "dm32_err": (0.03e-3, 0.04e-3),
        "dm3l": 2.43e-3 + 7.53e-5, "dm3l_err": (0.03e-3, 0.04e-3),
    },
    "t2k_nova_2025_io": {
        "source": "T2K+NOvA joint (arXiv:2510.19888v2, Nature 646, 818, 2025, IO)",
        "ordering": "IO",
        "s12_2": 0.307, "s12_2_err": (0.013, 0.013),
        "s23_2": 0.563, "s23_2_err": (0.039, 0.021),
        "sin2_2th13": 0.0859, "sin2_2th13_err": (0.0025, 0.0027),
        "s13_2": 0.5 * (1.0 - math.sqrt(1.0 - 0.0859)),
        "s13_2_err": (0.00065, 0.00070),
        "delta_deg": -0.47 * 180.0, "delta_err_deg": (0.15 * 180.0, 0.17 * 180.0),
        "delta_3sigma_pi": (-0.92, -0.04),
        "dm21": 7.53e-5, "dm21_err": (0.18e-5, 0.18e-5),
        "dm32": -2.48e-3, "dm32_err": (0.04e-3, 0.03e-3),
        "dm3l": -2.48e-3, "dm3l_err": (0.04e-3, 0.03e-3),
    },
    "juno_59d_only": {
        "source": "JUNO 59.1-day first results (arXiv:2511.14593, 2025, NO solar)",
        "s12_2": 0.3092, "s12_2_err": (0.0087, 0.0087),
        "dm21": 7.50e-5, "dm21_err": (0.12e-5, 0.12e-5),
    },
    "juno_nufit61_2026": {
        "source": "JUNO + NuFIT 6.1 (arXiv:2601.09791, JHEP 04 (2026) 089)",
        "s12_2": 0.3096, "s12_2_err": (0.0073, 0.0057),
        "dm21": 7.530e-5, "dm21_err": (0.097e-5, 0.096e-5),
        "dm31_no_sk": 2.521e-3, "dm32_io_no_sk": -2.510e-3,
        "dm31_with_sk": 2.511e-3, "dm32_io_with_sk": -2.484e-3,
        "dchi2_io_no_wo_sk": 4.62, "dchi2_io_no_with_sk": 9.41,
    },
    # T2K+NOvA 2025 Table 1 Asimov simulation points
    "t2k_like_2025": {
        "s12_2": 0.307, "s23_2": 0.528, "s13_2": 0.0218,
        "delta_rad": -0.51 * math.pi, "dm21": 7.53e-5, "dm32": 2.51e-3,
    },
    "nova_like_2025": {
        "s12_2": 0.307, "s23_2": 0.570, "s13_2": 0.0218,
        "delta_rad": 0.83 * math.pi, "dm21": 7.53e-5, "dm32": 2.41e-3,
    },
    # Hyper-K AsimovA2020 (arXiv:2505.15019 Table 1)
    "hk_asimov_a2020": {
        "s12_2": 0.307, "s23_2": 0.528, "s13_2": 0.0218,
        "delta_rad": -1.601, "dm21": 7.53e-5, "dm32": 2.509e-3,
    },
}


def dm31_from_params(p: Dict) -> float:
    """Return dm2_31 = m3^2 - m1^2 from a parameter dict."""
    if "dm31" in p:
        return float(p["dm31"])
    if "dm32" in p:
        return float(p["dm32"]) + float(p["dm21"])
    if p.get("ordering", "NO") == "NO":
        return float(p["dm3l"])
    return float(p["dm3l"]) + float(p["dm21"])


def pmns_matrix(
    th12: float, th13: float, th23: float, delta: float,
    alpha21: float = 0.0, alpha31: float = 0.0
) -> np.ndarray:
    """Standard PDG unitary 3x3 PMNS matrix U (with optional Majorana phases)."""
    c12, s12 = math.cos(th12), math.sin(th12)
    c13, s13 = math.cos(th13), math.sin(th13)
    c23, s23 = math.cos(th23), math.sin(th23)
    eid = complex(math.cos(delta), math.sin(delta))
    emid = complex(math.cos(-delta), math.sin(-delta))
    U = np.array([
        [c12 * c13, s12 * c13, s13 * emid],
        [-s12 * c23 - c12 * s23 * s13 * eid, c12 * c23 - s12 * s23 * s13 * eid, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * eid, -c12 * s23 - s12 * c23 * s13 * eid, c23 * c13],
    ], dtype=np.complex128)
    if alpha21 != 0.0 or alpha31 != 0.0:
        P_maj = np.diag([
            1.0 + 0.0j,
            complex(math.cos(0.5 * alpha21), math.sin(0.5 * alpha21)),
            complex(math.cos(0.5 * alpha31), math.sin(0.5 * alpha31)),
        ])
        U = U @ P_maj
    return U


def angles_from_s2(s12_2: float, s13_2: float, s23_2: float) -> Tuple[float, float, float]:
    return (
        math.asin(math.sqrt(s12_2)),
        math.asin(math.sqrt(s13_2)),
        math.asin(math.sqrt(s23_2)),
    )


def jarlskog_from_U(U: np.ndarray) -> float:
    """Rephasing-invariant Jarlskog J_CP = Im(U_{e1} U_{mu2} U_{e2}^* U_{mu1}^*)."""
    return float(np.imag(U[0, 0] * U[1, 1] * np.conj(U[0, 1]) * np.conj(U[1, 0])))


def jarlskog_from_angles(s12_2: float, s13_2: float, s23_2: float, delta: float) -> float:
    c12 = math.sqrt(1.0 - s12_2)
    s12 = math.sqrt(s12_2)
    c23 = math.sqrt(1.0 - s23_2)
    s23 = math.sqrt(s23_2)
    c13_2 = 1.0 - s13_2
    s13 = math.sqrt(s13_2)
    return c12 * s12 * c23 * s23 * c13_2 * s13 * math.sin(delta)


def hermitian_3x3_eig(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact trigonometric-Cardano eigenvalues of a 3x3 Hermitian matrix (sorted ascending).

    Returns (evals, T) where T = H - (tr(H)/3)*I and evals are eigenvalues of H.
    """
    mu = float(np.real(np.trace(H))) / 3.0
    T = H - mu * np.eye(3, dtype=np.complex128)
    # Symmetrize numerically for exact Hermiticity
    T = 0.5 * (T + T.conj().T)
    q = float(np.real(np.trace(T @ T))) / 2.0
    if q <= 1e-60:
        return np.array([mu, mu, mu], dtype=np.float64), T
    p = math.sqrt(q / 3.0)
    # det(T) for traceless 3x3 Hermitian
    det_t = float(np.real(
        T[0, 0] * (T[1, 1] * T[2, 2] - T[1, 2] * T[2, 1])
        - T[0, 1] * (T[1, 0] * T[2, 2] - T[1, 2] * T[2, 0])
        + T[0, 2] * (T[1, 0] * T[2, 1] - T[1, 1] * T[2, 0])
    ))
    r = det_t / (2.0 * p * p * p)
    r = max(-1.0, min(1.0, r))
    phi = math.acos(r) / 3.0
    e0 = 2.0 * p * math.cos(phi)
    e1 = 2.0 * p * math.cos(phi - 2.0 * math.pi / 3.0)
    e2 = 2.0 * p * math.cos(phi - 4.0 * math.pi / 3.0)
    ev = np.sort(np.array([e0, e1, e2], dtype=np.float64)) + mu
    return ev, T


def expm_minus_i_3x3(H: np.ndarray, xi: float) -> np.ndarray:
    """Exact Cayley-Hamilton / Lagrange-Sylvester exp(-i * H * xi) for 3x3 Hermitian H.

    Automatically uses Taylor scaling-and-squaring if eigenvalues are nearly degenerate
    or if xi * spectral_spread is tiny.
    """
    mu = float(np.real(np.trace(H))) / 3.0
    T = 0.5 * ((H - mu * np.eye(3, dtype=np.complex128)) + (H - mu * np.eye(3, dtype=np.complex128)).conj().T)
    ev_h, _ = hermitian_3x3_eig(T)
    d01 = abs(ev_h[1] - ev_h[0])
    d12 = abs(ev_h[2] - ev_h[1])
    d02 = abs(ev_h[2] - ev_h[0])
    min_gap = min(d01, d12, d02)
    scale = max(abs(ev_h[0]), abs(ev_h[1]), abs(ev_h[2]))

    global_phase = complex(math.cos(-mu * xi), math.sin(-mu * xi))
    I3 = np.eye(3, dtype=np.complex128)

    if scale * abs(xi) < 1e-30:
        return global_phase * I3

    if min_gap <= 1e-5 * max(scale, 1e-30) or min_gap * abs(xi) < 1e-5:
        # Exact scaling-and-squaring degree-18 Taylor series on -i * T * xi
        A = (-1j * xi) * T
        norm_a = float(np.linalg.norm(A, ord=1))
        s = max(0, int(math.ceil(math.log2(max(norm_a / 0.25, 1.0)))))
        As = A * (0.5 ** s)
        term = I3.copy()
        res = I3.copy()
        for k in range(1, 22):
            term = (term @ As) / float(k)
            res = res + term
        for _ in range(s):
            res = res @ res
        return global_phase * res

    # Exact Lagrange-Sylvester interpolation over the 3 distinct eigenvalues of T
    res = np.zeros((3, 3), dtype=np.complex128)
    for k in range(3):
        lk = ev_h[k]
        num = I3.copy()
        den = 1.0
        for j in range(3):
            if j == k:
                continue
            lj = ev_h[j]
            num = num @ (T - lj * I3)
            den *= (lk - lj)
        ek = complex(math.cos(-lk * xi), math.sin(-lk * xi))
        res += (ek / den) * num
    return global_phase * res


def build_hamiltonian_2E(
    s12_2: float, s13_2: float, s23_2: float, delta: float,
    dm21: float, dm31: float, E_gev: float, rho: float, Y_e: float = 0.5,
    antineutrino: bool = False,
    eps_nsi: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return effective Hamiltonian 2*E*H in eV^2 in flavor basis."""
    th12, th13, th23 = angles_from_s2(s12_2, s13_2, s23_2)
    U = pmns_matrix(th12, th13, th23, delta)
    if antineutrino:
        U = np.conj(U)
    M2 = np.diag([0.0, dm21, dm31]).astype(np.complex128)
    H = U @ M2 @ U.conj().T
    A = A_COEFF_EV2 * E_gev * rho * Y_e
    if antineutrino:
        A = -A
    V = np.zeros((3, 3), dtype=np.complex128)
    V[0, 0] = 1.0
    if eps_nsi is not None:
        eps_use = np.conj(eps_nsi) if antineutrino else eps_nsi
        V = V + eps_use
    return H + A * V


def osc_probs_matrix(
    s12_2: float, s13_2: float, s23_2: float, delta: float,
    dm21: float, dm31: float, L_km: float, E_gev: float,
    rho: float = 2.7, Y_e: float = 0.5, antineutrino: bool = False,
    eps_nsi: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return 3x3 matrix P[beta, alpha] = P(nu_alpha -> nu_beta)."""
    H2E = build_hamiltonian_2E(
        s12_2, s13_2, s23_2, delta, dm21, dm31, E_gev, rho, Y_e, antineutrino, eps_nsi
    )
    xi = PHASE_HALF_COEFF_KM_GEV * L_km / E_gev
    S = expm_minus_i_3x3(H2E, xi)
    return (np.abs(S) ** 2)


def osc_probs_multilayer(
    s12_2: float, s13_2: float, s23_2: float, delta: float,
    dm21: float, dm31: float, layers: List[Tuple[float, float, float]],
    E_gev: float, antineutrino: bool = False,
    eps_nsi: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Propagate across piecewise-constant layers [(L_km, rho_gcm3, Y_e), ...]."""
    S = np.eye(3, dtype=np.complex128)
    for L_km, rho, Y_e in layers:
        H2E = build_hamiltonian_2E(
            s12_2, s13_2, s23_2, delta, dm21, dm31, E_gev, rho, Y_e, antineutrino, eps_nsi
        )
        xi = PHASE_HALF_COEFF_KM_GEV * L_km / E_gev
        S = expm_minus_i_3x3(H2E, xi) @ S
    return np.abs(S) ** 2


def osc_probs_nonunitary(
    s12_2: float, s13_2: float, s23_2: float, delta: float,
    dm21: float, dm31: float, L_km: float, E_gev: float,
    alpha11: float, alpha22: float, alpha33: float,
    alpha21: complex, alpha31: complex = 0.0j, alpha32: complex = 0.0j,
    rho: float = 2.7, Y_e: float = 0.5, antineutrino: bool = False,
    include_nc: bool = True,
) -> Tuple[np.ndarray, float]:
    """Exact non-unitary propagation N = T * U with zero-distance term and CC+NC matter potential.

    Returns (P[beta, alpha] = P(nu_alpha -> nu_beta), P_mue_zero_distance).
    Note: for non-unitary mixing, mass-basis evolution is
        H_mass = diag(0, dm21, dm31) + N^dagger (A_CC diag(1,0,0) + A_NC I_3) N
    with A_NC = -0.5 * A_CC (for neutral isoscalar matter with N_n = N_p, Y_e = 0.5).
    Amplitude: S_flav = N * exp(-i H_mass L/(2E)) * N^dagger.
    """
    th12, th13, th23 = angles_from_s2(s12_2, s13_2, s23_2)
    U = pmns_matrix(th12, th13, th23, delta)
    T = np.array([
        [alpha11, 0.0, 0.0],
        [alpha21, alpha22, 0.0],
        [alpha31, alpha32, alpha33],
    ], dtype=np.complex128)
    N = T @ U
    if antineutrino:
        N = np.conj(N)
    A_cc = A_COEFF_EV2 * E_gev * rho * Y_e
    if antineutrino:
        A_cc = -A_cc
    # Y_n/Y_e = (1 - Y_e)/Y_e; for Y_e = 0.5, A_nc = -0.5 * A_cc
    Y_n = 1.0 - Y_e
    A_nc = -0.5 * A_cc * (Y_n / Y_e) if include_nc else 0.0
    V_flav = np.diag([A_cc + A_nc, A_nc, A_nc]).astype(np.complex128)
    H_mass = np.diag([0.0, dm21, dm31]).astype(np.complex128) + N.conj().T @ V_flav @ N
    xi = PHASE_HALF_COEFF_KM_GEV * L_km / E_gev
    S_mass = expm_minus_i_3x3(H_mass, xi)
    S_flav = N @ S_mass @ N.conj().T
    P = np.abs(S_flav) ** 2
    p_mue_0 = (alpha11 ** 2) * (abs(alpha21) ** 2)
    return P, float(p_mue_0)


def write_json(path: pathlib.Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
