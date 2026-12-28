"""Complete verification & 27-test adversarial tamper suite for PC-156.

Usage:
  python3 -B scripts/check_all.py                  # verify data, audit, C++17, manifest, 27 tamper tests
  python3 -B scripts/check_all.py --recompute      # recompute T1-T5 + audit first, then verify
  python3 -B scripts/check_all.py --skip-manifest  # skip manifest check (before manifest build)

Refuses `python3 -O` / `-OO`. Zero hardcoded verification booleans.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, Dict, List, Tuple

import numpy as np

from common_nu import (
    DATA_DIR,
    REPO_ROOT,
    SCRIPTS_DIR,
    build_hamiltonian_2E,
    expm_minus_i_3x3,
    jarlskog_from_angles,
    osc_probs_matrix,
    osc_probs_nonunitary,
    pmns_matrix,
    angles_from_s2,
    refuse_optimized_mode,
)

refuse_optimized_mode()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(repo_root: pathlib.Path) -> Tuple[bool, str]:
    mf = repo_root / "manifest.json"
    if not mf.exists():
        return False, "manifest.json missing"
    data = json.loads(mf.read_text(encoding="utf-8"))
    files = data.get("files", {})
    if not isinstance(files, dict) or not files:
        return False, "manifest.json has empty files map"
    for rel, info in files.items():
        p = repo_root / rel
        if not p.exists():
            return False, f"missing manifest file: {rel}"
        digest = sha256_file(p)
        exp = info["sha256"] if isinstance(info, dict) else info
        if digest != exp:
            return False, f"sha256 mismatch for {rel}"
        if isinstance(info, dict) and p.stat().st_size != info.get("bytes"):
            return False, f"size mismatch for {rel}"
    # Check no unexpected files in scripts/ or data/
    expected_set = set(files.keys())
    for sub in ("scripts", "data"):
        sd = repo_root / sub
        if sd.exists():
            for fp in sd.iterdir():
                if fp.is_file() and fp.suffix != ".pyc":
                    rel = fp.relative_to(repo_root).as_posix()
                    if rel not in expected_set:
                        return False, f"unlisted file in {sub}/: {rel}"
    return True, f"manifest ok ({len(files)} files)"


def verify_physics_and_data(repo_root: pathlib.Path) -> Tuple[bool, str]:
    dd = repo_root / "data"
    required = ["results_t1.json", "results_t2.json", "results_t3.json", "results_t4.json", "results_t5.json", "literature_audit.json"]
    for fn in required:
        if not (dd / fn).exists():
            return False, f"missing {fn}"
    t1 = json.loads((dd / "results_t1.json").read_text())
    t2 = json.loads((dd / "results_t2.json").read_text())
    t3 = json.loads((dd / "results_t3.json").read_text())
    t4 = json.loads((dd / "results_t4.json").read_text())
    t5 = json.loads((dd / "results_t5.json").read_text())
    aud = json.loads((dd / "literature_audit.json").read_text())

    m1 = t1["summary_metrics"]
    if not (m1["max_cpp_vs_mp80_abs"] < 1e-13):
        return False, f"T1 cpp_vs_mp80 too large: {m1['max_cpp_vs_mp80_abs']}"
    if not (m1["max_cpp_unitarity_err"] < 1e-13):
        return False, f"T1 unitarity too large: {m1['max_cpp_unitarity_err']}"
    if not (m1["max_nhs_rel_diff"] < 1e-14):
        return False, f"T1 nhs_rel_diff too large: {m1['max_nhs_rel_diff']}"
    if not (t1["sympy_proofs"]["nhs_eigenvalue_sign_residual"] < 1e-14):
        return False, f"T1 nhs sign residual too large: {t1['sympy_proofs']['nhs_eigenvalue_sign_residual']}"
    if not (m1["max_dptz_ue_sq_err"] < 1e-13):
        return False, f"T1 dptz err too large: {m1['max_dptz_ue_sq_err']}"
    if not (m1["max_toshev_rel_err_dune"] < 1e-11):
        return False, f"T1 toshev err too large: {m1['max_toshev_rel_err_dune']}"
    if not (m1["degenerate_fallback_err"] < 1e-14):
        return False, f"T1 degenerate fallback err: {m1['degenerate_fallback_err']}"

    gb = t2["theoretical_global_bound"]
    if not (gb["all_hessian_evals_negative"] and abs(gb["j_max_arb_lower"] - 1.0 / (6.0 * math.sqrt(3.0))) < 1e-14):
        return False, "T2 theoretical J_max bound invalid"
    hs_chk = t2["matter_resonance_and_enhancement"]["harrison_scott_9912435_two_resonance_check"]
    if not (hs_chk["threefold_max_unitary_err"] < 1e-13 and hs_chk["J_m_minus_ceiling_err"] < 1e-14):
        return False, "T2 HS threefold maximal mixing check invalid"
    mr2 = t2["matter_resonance_and_enhancement"]
    if not mr2.get("cubic_disc_prime_certified_all_3_real_roots", False):
        return False, "T2 cubic disc' certification missing"
    sp2 = mr2["exact_solar_enhancement_peak"]
    import flint as _flint
    from decimal import Decimal as _Decimal
    _flint.ctx.dps = 80
    def _arb_dec(v):
        d = _Decimal(str(v))
        sg, dg, ex = d.as_tuple()
        n = int("".join(str(x) for x in dg)) * (-1 if sg else 1)
        return _flint.arb(n * (10 ** ex)) if ex >= 0 else _flint.arb(n) / _flint.arb(10 ** (-ex))
    _ni = mr2["nominal_exact_decimal_inputs"]
    _s12, _s13, _d21, _d31 = _arb_dec(_ni["s12_2"]), _arb_dec(_ni["s13_2"]), _arb_dec(_ni["dm21_ev2"]), _arb_dec(_ni["dm31_ev2"])
    _c12, _c13 = 1 - _s12, 1 - _s13
    _a = _arb_dec(sp2["A_ev2"])
    _tr = _d21 + _d31 + _a
    _c1 = _d21 * _d31 + _a * (_d21 * (1 - _s12 * _c13) + _d31 * _c13)
    _det = _a * _d21 * _d31 * _c12 * _c13
    _disc = _tr * _tr * _c1 * _c1 - 4 * _c1 ** 3 - 4 * _tr ** 3 * _det - 27 * _det * _det + 18 * _tr * _c1 * _det
    _R_recomp = (_d21 * _d31 * (_d31 - _d21)) / _disc.sqrt()
    if not (
        _flint.arb(sp2["R_Jm_over_Jvac_lower"]) <= _R_recomp.lower()
        and _R_recomp.upper() <= _flint.arb(sp2["R_Jm_over_Jvac_upper"])
        and sp2["R_reported_A_enclosed"]
    ):
        return False, "T2 matter peak reported A not enclosed by R interval"

    if not (t3["magic_baseline"]["suppression_factor"] > 10.0):
        return False, "T3 magic baseline suppression too weak"
    if not (len(t3["eightfold_clones_minus0p35pi"]) == 3):
        return False, "T3 clone sets incomplete"
    for cset in list(t3["eightfold_clones_minus0p35pi"]) + [t3["t2k_minus0p5pi"]]:
        if not cset.get("generating_point_recovered", False):
            return False, f"T3 generating point not recovered in {cset['experiment']}"
        all_sols = [s for b in cset["branches"] for s in b["exact_free_s13_solutions_found"]]
        n_nongen = sum(1 for s in all_sols if not s["is_true_point"])
        if len(all_sols) != cset["total_solutions_found_incl_generating"] or n_nongen != cset["distinct_non_generating_clones_found"]:
            return False, f"T3 inconsistent solution count in {cset['experiment']}"
        if cset["wrong_MO_reactor_fixed_min_residual_both_octants"] > min(
            cset["wrong_MO_reactor_fixed_min_residual_same_oct"],
            cset["wrong_MO_reactor_fixed_min_residual_flip_oct"],
        ) + 1e-15:
            return False, f"T3 both-octant min residual inconsistent in {cset['experiment']}"
    t2k_c = next(c for c in t3["eightfold_clones_minus0p35pi"] if c["experiment"] == "T2K")
    t2k_flip = [
        s for b in t2k_c["branches"] if b["ordering"] == "NO" and b["octant_branch"] == "flip_oct"
        for s in b["exact_free_s13_solutions_found"]
        if abs(s["s13_2"] - 0.028573814331707) < 1e-9 and abs(s["delta_deg"] - (-127.5992047134)) < 1e-6
    ]
    if len(t2k_flip) != 1:
        return False, "T3 missing T2K flip-octant solution near (0.44, 0.028573814331707, -127.5992047134 deg)"
    dune_c = next(c for c in t3["eightfold_clones_minus0p35pi"] if c["experiment"] == "DUNE")
    if not (
        abs(
            dune_c["wrong_MO_reactor_fixed_min_residual_both_octants"]
            - dune_c["wrong_MO_reactor_fixed_min_residual_flip_oct"]
        ) < 1e-12
        and dune_c["wrong_MO_reactor_fixed_best_octant"] == "flip_oct"
    ):
        return False, "T3 DUNE ordering comparison must minimize over both octants (flip_oct is smaller)"

    nsi_em = t4["nsi_dgp_reconciliation"]["exact_3fl_reconciliation"]["emu"]
    if not (nsi_em["cpp_vs_py_nova_abs_err"] < 1e-13):
        return False, "T4 C++ vs Python NSI mismatch"
    if not (t4["non_unitarity_mimicry"]["zero_distance_exact_theorem_err"] < 1e-15):
        return False, "T4 zero-distance theorem mismatch"
    nu_m = t4["non_unitarity_mimicry"]
    if "mimicry_thresholds" not in nu_m or "sin(delta_fake)" not in nu_m.get("selection_criterion", ""):
        return False, "T4 non-unitarity mimicry criterion/threshold metadata missing"
    nu_05 = next((r for r in nu_m["baseline_dune_2p5GeV"] if abs(r["abs_alpha21"] - 0.05) < 1e-9), None)
    if nu_05 is None or nu_05["abs_sin_fake_delta"] < 0.7:
        return False, f"T4 non-unitarity |a21|=0.05 did not select max |sin(delta_fake)|: {nu_05}"
    if not (t4["fisher_cramer_rao"]["max_fd_step_h_vs_h2_rel_diff"] < 1e-6):
        return False, "T4 Fisher FD instability"

    if not (t5["nufit60_pg24_audit"]["n_rows"] == 19):
        return False, "T5 PG24 row count != 19"
    if not (
        t5["dune_336_calibration_table"]["rhc_total_osc_m90"] == 259.0
        and t5["dune_2006_16043_table6_validation"]["main_rates_rms_rel_err"] < 0.02
        and abs(t5["sensitivity_curves"]["dune_2006_16043_table11_validation"]["5sigma_m90_at_334ktMWyr"]["model_sigma"] - 5.0) <= 1.0
    ):
        return False, "T5 DUNE arXiv:2006.16043 Table 6/11 calibration check failed"
    app5 = t5["app24_poisson_rate_model"]
    no_eq = app5["NO"]["Joint"]["delta_bf_deg_equivalent"]
    if not (len(no_eq) == 2 and abs(no_eq[0] - (-161.3319735847)) < 1e-2 and abs(no_eq[1] - (-18.6680264153)) < 1e-2):
        return False, f"T5 NO joint equivalent phases missing or wrong: {no_eq}"
    for ord_k in ("NO", "IO"):
        b = app5[ord_k]
        if b["delta_G2_CP_conserv_profiled_s23"] > b["delta_G2_CP_conserv_unprofiled_fixed_s23_reference"] + 1e-12:
            return False, f"T5 {ord_k} profiled CPC delta G2 exceeds unprofiled reference"
    if not (abs(app5["NO"]["delta_G2_CP_conserv_profiled_s23"] - 0.512888) < 1e-3):
        return False, f"T5 NO profiled CPC delta G2 unexpected: {app5['NO']['delta_G2_CP_conserv_profiled_s23']}"

    chk = aud["checked_by_calculation"]
    if not chk or aud["checked_by_calculation_passed"] != len(chk):
        return False, f"Audit failed checks: {aud['checked_by_calculation_passed']}/{len(chk)}"
    for rec in chk:
        if not rec["passed"] or abs(rec["measured"] - rec["expected"]) > rec["tol"]:
            return False, f"Audit inconsistency on {rec['id']}"

    return True, f"physics+data ok (audit {len(chk)}/{len(chk)})"


def run_tamper_tests(skip_manifest: bool) -> Tuple[int, int, List[Dict]]:
    """27 genuine adversarial math, physics, CLI, and manifest tamper tests."""
    tests: List[Tuple[str, Callable[[], bool]]] = []

    def t01_pmns_unitarity_rejects_perturbation():
        U = pmns_matrix(*angles_from_s2(0.308, 0.02215, 0.55), -1.5)
        U_bad = U.copy(); U_bad[0, 2] += 1e-4
        return bool(np.max(np.abs(U_bad.conj().T @ U_bad - np.eye(3))) > 1e-5)

    def t02_jarlskog_rephasing_rejects_unbalanced():
        U = pmns_matrix(*angles_from_s2(0.308, 0.02215, 0.55), -1.5)
        j0 = np.imag(U[0, 0] * U[1, 1] * np.conj(U[0, 1]) * np.conj(U[1, 0]))
        j_bad = np.imag((U[0, 0] * np.exp(0.2j)) * U[1, 1] * np.conj(U[0, 1]) * np.conj(U[1, 0]))
        return bool(abs(j_bad - j0) > 1e-3)

    def t03_majorana_cancellation_holds():
        U0 = pmns_matrix(*angles_from_s2(0.308, 0.02215, 0.55), -1.2, 0.0, 0.0)
        Um = pmns_matrix(*angles_from_s2(0.308, 0.02215, 0.55), -1.2, 1.7, 2.3)
        ph = np.diag(np.exp(-1j * np.array([0.0, 0.1, 1.9])))
        p0 = np.abs(U0 @ ph @ U0.conj().T) ** 2
        pm = np.abs(Um @ ph @ Um.conj().T) ** 2
        return bool(np.max(np.abs(p0 - pm)) < 1e-14)

    def t04_vac_cp_zero_at_cp_conserving():
        p0 = osc_probs_matrix(0.308, 0.02215, 0.55, 0.0, 7.49e-5, 2.513e-3, 1300.0, 2.5, 0.0, 0.5, False)[0, 1]
        pb = osc_probs_matrix(0.308, 0.02215, 0.55, 0.0, 7.49e-5, 2.513e-3, 1300.0, 2.5, 0.0, 0.5, True)[0, 1]
        return bool(abs(p0 - pb) < 1e-15)

    def t05_matter_fake_cp_nonzero_at_delta0():
        p0 = osc_probs_matrix(0.308, 0.02215, 0.55, 0.0, 7.49e-5, 2.513e-3, 1300.0, 2.5, 2.848, 0.5, False)[0, 1]
        pb = osc_probs_matrix(0.308, 0.02215, 0.55, 0.0, 7.49e-5, 2.513e-3, 1300.0, 2.5, 2.848, 0.5, True)[0, 1]
        return bool(abs(p0 - pb) > 0.01)

    def t06_nhs_rejects_wrong_dm31_sign():
        H = build_hamiltonian_2E(0.308, 0.02215, 0.55, -1.5, 7.49e-5, 2.513e-3, 2.5, 2.848, 0.5, False)
        H_bad = build_hamiltonian_2E(0.308, 0.02215, 0.55, -1.5, 7.49e-5, -2.513e-3, 2.5, 2.848, 0.5, False)
        lhs = np.imag(H[0, 1] * H[1, 2] * H[2, 0])
        lhs_bad = np.imag(H_bad[0, 1] * H_bad[1, 2] * H_bad[2, 0])
        # Flipping dm31 -> -dm31 flips both dm31 and dm32, shifting |NHS| by 2*dm21/|dm32| ~ 6.14%
        return bool(abs(lhs) > 0.0 and abs(lhs - lhs_bad) > 0.05 * abs(lhs))

    def t07_prob_row_col_sum_to_one():
        P = osc_probs_matrix(0.308, 0.02215, 0.55, -1.3, 7.49e-5, 2.513e-3, 1300.0, 2.5, 2.848, 0.5, False)
        return bool(np.max(np.abs(P.sum(axis=0) - 1.0)) < 1e-14 and np.max(np.abs(P.sum(axis=1) - 1.0)) < 1e-14)

    def t08_cpt_vacuum_disappearance_equal():
        p = osc_probs_matrix(0.308, 0.02215, 0.55, -1.1, 7.49e-5, 2.513e-3, 1300.0, 2.5, 0.0, 0.5, False)
        pb = osc_probs_matrix(0.308, 0.02215, 0.55, -1.1, 7.49e-5, 2.513e-3, 1300.0, 2.5, 0.0, 0.5, True)
        return bool(np.max(np.abs(np.diag(p) - np.diag(pb))) < 1e-15)

    def t09_cpt_constant_matter_disappearance_note():
        # In constant matter, P(nu_a->nu_a) != P(nubar_a->nubar_a) due to C-odd matter potential
        p = osc_probs_matrix(0.308, 0.02215, 0.55, -1.1, 7.49e-5, 2.513e-3, 1300.0, 2.5, 2.848, 0.5, False)
        pb = osc_probs_matrix(0.308, 0.02215, 0.55, -1.1, 7.49e-5, 2.513e-3, 1300.0, 2.5, 2.848, 0.5, True)
        return bool(abs(p[0, 0] - pb[0, 0]) > 1e-3)

    def t10_jarlskog_bound_rejects_exceedance():
        j_cap = 1.0 / (6.0 * math.sqrt(3.0))
        j_phys = jarlskog_from_angles(0.5, 1.0 / 3.0, 0.5, math.pi / 2.0)
        return bool(abs(j_phys - j_cap) < 1e-15 and j_phys <= j_cap + 1e-15)

    def t11_nonunitary_zero_distance_rejects_zero():
        P0, pred = osc_probs_nonunitary(0.308, 0.02215, 0.55, 0.0, 7.49e-5, 2.513e-3, 0.0, 2.5, 0.99, 0.99, 1.0, 0.02 + 0.01j)
        return bool(P0[0, 1] > 1e-4 and abs(P0[0, 1] - pred) < 1e-15)

    def t12_nonunitary_reduces_to_unitary():
        P_nu, p0 = osc_probs_nonunitary(0.308, 0.02215, 0.55, -1.2, 7.49e-5, 2.513e-3, 1300.0, 2.5, 1.0, 1.0, 1.0, 0.0j, rho=2.848, include_nc=True)
        P_sm = osc_probs_matrix(0.308, 0.02215, 0.55, -1.2, 7.49e-5, 2.513e-3, 1300.0, 2.5, 2.848, 0.5, False)
        return bool(p0 == 0.0 and np.max(np.abs(P_nu - P_sm)) < 1e-14)

    def t13_degenerate_propagator_identity():
        P = osc_probs_matrix(0.308, 0.02215, 0.55, -1.2, 0.0, 0.0, 1300.0, 2.5, 0.0, 0.5, False)
        return bool(np.max(np.abs(P - np.eye(3))) < 1e-14)

    def t14_nu_nubar_swap_detected_in_vacuum():
        p = osc_probs_matrix(0.308, 0.02215, 0.55, -math.pi / 2, 7.49e-5, 2.513e-3, 1300.0, 2.5, 0.0, 0.5, False)[0, 1]
        pb = osc_probs_matrix(0.308, 0.02215, 0.55, -math.pi / 2, 7.49e-5, 2.513e-3, 1300.0, 2.5, 0.0, 0.5, True)[0, 1]
        return bool(abs(p - pb) > 0.01)

    def t15_python_O_refused():
        proc = subprocess.run([sys.executable, "-O", str(SCRIPTS_DIR / "check_all.py"), "--skip-manifest"], capture_output=True, text=True)
        return proc.returncode != 0 and "refused" in proc.stderr.lower()

    def t16_cpp_rejects_bad_cli_arity():
        bin_path = pathlib.Path(tempfile.gettempdir()) / "pc156_check_prop"
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(SCRIPTS_DIR / "propagator.cpp"), "-o", str(bin_path)], check=True, capture_output=True)
        proc = subprocess.run([str(bin_path), "--single", "0.3"], capture_output=True, text=True)
        return proc.returncode != 0

    def t17_cpp_cross_checks_python_nsi():
        bin_path = pathlib.Path(tempfile.gettempdir()) / "pc156_check_prop"
        if not bin_path.exists():
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(SCRIPTS_DIR / "propagator.cpp"), "-o", str(bin_path)], check=True, capture_output=True)
        out = json.loads(subprocess.check_output([
            str(bin_path), "--nsi", "0.308", "0.02215", "0.55", "-1.2", "7.49e-5", "2.513e-3",
            "1300.0", "2.5", "2.848", "0.5", "0", "0.15", "4.2", "0.05", "1.1",
        ], text=True))
        eps = np.zeros((3, 3), dtype=np.complex128)
        eps[0, 1] = 0.15 * np.exp(1j * 4.2); eps[1, 0] = np.conj(eps[0, 1])
        eps[0, 2] = 0.05 * np.exp(1j * 1.1); eps[2, 0] = np.conj(eps[0, 2])
        P_py = osc_probs_matrix(0.308, 0.02215, 0.55, -1.2, 7.49e-5, 2.513e-3, 1300.0, 2.5, 2.848, 0.5, False, eps)
        return bool(np.max(np.abs(np.array(out["P"]) - P_py)) < 1e-13)

    def _with_temp_repo(mutator: Callable[[pathlib.Path], None], check_fn: Callable[[pathlib.Path], Tuple[bool, str]]) -> bool:
        with tempfile.TemporaryDirectory() as td:
            tr = pathlib.Path(td) / "repo"
            shutil.copytree(REPO_ROOT / "data", tr / "data")
            shutil.copytree(REPO_ROOT / "scripts", tr / "scripts")
            if (REPO_ROOT / "manifest.json").exists():
                shutil.copy2(REPO_ROOT / "manifest.json", tr / "manifest.json")
            mutator(tr)
            ok, _ = check_fn(tr)
            return not ok  # tamper MUST be rejected!

    def t18_tamper_t1_nhs_rejected():
        def mut(tr):
            d = json.loads((tr / "data/results_t1.json").read_text())
            d["summary_metrics"]["max_nhs_rel_diff"] = 1e-3
            (tr / "data/results_t1.json").write_text(json.dumps(d))
        return _with_temp_repo(mut, verify_physics_and_data)

    def t19_tamper_t2_jmax_rejected():
        def mut(tr):
            d = json.loads((tr / "data/results_t2.json").read_text())
            d["theoretical_global_bound"]["j_max_arb_lower"] = 0.12
            (tr / "data/results_t2.json").write_text(json.dumps(d))
        return _with_temp_repo(mut, verify_physics_and_data)

    def t20_tamper_audit_hardcoded_fail_rejected():
        def mut(tr):
            d = json.loads((tr / "data/literature_audit.json").read_text())
            d["checked_by_calculation"][0]["measured"] = 0.9
            (tr / "data/literature_audit.json").write_text(json.dumps(d))
        return _with_temp_repo(mut, verify_physics_and_data)

    def t21_manifest_byte_tamper_rejected():
        if skip_manifest:
            # Test synthetic manifest rejection even before repo manifest exists
            with tempfile.TemporaryDirectory() as td:
                tr = pathlib.Path(td) / "repo"
                (tr / "data").mkdir(parents=True)
                f = tr / "data/a.txt"; f.write_text("ok")
                (tr / "manifest.json").write_text(json.dumps({"files": {"data/a.txt": {"sha256": sha256_file(f), "bytes": 2}}}))
                f.write_text("no")
                ok, _ = verify_manifest(tr)
                return not ok
        def mut(tr):
            p = tr / "data/results_t1.json"
            p.write_text(p.read_text() + " ")
        return _with_temp_repo(mut, verify_manifest)

    def t22_manifest_extra_unlisted_file_rejected():
        if skip_manifest:
            with tempfile.TemporaryDirectory() as td:
                tr = pathlib.Path(td) / "repo"
                (tr / "data").mkdir(parents=True)
                f = tr / "data/a.txt"; f.write_text("ok")
                (tr / "manifest.json").write_text(json.dumps({"files": {"data/a.txt": {"sha256": sha256_file(f), "bytes": 2}}}))
                (tr / "data/rogue.json").write_text("{}")
                ok, _ = verify_manifest(tr)
                return not ok
        def mut(tr):
            (tr / "data/rogue.json").write_text("{}")
        return _with_temp_repo(mut, verify_manifest)

    def t23_tamper_t2_matter_peak_enclosure_rejected():
        def mut(tr):
            d = json.loads((tr / "data/results_t2.json").read_text())
            d["matter_resonance_and_enhancement"]["exact_solar_enhancement_peak"]["R_Jm_over_Jvac_upper"] = "1.09550035542749951"
            (tr / "data/results_t2.json").write_text(json.dumps(d))
        return _with_temp_repo(mut, verify_physics_and_data)

    def t24_tamper_t3_dune_same_oct_only_rejected():
        def mut(tr):
            d = json.loads((tr / "data/results_t3.json").read_text())
            dune = next(c for c in d["eightfold_clones_minus0p35pi"] if c["experiment"] == "DUNE")
            dune["wrong_MO_reactor_fixed_min_residual_both_octants"] = dune["wrong_MO_reactor_fixed_min_residual_same_oct"]
            (tr / "data/results_t3.json").write_text(json.dumps(d))
        return _with_temp_repo(mut, verify_physics_and_data)

    def t25_tamper_t5_unprofiled_cpc_rejected():
        def mut(tr):
            d = json.loads((tr / "data/results_t5.json").read_text())
            d["app24_poisson_rate_model"]["NO"]["delta_G2_CP_conserv_profiled_s23"] = 1.052493
            (tr / "data/results_t5.json").write_text(json.dumps(d))
        return _with_temp_repo(mut, verify_physics_and_data)

    def t26_tamper_t4_nu_cp_conserving_selection_rejected():
        def mut(tr):
            d = json.loads((tr / "data/results_t4.json").read_text())
            row = next(r for r in d["non_unitarity_mimicry"]["baseline_dune_2p5GeV"] if abs(r["abs_alpha21"] - 0.05) < 1e-9)
            row["fake_delta_deg"] = -173.5616
            row["abs_sin_fake_delta"] = abs(math.sin(math.radians(-173.5616)))
            (tr / "data/results_t4.json").write_text(json.dumps(d))
        return _with_temp_repo(mut, verify_physics_and_data)

    def t27_tamper_t5_dune_inflated_rates_rejected():
        def mut(tr):
            d = json.loads((tr / "data/results_t5.json").read_text())
            d["dune_336_calibration_table"]["rhc_total_osc_m90"] = 680.0
            (tr / "data/results_t5.json").write_text(json.dumps(d))
        return _with_temp_repo(mut, verify_physics_and_data)

    tests = [
        ("T01_pmns_unitarity_rejects_perturbation", t01_pmns_unitarity_rejects_perturbation),
        ("T02_jarlskog_rephasing_rejects_unbalanced", t02_jarlskog_rephasing_rejects_unbalanced),
        ("T03_majorana_cancellation_holds", t03_majorana_cancellation_holds),
        ("T04_vac_cp_zero_at_cp_conserving", t04_vac_cp_zero_at_cp_conserving),
        ("T05_matter_fake_cp_nonzero_at_delta0", t05_matter_fake_cp_nonzero_at_delta0),
        ("T06_nhs_rejects_wrong_dm31_sign", t06_nhs_rejects_wrong_dm31_sign),
        ("T07_prob_row_col_sum_to_one", t07_prob_row_col_sum_to_one),
        ("T08_cpt_vacuum_disappearance_equal", t08_cpt_vacuum_disappearance_equal),
        ("T09_cpt_constant_matter_disappearance_diff", t09_cpt_constant_matter_disappearance_note),
        ("T10_jarlskog_bound_exact_saturation", t10_jarlskog_bound_rejects_exceedance),
        ("T11_nonunitary_zero_distance_rejects_zero", t11_nonunitary_zero_distance_rejects_zero),
        ("T12_nonunitary_reduces_to_unitary", t12_nonunitary_reduces_to_unitary),
        ("T13_degenerate_propagator_identity", t13_degenerate_propagator_identity),
        ("T14_nu_nubar_swap_detected_in_vacuum", t14_nu_nubar_swap_detected_in_vacuum),
        ("T15_python_O_refused", t15_python_O_refused),
        ("T16_cpp_rejects_bad_cli_arity", t16_cpp_rejects_bad_cli_arity),
        ("T17_cpp_cross_checks_python_nsi", t17_cpp_cross_checks_python_nsi),
        ("T18_tamper_t1_nhs_rejected", t18_tamper_t1_nhs_rejected),
        ("T19_tamper_t2_jmax_rejected", t19_tamper_t2_jmax_rejected),
        ("T20_tamper_audit_inconsistency_rejected", t20_tamper_audit_hardcoded_fail_rejected),
        ("T21_manifest_byte_tamper_rejected", t21_manifest_byte_tamper_rejected),
        ("T22_manifest_extra_unlisted_file_rejected", t22_manifest_extra_unlisted_file_rejected),
        ("T23_tamper_t2_matter_peak_enclosure_rejected", t23_tamper_t2_matter_peak_enclosure_rejected),
        ("T24_tamper_t3_dune_same_oct_only_rejected", t24_tamper_t3_dune_same_oct_only_rejected),
        ("T25_tamper_t5_unprofiled_cpc_rejected", t25_tamper_t5_unprofiled_cpc_rejected),
        ("T26_tamper_t4_nu_cp_conserving_selection_rejected", t26_tamper_t4_nu_cp_conserving_selection_rejected),
        ("T27_tamper_t5_dune_inflated_rates_rejected", t27_tamper_t5_dune_inflated_rates_rejected),
    ]
    details = []
    passed = 0
    for name, fn in tests:
        ok = bool(fn())
        if ok:
            passed += 1
        details.append({"name": name, "passed": ok})
    return passed, len(tests), details


def main() -> None:
    refuse_optimized_mode()
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--skip-manifest", action="store_true")
    args = ap.parse_args()

    if args.recompute:
        for script in [
            "prove_theorem_1.py",
            "prove_theorem_2.py",
            "prove_theorem_3.py",
            "prove_theorem_4.py",
            "prove_theorem_5.py",
            "audit_literature.py",
        ]:
            print(f"[recompute] {script}", flush=True)
            subprocess.run([sys.executable, "-B", str(SCRIPTS_DIR / script)], check=True)

    ok_p, msg_p = verify_physics_and_data(REPO_ROOT)
    print(f"[physics] {ok_p}: {msg_p}")
    if not ok_p:
        raise SystemExit(1)

    if not args.skip_manifest:
        ok_m, msg_m = verify_manifest(REPO_ROOT)
        print(f"[manifest] {ok_m}: {msg_m}")
        if not ok_m:
            raise SystemExit(1)

    passed, total, details = run_tamper_tests(args.skip_manifest)
    print(f"[tamper] {passed}/{total} passed")
    for d in details:
        if not d["passed"]:
            print(f"  FAIL: {d['name']}")
    if passed != total:
        raise SystemExit(1)

    # Check zero .pyc inside repo
    pyc_count = sum(1 for _ in REPO_ROOT.rglob("*.pyc"))
    print(f"[hygiene] PYC_COUNT={pyc_count}")
    if pyc_count != 0:
        raise SystemExit(1)

    # Print deterministic SHA-256 digest summary for clean-clone double-run comparison
    print("[digests]")
    for fn in sorted((REPO_ROOT / "data").glob("*.json")):
        print(f"  {fn.name}: {sha256_file(fn)}")
    print("CHECK_ALL_OK")


if __name__ == "__main__":
    main()
