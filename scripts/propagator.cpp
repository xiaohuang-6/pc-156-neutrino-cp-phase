// Zero-dependency ISO C++17 exact 3-flavor neutrino oscillation propagator.
// Implements:
//   - Standard PDG PMNS parametrization in 80-bit long double (where available)
//   - Traceless Hermitian 3x3 Cardano/trigonometric eigensystem
//   - Exact Cayley-Hamilton / Lagrange-Sylvester exp(-i H L) with Taylor fallback
//   - Exact Naumov-Harrison-Scott (NHS) invariant & Denton-Parke-Tao-Zhang (DPTZ) |U^m|^2
//   - Piecewise-constant multi-layer Earth profile propagation & Hermitian NSI
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror scripts/propagator.cpp -o /tmp/pc156_prop

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace pc156 {

using Real = long double;
using Cplx = std::complex<Real>;
using Mat3 = std::array<std::array<Cplx, 3>, 3>;

constexpr Real PI = 3.141592653589793238462643383279502884L;
// Exact 2019 SI + PDG G_F
constexpr Real HBAR_C_EV_M = 1.973269804e-7L;
constexpr Real G_F_GEV_M2 = 1.1663787e-5L;
constexpr Real N_A_MOL_M1 = 6.02214076e23L;

inline Real v_cc_coeff() {
    const Real sqrt2 = std::sqrt(2.0L);
    const Real m3_to_ev3_inv = HBAR_C_EV_M * HBAR_C_EV_M * HBAR_C_EV_M;
    return sqrt2 * (G_F_GEV_M2 * 1.0e-18L) * (1.0e6L * N_A_MOL_M1) * m3_to_ev3_inv;
}

inline Real phase_half_coeff() {
    return 1.0e3L / (2.0L * 1.0e9L * HBAR_C_EV_M);
}

inline Real a_coeff_ev2() {
    return 2.0e9L * v_cc_coeff();
}

Mat3 eye3() {
    Mat3 M{};
    for (int i = 0; i < 3; ++i) M[i][i] = Cplx(1.0L, 0.0L);
    return M;
}

Mat3 matmul(const Mat3& A, const Mat3& B) {
    Mat3 C{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Cplx s(0.0L, 0.0L);
            for (int k = 0; k < 3; ++k) s += A[i][k] * B[k][j];
            C[i][j] = s;
        }
    return C;
}

Mat3 dagger(const Mat3& A) {
    Mat3 B{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) B[i][j] = std::conj(A[j][i]);
    return B;
}

Mat3 pmns(Real th12, Real th13, Real th23, Real delta) {
    const Real c12 = std::cos(th12), s12 = std::sin(th12);
    const Real c13 = std::cos(th13), s13 = std::sin(th13);
    const Real c23 = std::cos(th23), s23 = std::sin(th23);
    const Cplx eid(std::cos(delta), std::sin(delta));
    const Cplx emid(std::cos(-delta), std::sin(-delta));
    Mat3 U{};
    U[0][0] = c12 * c13;
    U[0][1] = s12 * c13;
    U[0][2] = s13 * emid;
    U[1][0] = -s12 * c23 - c12 * s23 * s13 * eid;
    U[1][1] =  c12 * c23 - s12 * s23 * s13 * eid;
    U[1][2] =  s23 * c13;
    U[2][0] =  s12 * s23 - c12 * c23 * s13 * eid;
    U[2][1] = -c12 * s23 - s12 * c23 * s13 * eid;
    U[2][2] =  c23 * c13;
    return U;
}

Real trace_real(const Mat3& H) {
    return (H[0][0] + H[1][1] + H[2][2]).real();
}

Real det3_real(const Mat3& T) {
    Cplx d = T[0][0] * (T[1][1] * T[2][2] - T[1][2] * T[2][1])
           - T[0][1] * (T[1][0] * T[2][2] - T[1][2] * T[2][0])
           + T[0][2] * (T[1][0] * T[2][1] - T[1][1] * T[2][0]);
    return d.real();
}

Real norm1(const Mat3& A) {
    Real m = 0.0L;
    for (int j = 0; j < 3; ++j) {
        Real s = 0.0L;
        for (int i = 0; i < 3; ++i) s += std::abs(A[i][j]);
        if (s > m) m = s;
    }
    return m;
}

Real unitarity_err(const Mat3& S) {
    Mat3 P = matmul(dagger(S), S);
    Real m = 0.0L;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Real target = (i == j) ? 1.0L : 0.0L;
            Real e = std::abs(P[i][j] - Cplx(target, 0.0L));
            if (e > m) m = e;
        }
    return m;
}

struct Eig3 {
    std::array<Real, 3> evals; // eigenvalues of H sorted ascending
    Real mu;                   // tr(H)/3
    Mat3 T;                    // H - mu*I (symmetrized Hermitian traceless)
};

Eig3 eig_hermitian_3x3(const Mat3& H) {
    Eig3 out{};
    out.mu = trace_real(H) / 3.0L;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Cplx hij = 0.5L * (H[i][j] + std::conj(H[j][i]));
            if (i == j) hij -= out.mu;
            out.T[i][j] = hij;
        }
    Mat3 T2 = matmul(out.T, out.T);
    Real q = 0.5L * trace_real(T2);
    if (q <= 1e-64L) {
        out.evals = {out.mu, out.mu, out.mu};
        return out;
    }
    Real p = std::sqrt(q / 3.0L);
    Real r = det3_real(out.T) / (2.0L * p * p * p);
    r = std::max(-1.0L, std::min(1.0L, r));
    Real phi = std::acos(r) / 3.0L;
    std::array<Real, 3> ev = {
        2.0L * p * std::cos(phi),
        2.0L * p * std::cos(phi - 2.0L * PI / 3.0L),
        2.0L * p * std::cos(phi - 4.0L * PI / 3.0L)
    };
    std::sort(ev.begin(), ev.end());
    for (int i = 0; i < 3; ++i) out.evals[i] = ev[i] + out.mu;
    return out;
}

// Eigenvalues of 2x2 Hermitian principal minor obtained by deleting row/col `drop`.
std::array<Real, 2> minor2_evals(const Mat3& H, int drop) {
    int idx[2];
    int c = 0;
    for (int i = 0; i < 3; ++i) if (i != drop) idx[c++] = i;
    Real a = H[idx[0]][idx[0]].real();
    Real d = H[idx[1]][idx[1]].real();
    Cplx b = H[idx[0]][idx[1]];
    Real half_tr = 0.5L * (a + d);
    Real diff = 0.5L * (a - d);
    Real rad = std::sqrt(diff * diff + std::norm(b));
    return {half_tr - rad, half_tr + rad};
}

// Denton-Parke-Tao-Zhang (2019) eigenvector-eigenvalue identity for |U^m_{alpha, i}|^2
Mat3 dptz_um_sq(const Mat3& H, const std::array<Real, 3>& ev) {
    Mat3 sq{};
    for (int alpha = 0; alpha < 3; ++alpha) {
        auto m = minor2_evals(H, alpha);
        for (int i = 0; i < 3; ++i) {
            Real num = (ev[i] - m[0]) * (ev[i] - m[1]);
            Real den = 1.0L;
            for (int k = 0; k < 3; ++k) if (k != i) den *= (ev[i] - ev[k]);
            sq[alpha][i] = Cplx(num / den, 0.0L);
        }
    }
    return sq;
}

Mat3 expm_minus_i_3x3(const Mat3& H, Real xi) {
    Eig3 e = eig_hermitian_3x3(H);
    std::array<Real, 3> lt = {e.evals[0] - e.mu, e.evals[1] - e.mu, e.evals[2] - e.mu};
    Real d01 = std::abs(lt[1] - lt[0]);
    Real d12 = std::abs(lt[2] - lt[1]);
    Real d02 = std::abs(lt[2] - lt[0]);
    Real min_gap = std::min({d01, d12, d02});
    Real scale = std::max({std::abs(lt[0]), std::abs(lt[1]), std::abs(lt[2])});
    Cplx gphase(std::cos(-e.mu * xi), std::sin(-e.mu * xi));
    Mat3 I = eye3();

    if (scale * std::abs(xi) < 1e-34L) {
        Mat3 R{};
        for (int i = 0; i < 3; ++i) R[i][i] = gphase;
        return R;
    }

    if (min_gap <= 1e-6L * std::max(scale, 1e-34L) || min_gap * std::abs(xi) < 1e-6L) {
        Mat3 A{};
        Cplx f(0.0L, -xi);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) A[i][j] = f * e.T[i][j];
        Real na = norm1(A);
        int s = 0;
        if (na > 0.25L) s = static_cast<int>(std::ceil(std::log2(static_cast<double>(na / 0.25L))));
        Real inv2s = std::ldexp(1.0L, -s);
        Mat3 As{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) As[i][j] = A[i][j] * inv2s;
        Mat3 term = I, res = I;
        for (int k = 1; k <= 26; ++k) {
            term = matmul(term, As);
            Real invk = 1.0L / static_cast<Real>(k);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    term[i][j] *= invk;
                    res[i][j] += term[i][j];
                }
        }
        for (int q = 0; q < s; ++q) res = matmul(res, res);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) res[i][j] *= gphase;
        return res;
    }

    // Exact Cayley-Hamilton / Lagrange-Sylvester interpolation
    Mat3 res{};
    for (int k = 0; k < 3; ++k) {
        Mat3 num = I;
        Real den = 1.0L;
        for (int j = 0; j < 3; ++j) {
            if (j == k) continue;
            Mat3 fac = e.T;
            for (int i = 0; i < 3; ++i) fac[i][i] -= lt[j];
            num = matmul(num, fac);
            den *= (lt[k] - lt[j]);
        }
        Cplx coeff = Cplx(std::cos(-lt[k] * xi), std::sin(-lt[k] * xi)) / den;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) res[i][j] += coeff * num[i][j];
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) res[i][j] *= gphase;
    return res;
}

Mat3 build_H2E(Real s12_2, Real s13_2, Real s23_2, Real delta,
               Real dm21, Real dm31, Real E_gev, Real rho, Real Ye,
               bool antinu, const Mat3* eps_nsi = nullptr) {
    Real th12 = std::asin(std::sqrt(s12_2));
    Real th13 = std::asin(std::sqrt(s13_2));
    Real th23 = std::asin(std::sqrt(s23_2));
    Mat3 U = pmns(th12, th13, th23, delta);
    if (antinu) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) U[i][j] = std::conj(U[i][j]);
    }
    Mat3 M2{};
    M2[1][1] = dm21;
    M2[2][2] = dm31;
    Mat3 H = matmul(matmul(U, M2), dagger(U));
    Real A = a_coeff_ev2() * E_gev * rho * Ye;
    if (antinu) A = -A;
    H[0][0] += A;
    if (eps_nsi != nullptr) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                H[i][j] += A * (antinu ? std::conj((*eps_nsi)[i][j]) : (*eps_nsi)[i][j]);
    }
    return H;
}

Real nhs_lhs(const Mat3& H) {
    // 2 * Im(H_01 * H_12 * H_20) == 2 * dm21_m * dm31_m * dm32_m * J_m
    // Using sign Im(H_01 * H_12 * H_20) == - dm21 * dm31 * dm32 * J (check in Python)
    return (H[0][1] * H[1][2] * H[2][0]).imag();
}

void print_point_json(Real s12_2, Real s13_2, Real s23_2, Real delta,
                      Real dm21, Real dm31, Real L, Real E, Real rho, Real Ye,
                      bool antinu, const Mat3* eps_nsi = nullptr) {
    Mat3 H = build_H2E(s12_2, s13_2, s23_2, delta, dm21, dm31, E, rho, Ye, antinu, eps_nsi);
    Real xi = phase_half_coeff() * L / E;
    Mat3 S = expm_minus_i_3x3(H, xi);
    Eig3 eg = eig_hermitian_3x3(H);
    Mat3 dptz = dptz_um_sq(H, eg.evals);
    Real uerr = unitarity_err(S);
    Real lhs = nhs_lhs(H);
    Mat3 Hvac = build_H2E(s12_2, s13_2, s23_2, delta, dm21, dm31, E, 0.0L, Ye, antinu, nullptr);
    Real lhs_vac = nhs_lhs(Hvac);

    std::cout << std::setprecision(18);
    std::cout << "{";
    std::cout << "\"P\":[";
    for (int b = 0; b < 3; ++b) {
        if (b) std::cout << ",";
        std::cout << "[";
        for (int a = 0; a < 3; ++a) {
            if (a) std::cout << ",";
            std::cout << std::norm(S[b][a]);
        }
        std::cout << "]";
    }
    std::cout << "],\"evals\":[" << eg.evals[0] << "," << eg.evals[1] << "," << eg.evals[2] << "]";
    std::cout << ",\"dptz_ue_sq\":[" << dptz[0][0].real() << "," << dptz[0][1].real() << "," << dptz[0][2].real() << "]";
    std::cout << ",\"unitarity_err\":" << uerr;
    std::cout << ",\"nhs_im_H01_H12_H20\":" << lhs;
    std::cout << ",\"nhs_vac_im_H01_H12_H20\":" << lhs_vac;
    std::cout << ",\"nhs_rel_diff\":" << (std::abs(lhs_vac) > 1e-30L ? std::abs(lhs - lhs_vac) / std::abs(lhs_vac) : std::abs(lhs - lhs_vac));
    std::cout << "}";
}

} // namespace pc156

int main(int argc, char** argv) {
    using namespace pc156;
    if (argc < 2) {
        std::cerr << "Usage: propagator --single s12_2 s13_2 s23_2 delta dm21 dm31 L E rho Ye antinu\n"
                  << "       propagator --batch  (reads lines of 11 args on stdin)\n"
                  << "       propagator --nsi    s12_2 s13_2 s23_2 delta dm21 dm31 L E rho Ye antinu eps_em_abs phi_em eps_et_abs phi_et\n"
                  << "       propagator --multilayer s12_2 s13_2 s23_2 delta dm21 dm31 E antinu nlayers L1 rho1 Ye1 ...\n";
        return 1;
    }
    std::string mode(argv[1]);
    if (mode == "--single" && argc == 13) {
        Real s12_2 = std::stold(argv[2]);
        Real s13_2 = std::stold(argv[3]);
        Real s23_2 = std::stold(argv[4]);
        Real delta = std::stold(argv[5]);
        Real dm21  = std::stold(argv[6]);
        Real dm31  = std::stold(argv[7]);
        Real L     = std::stold(argv[8]);
        Real E     = std::stold(argv[9]);
        Real rho   = std::stold(argv[10]);
        Real Ye    = std::stold(argv[11]);
        bool antinu = (std::stoi(argv[12]) != 0);
        print_point_json(s12_2, s13_2, s23_2, delta, dm21, dm31, L, E, rho, Ye, antinu, nullptr);
        std::cout << "\n";
        return 0;
    }
    if (mode == "--batch") {
        std::cout << "[";
        bool first = true;
        Real s12_2, s13_2, s23_2, delta, dm21, dm31, L, E, rho, Ye;
        int antinu;
        while (std::cin >> s12_2 >> s13_2 >> s23_2 >> delta >> dm21 >> dm31 >> L >> E >> rho >> Ye >> antinu) {
            if (!first) std::cout << ",";
            first = false;
            print_point_json(s12_2, s13_2, s23_2, delta, dm21, dm31, L, E, rho, Ye, antinu != 0, nullptr);
        }
        std::cout << "]\n";
        return 0;
    }
    if (mode == "--nsi" && argc == 17) {
        Real s12_2 = std::stold(argv[2]);
        Real s13_2 = std::stold(argv[3]);
        Real s23_2 = std::stold(argv[4]);
        Real delta = std::stold(argv[5]);
        Real dm21  = std::stold(argv[6]);
        Real dm31  = std::stold(argv[7]);
        Real L     = std::stold(argv[8]);
        Real E     = std::stold(argv[9]);
        Real rho   = std::stold(argv[10]);
        Real Ye    = std::stold(argv[11]);
        bool antinu = (std::stoi(argv[12]) != 0);
        Real em_a = std::stold(argv[13]);
        Real em_p = std::stold(argv[14]);
        Real et_a = std::stold(argv[15]);
        Real et_p = std::stold(argv[16]);
        Mat3 eps{};
        Cplx em(em_a * std::cos(em_p), em_a * std::sin(em_p));
        Cplx et(et_a * std::cos(et_p), et_a * std::sin(et_p));
        eps[0][1] = em; eps[1][0] = std::conj(em);
        eps[0][2] = et; eps[2][0] = std::conj(et);
        print_point_json(s12_2, s13_2, s23_2, delta, dm21, dm31, L, E, rho, Ye, antinu, &eps);
        std::cout << "\n";
        return 0;
    }
    if (mode == "--multilayer" && argc >= 11) {
        Real s12_2 = std::stold(argv[2]);
        Real s13_2 = std::stold(argv[3]);
        Real s23_2 = std::stold(argv[4]);
        Real delta = std::stold(argv[5]);
        Real dm21  = std::stold(argv[6]);
        Real dm31  = std::stold(argv[7]);
        Real E     = std::stold(argv[8]);
        bool antinu = (std::stoi(argv[9]) != 0);
        int nl = std::stoi(argv[10]);
        if (argc != 11 + 3 * nl) {
            std::cerr << "Invalid multilayer arg count\n";
            return 1;
        }
        Mat3 S = eye3();
        Real xi_c = phase_half_coeff() / E;
        for (int k = 0; k < nl; ++k) {
            Real Lk = std::stold(argv[11 + 3 * k]);
            Real rhok = std::stold(argv[12 + 3 * k]);
            Real Yek = std::stold(argv[13 + 3 * k]);
            Mat3 H = build_H2E(s12_2, s13_2, s23_2, delta, dm21, dm31, E, rhok, Yek, antinu, nullptr);
            S = matmul(expm_minus_i_3x3(H, xi_c * Lk), S);
        }
        std::cout << std::setprecision(18);
        std::cout << "{\"P\":[";
        for (int b = 0; b < 3; ++b) {
            if (b) std::cout << ",";
            std::cout << "[";
            for (int a = 0; a < 3; ++a) {
                if (a) std::cout << ",";
                std::cout << std::norm(S[b][a]);
            }
            std::cout << "]";
        }
        std::cout << "],\"unitarity_err\":" << unitarity_err(S) << "}\n";
        return 0;
    }
    std::cerr << "Invalid arguments\n";
    return 1;
}
