#include "chain_dp_solver.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>

int main() {
    using namespace aether_ctrl;
    constexpr int L = 28;  // Llama-3.2-3B-Instruct
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> u_kl(0.005, 0.08);
    std::uniform_real_distribution<double> u_om(0.002, 0.02);

    // Elastic module sizes for Llama-3.2-3B-Instruct (d_model=3072, d_ff=8192)
    std::array<double, 5> params = {
        3072.0 * 3072.0,
        3072.0 * 3072.0,
        3072.0 * 8192.0,
        3072.0 * 8192.0,
        8192.0 * 3072.0
    };
    std::array<double, 3> eff_bits = {2.1875, 3.2500, 4.3125};
    std::array<std::array<double, 3>, 5> mod_bytes{};
    for (int j = 0; j < 5; ++j) {
        for (int k = 0; k < 3; ++k) {
            mod_bytes[j][k] = params[j] * eff_bits[k] / 8.0;
        }
    }

    std::vector<std::array<std::array<double, 3>, 5>> e_gen(L), e_agt(L);
    std::vector<std::array<std::array<double, 5>, 5>> om_intra(L);
    std::vector<std::array<std::array<double, 5>, 5>> om_inter(L - 1);

    for (int l = 0; l < L; ++l) {
        for (int j = 0; j < 5; ++j) {
            double e3 = u_kl(rng) * 0.3;
            double e2 = e3 + u_kl(rng);
            e_gen[l][j] = {e2, e3, 0.0};
            e_agt[l][j] = {e2 * 1.35, e3 * 1.25, 0.0};
        }
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                om_intra[l][i][j] = (i == j) ? 0.0 : u_om(rng);
            }
        }
    }
    for (int l = 0; l < L - 1; ++l) {
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                om_inter[l][i][j] = (i == j) ? u_om(rng) * 1.4 : u_om(rng) * 0.3;
            }
        }
    }

    ChainDPSolverCpp solver(L, mod_bytes, e_gen, e_agt, om_intra, om_inter);
    std::vector<std::array<uint8_t, 5>> beta_prev(L, {4, 4, 4, 4, 4});

    double min_b = 0.0, max_b = 0.0;
    for (int j = 0; j < 5; ++j) {
        min_b += L * mod_bytes[j][0];
        max_b += L * mod_bytes[j][2];
    }
    double budget = min_b + 0.375 * (max_b - min_b);  // ~2.75 bpw

    // Warmup
    auto res = solver.solve(budget, 0.625, beta_prev, 0.005, 10);

    constexpr int kIters = 200;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        res = solver.solve(budget, 0.625, beta_prev, 0.005, 10);
    }
    auto t1 = std::chrono::steady_clock::now();
    double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;

    std::cout << std::fixed << std::setprecision(4)
              << "{\"layers\": " << L
              << ", \"bisection_steps\": 10"
              << ", \"avg_solve_ms\": " << avg_ms
              << ", \"objective\": " << res.objective
              << ", \"delta_gap\": " << res.delta_gap
              << ", \"feasible\": " << (res.elastic_bytes <= budget + 1e-3 ? "true" : "false")
              << "}\n";
    return 0;
}
