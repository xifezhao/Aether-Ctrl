#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace aether_ctrl {

struct ChainDPOutput {
    std::vector<std::array<uint8_t, 5>> beta;
    double objective = 0.0;
    double elastic_bytes = 0.0;
    double dual_lower_bound = 0.0;
    double delta_gap = 0.0;
    int stitch_layer = 0;
};

/**
 * Native C++17 implementation of the 32-state Lagrangian Chain-DP + L+1 layered-stitching solver
 * (Proposition 1, Section 5.3, Section 6.1).
 *
 * Complexity: O(L * (243 + 32^2)) scalar operations per dual multiplier theta.
 */
class ChainDPSolverCpp {
public:
    static constexpr int kNumModules = 5;
    static constexpr int kNumConfigs = 243;  // 3^5
    static constexpr int kNumStates = 32;    // 2^5

    ChainDPSolverCpp(
        int num_layers,
        const std::array<std::array<double, 3>, 5>& layer_module_bytes,
        const std::vector<std::array<std::array<double, 3>, 5>>& delta_e_gen,
        const std::vector<std::array<std::array<double, 3>, 5>>& delta_e_agt,
        const std::vector<std::array<std::array<double, 5>, 5>>& omega_intra,
        const std::vector<std::array<std::array<double, 5>, 5>>& omega_inter)
        : L_(num_layers),
          layer_module_bytes_(layer_module_bytes),
          delta_e_gen_(delta_e_gen),
          delta_e_agt_(delta_e_agt),
          omega_intra_(omega_intra),
          omega_inter_(omega_inter) {
        // Precompute all 243 configs and their 5-bit binary 2-bit masks
        for (int c = 0; c < kNumConfigs; ++c) {
            int tmp = c;
            int mask = 0;
            double b_sum = 0.0;
            for (int j = 0; j < kNumModules; ++j) {
                int idx = tmp % 3;
                tmp /= 3;
                cfg_idx_[c][j] = static_cast<uint8_t>(idx);
                cfg_bits_[c][j] = static_cast<uint8_t>(idx + 2);
                if (idx == 0) {
                    mask |= (1 << j);
                }
                b_sum += layer_module_bytes_[j][idx];
            }
            cfg_state_[c] = static_cast<uint8_t>(mask);
            cfg_bytes_[c] = b_sum;
        }

        // Precompute intra-layer quadratic costs per (l, state)
        intra_state_cost_.assign(L_, std::array<double, kNumStates>{});
        for (int l = 0; l < L_; ++l) {
            for (int s = 0; s < kNumStates; ++s) {
                double acc = 0.0;
                for (int i = 0; i < kNumModules; ++i) {
                    if (!((s >> i) & 1)) continue;
                    for (int j = i + 1; j < kNumModules; ++j) {
                        if ((s >> j) & 1) {
                            acc += omega_intra_[l][i][j];
                        }
                    }
                }
                intra_state_cost_[l][s] = acc;
            }
        }

        // Precompute inter-layer transition matrices Psi_{l-1, l}(s_prev, s_cur)
        psi_inter_.assign(std::max(0, L_ - 1), std::array<std::array<double, kNumStates>, kNumStates>{});
        for (int l = 0; l < L_ - 1; ++l) {
            for (int s0 = 0; s0 < kNumStates; ++s0) {
                for (int s1 = 0; s1 < kNumStates; ++s1) {
                    double acc = 0.0;
                    for (int i = 0; i < kNumModules; ++i) {
                        if (!((s0 >> i) & 1)) continue;
                        for (int j = 0; j < kNumModules; ++j) {
                            if ((s1 >> j) & 1) {
                                acc += omega_inter_[l][i][j];
                            }
                        }
                    }
                    psi_inter_[l][s0][s1] = acc;
                }
            }
        }

        base_costs_.assign(L_, std::array<double, kNumConfigs>{});
        V_.assign(L_, std::array<double, kNumStates>{});
        backptr_.assign(L_, std::array<uint8_t, kNumStates>{});
        best_cfg_.assign(L_, std::array<uint8_t, kNumStates>{});
    }

    ChainDPOutput solve(
        double phi_w_budget,
        double d_t,
        const std::vector<std::array<uint8_t, 5>>& beta_prev,
        double lambda_sw,
        int bisection_steps = 10) {
        // Compute layer base costs once per solve
        for (int l = 0; l < L_; ++l) {
            std::array<std::array<double, 3>, 5> c_mod{};
            for (int j = 0; j < kNumModules; ++j) {
                for (int k = 0; k < 3; ++k) {
                    c_mod[j][k] = (1.0 - d_t) * delta_e_gen_[l][j][k] + d_t * delta_e_agt_[l][j][k];
                }
            }
            for (int c = 0; c < kNumConfigs; ++c) {
                double val = intra_state_cost_[l][cfg_state_[c]];
                for (int j = 0; j < kNumModules; ++j) {
                    val += c_mod[j][cfg_idx_[c][j]];
                    if (lambda_sw > 0.0 && !beta_prev.empty()) {
                        val += lambda_sw * std::abs(static_cast<int>(cfg_bits_[c][j]) - static_cast<int>(beta_prev[l][j]));
                    }
                }
                base_costs_[l][c] = val;
            }
        }

        std::vector<std::array<uint8_t, 5>> beta_lo(L_), beta_hi(L_), beta_mid(L_);
        double dual_lo = 0.0, bytes_lo = 0.0;
        double dual_hi = 0.0, bytes_hi = 0.0;
        solve_lagrangian(0.0, beta_lo, dual_lo, bytes_lo);

        if (bytes_lo <= phi_w_budget) {
            return ChainDPOutput{beta_lo, dual_lo, bytes_lo, dual_lo, 0.0, 0};
        }

        double theta_lo = 0.0;
        double theta_hi = 1e-8;
        solve_lagrangian(theta_hi, beta_hi, dual_hi, bytes_hi);
        for (int exp = 0; exp < 32 && bytes_hi > phi_w_budget; ++exp) {
            theta_lo = theta_hi;
            beta_lo = beta_hi;
            dual_lo = dual_hi;
            bytes_lo = bytes_hi;
            theta_hi *= 4.0;
            solve_lagrangian(theta_hi, beta_hi, dual_hi, bytes_hi);
        }

        for (int it = 0; it < bisection_steps; ++it) {
            double theta_mid = 0.5 * (theta_lo + theta_hi);
            double dual_mid = 0.0, bytes_mid = 0.0;
            solve_lagrangian(theta_mid, beta_mid, dual_mid, bytes_mid);
            if (bytes_mid <= phi_w_budget) {
                theta_hi = theta_mid;
                beta_hi = beta_mid;
                dual_hi = dual_mid;
                bytes_hi = bytes_mid;
            } else {
                theta_lo = theta_mid;
                beta_lo = beta_mid;
                dual_lo = dual_mid;
                bytes_lo = bytes_mid;
            }
        }

        // L+1 layered stitching
        ChainDPOutput out;
        out.beta = beta_hi;
        auto eval_cand = [&](const std::vector<std::array<uint8_t, 5>>& cand, double& obj, double& by) {
            obj = 0.0;
            by = 0.0;
            int prev_s = 0;
            for (int l = 0; l < L_; ++l) {
                int c = 0;
                int mult = 1;
                for (int j = 0; j < kNumModules; ++j) {
                    c += static_cast<int>(cand[l][j] - 2) * mult;
                    mult *= 3;
                }
                obj += base_costs_[l][c];
                by += cfg_bytes_[c];
                int cur_s = cfg_state_[c];
                if (l > 0) {
                    obj += psi_inter_[l - 1][prev_s][cur_s];
                }
                prev_s = cur_s;
            }
        };

        eval_cand(out.beta, out.objective, out.elastic_bytes);
        out.stitch_layer = L_;
        std::vector<std::array<uint8_t, 5>> cand(L_);
        for (int m = 0; m <= L_; ++m) {
            for (int l = 0; l < L_; ++l) {
                cand[l] = (l < m) ? beta_hi[l] : beta_lo[l];
            }
            double c_obj = 0.0, c_by = 0.0;
            eval_cand(cand, c_obj, c_by);
            if (c_by <= phi_w_budget + 1e-6 && c_obj < out.objective) {
                out.beta = cand;
                out.objective = c_obj;
                out.elastic_bytes = c_by;
                out.stitch_layer = m;
            }
        }

        double lb_lo = dual_lo - theta_lo * phi_w_budget;
        double lb_hi = dual_hi - theta_hi * phi_w_budget;
        out.dual_lower_bound = std::max(lb_lo, lb_hi);
        out.delta_gap = std::max(0.0, out.objective - out.dual_lower_bound);
        return out;
    }

private:
    void solve_lagrangian(
        double theta,
        std::vector<std::array<uint8_t, 5>>& beta_out,
        double& dual_val_out,
        double& bytes_out) {
        const double inf = std::numeric_limits<double>::infinity();
        for (int l = 0; l < L_; ++l) {
            std::array<double, kNumStates> phi;
            phi.fill(inf);
            for (int c = 0; c < kNumConfigs; ++c) {
                double cost = base_costs_[l][c] + theta * cfg_bytes_[c];
                uint8_t s = cfg_state_[c];
                if (cost < phi[s]) {
                    phi[s] = cost;
                    best_cfg_[l][s] = static_cast<uint8_t>(c);
                }
            }
            if (l == 0) {
                V_[0] = phi;
            } else {
                for (int s1 = 0; s1 < kNumStates; ++s1) {
                    double best_v = inf;
                    uint8_t best_prev = 0;
                    for (int s0 = 0; s0 < kNumStates; ++s0) {
                        double cand = V_[l - 1][s0] + psi_inter_[l - 1][s0][s1];
                        if (cand < best_v) {
                            best_v = cand;
                            best_prev = static_cast<uint8_t>(s0);
                        }
                    }
                    V_[l][s1] = phi[s1] + best_v;
                    backptr_[l][s1] = best_prev;
                }
            }
        }

        int cur_s = 0;
        dual_val_out = V_[L_ - 1][0];
        for (int s = 1; s < kNumStates; ++s) {
            if (V_[L_ - 1][s] < dual_val_out) {
                dual_val_out = V_[L_ - 1][s];
                cur_s = s;
            }
        }

        std::vector<int> states(L_);
        states[L_ - 1] = cur_s;
        for (int l = L_ - 1; l > 0; --l) {
            states[l - 1] = backptr_[l][states[l]];
        }

        bytes_out = 0.0;
        for (int l = 0; l < L_; ++l) {
            uint8_t c = best_cfg_[l][states[l]];
            beta_out[l] = cfg_bits_[c];
            bytes_out += cfg_bytes_[c];
        }
    }

    int L_;
    std::array<std::array<double, 3>, 5> layer_module_bytes_;
    std::vector<std::array<std::array<double, 3>, 5>> delta_e_gen_;
    std::vector<std::array<std::array<double, 3>, 5>> delta_e_agt_;
    std::vector<std::array<std::array<double, 5>, 5>> omega_intra_;
    std::vector<std::array<std::array<double, 5>, 5>> omega_inter_;

    std::array<std::array<uint8_t, 5>, kNumConfigs> cfg_idx_{};
    std::array<std::array<uint8_t, 5>, kNumConfigs> cfg_bits_{};
    std::array<uint8_t, kNumConfigs> cfg_state_{};
    std::array<double, kNumConfigs> cfg_bytes_{};

    std::vector<std::array<double, kNumStates>> intra_state_cost_;
    std::vector<std::array<std::array<double, kNumStates>, kNumStates>> psi_inter_;
    std::vector<std::array<double, kNumConfigs>> base_costs_;
    std::vector<std::array<double, kNumStates>> V_;
    std::vector<std::array<uint8_t, kNumStates>> backptr_;
    std::vector<std::array<uint8_t, kNumStates>> best_cfg_;
};

}  // namespace aether_ctrl
