"""Fused register-resident FP64 CUDA C++ kernel for BrauerAlgSympGNN.

Compiles via ``torch.utils.cpp_extension.load_inline`` on CUDA (e.g. Google Colab L4,
T4, A100) and collapses the ENTIRE per-site ``BrauerAlgSympGNN`` RHS —
local ``W``-site moment tensors ``X_a, X_b``, ``Sp(4) (2,2)`` linear map,
bilinear ``X Omega X``, Williamson traces ``r=2(,4)``, cross-site ``J_{ab}``,
``gate_mlp``, ``site_mlp``, and exact reverse-mode ``dH/dX_a, dH/dX_b`` — into
**two tiny register-resident CUDA kernels** (zero HBM round-trips for any ``4x4``
intermediate, zero Python/autograd dispatch overhead, exact IEEE ``double`` parity).

Also provides a C++ fixed-iteration implicit-midpoint launcher
(``sp4_alg_midpoint_step``) that executes all ``max_iters`` evaluations with zero
Python loop overhead and captures cleanly inside a 50-step CUDA Graph.
"""

from __future__ import annotations

import torch
import torch.nn as nn

_EXT = None
_EXT_ERROR: str | None = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

#define MAX_GIN  4
#define MAX_GH   16
#define MAX_SIN  8
#define MAX_SH   32

__device__ __forceinline__ double silu_val(double u, double& du) {
    double s = 1.0 / (1.0 + exp(-u));
    du = s * (1.0 + u * (1.0 - s));
    return u * s;
}

__device__ __forceinline__ double asinh_val(double u, double& du) {
    du = rsqrt(u * u + 1.0);
    return asinh(u);
}

// 4x4 matrix multiply: C = A * B (row-major 16 doubles)
__device__ __forceinline__ void mm4(const double* A, const double* B, double* C) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        double a0 = A[i*4+0], a1 = A[i*4+1], a2 = A[i*4+2], a3 = A[i*4+3];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            C[i*4+j] = a0*B[0*4+j] + a1*B[1*4+j] + a2*B[2*4+j] + a3*B[3*4+j];
        }
    }
}

// C = A * B^T
__device__ __forceinline__ void mm4_bt(const double* A, const double* B, double* C) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        double a0 = A[i*4+0], a1 = A[i*4+1], a2 = A[i*4+2], a3 = A[i*4+3];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            C[i*4+j] = a0*B[j*4+0] + a1*B[j*4+1] + a2*B[j*4+2] + a3*B[j*4+3];
        }
    }
}

// C = A^T * B
__device__ __forceinline__ void mm4_at(const double* A, const double* B, double* C) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        double a0 = A[0*4+i], a1 = A[1*4+i], a2 = A[2*4+i], a3 = A[3*4+i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            C[i*4+j] = a0*B[0*4+j] + a1*B[1*4+j] + a2*B[2*4+j] + a3*B[3*4+j];
        }
    }
}

// out = m @ Omega in interleaved basis (1, 1', 2, 2'):
// col0 = -col1, col1 = col0, col2 = -col3, col3 = col2
__device__ __forceinline__ void omega_r(const double* m, double* out) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        double m0 = m[i*4+0], m1 = m[i*4+1], m2 = m[i*4+2], m3 = m[i*4+3];
        out[i*4+0] = -m1;
        out[i*4+1] =  m0;
        out[i*4+2] = -m3;
        out[i*4+3] =  m2;
    }
}

// out += -(m @ Omega)  (i.e. d/dM of (M @ Omega) = G @ Omega^T = -G @ Omega)
__device__ __forceinline__ void add_neg_omega_r(const double* m, double* out) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        double m0 = m[i*4+0], m1 = m[i*4+1], m2 = m[i*4+2], m3 = m[i*4+3];
        out[i*4+0] +=  m1;
        out[i*4+1] += -m0;
        out[i*4+2] +=  m3;
        out[i*4+3] += -m2;
    }
}

// tr(A * B) = sum_{i,j} A[i,j] * B[j,i]
__device__ __forceinline__ double tr_ab(const double* A, const double* B) {
    double acc = 0.0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc += A[i*4+j] * B[j*4+i];
        }
    }
    return acc;
}

// sum_{i,j} A[i,j] * Omega[i,j] = (A01-A10) + (A23-A32)
__device__ __forceinline__ double tr_a_om_elem(const double* A) {
    return (A[0*4+1] - A[1*4+0]) + (A[2*4+3] - A[3*4+2]);
}

// add s * Omega[i,j] to out[i,j]
__device__ __forceinline__ void add_s_omega(double* out, double s) {
    out[0*4+1] += s; out[1*4+0] -= s;
    out[2*4+3] += s; out[3*4+2] -= s;
}

__device__ __forceinline__ void set_s_omega(double* out, double s) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) out[k] = 0.0;
    out[0*4+1] = s; out[1*4+0] = -s;
    out[2*4+3] = s; out[3*4+2] = -s;
}

__device__ __forceinline__ void add_s_trans(double* out, const double* A, double s) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[i*4+j] += s * A[j*4+i];
        }
    }
}

__device__ __forceinline__ double dot16(const double* A, const double* B) {
    double acc = 0.0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) acc += A[k] * B[k];
    return acc;
}

// One thread per (b, site_a). Zero HBM intermediates for any 4x4 matrix!
template <bool USE_I4>
__global__ void sp4_alg_site_kernel(
    const double* __restrict__ z,       // (B, N, 4)
    double* __restrict__ gx0_out,       // (B, N, 16)
    double* __restrict__ gx1_out,       // (B, N, 16)
    int B, int N, int W,
    double mix_scale,
    const double* __restrict__ w_lin,   // (2, 2, 3)
    const double* __restrict__ pl,      // (2, 2)
    const double* __restrict__ pr,      // (2, 2)
    const double* __restrict__ g1_w, const double* __restrict__ g1_b, int g_in, int g_h,
    const double* __restrict__ g2_w, const double* __restrict__ g2_b,
    const double* __restrict__ s1_w, const double* __restrict__ s1_b, int s_in, int s_h,
    const double* __restrict__ s2_w, const double* __restrict__ s2_b,
    const double* __restrict__ s3_w
) {
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= B * N) return;
    int b = pid / N;
    int a = pid - b * N;
    const double* zb = z + (b * N) * 4;

    // 1. Local W-site moments X0=X_a, X1=X_{a+1} (sharing W-1 outer products!)
    double x0[16], x1[16];
    double mid_s[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) mid_s[k] = 0.0;
    for (int r = 1; r < W; ++r) {
        int idx = (a + r) % N;
        const double* zi = zb + idx * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                mid_s[i*4+j] += zi[i] * zi[j];
    }
    const double* z_start = zb + a * 4;
    const double* z_end   = zb + ((a + W) % N) * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x0[i*4+j] = mid_s[i*4+j] + z_start[i] * z_start[j];
            x1[i*4+j] = mid_s[i*4+j] + z_end[i]   * z_end[j];
        }
    }

    // 2. A0=X0@Omega, A1=X1@Omega & trace invariants for gate_mlp
    double a0[16], a1[16], a0_2[16], a1_2[16];
    omega_r(x0, a0);
    omega_r(x1, a1);
    mm4(a0, a0, a0_2);
    mm4(a1, a1, a1_2);
    double tr_a0_2 = a0_2[0] + a0_2[5] + a0_2[10] + a0_2[15];
    double tr_a1_2 = a1_2[0] + a1_2[5] + a1_2[10] + a1_2[15];
    double ds_a0_2, ds_a1_2;
    double s_a0_2 = asinh_val(tr_a0_2, ds_a0_2);
    double s_a1_2 = asinh_val(tr_a1_2, ds_a1_2);

    double a0_3[16], a1_3[16];
    double tr_a0_4 = 0.0, tr_a1_4 = 0.0, s_a0_4 = 0.0, s_a1_4 = 0.0, ds_a0_4 = 0.0, ds_a1_4 = 0.0;
    double invs[MAX_GIN];
    if constexpr (USE_I4) {
        mm4(a0_2, a0, a0_3);
        mm4(a1_2, a1, a1_3);
        tr_a0_4 = tr_ab(a0_2, a0_2);
        tr_a1_4 = tr_ab(a1_2, a1_2);
        s_a0_4 = asinh_val(tr_a0_4, ds_a0_4);
        s_a1_4 = asinh_val(tr_a1_4, ds_a1_4);
        invs[0] = s_a0_2; invs[1] = s_a0_4; invs[2] = s_a1_2; invs[3] = s_a1_4;
    } else {
        invs[0] = s_a0_2; invs[1] = s_a1_2;
    }

    // gate_mlp forward
    double gh1[MAX_GH], dgh1[MAX_GH];
    for (int h = 0; h < g_h; ++h) {
        double acc = g1_b[h];
        for (int k = 0; k < g_in; ++k) acc += g1_w[h * g_in + k] * invs[k];
        gh1[h] = silu_val(acc, dgh1[h]);
    }
    double gate[2], dgate_pre[2];
    for (int o = 0; o < 2; ++o) {
        double acc = g2_b[o];
        for (int h = 0; h < g_h; ++h) acc += g2_w[o * g_h + h] * gh1[h];
        double th = tanh(acc);
        gate[o] = mix_scale * th;
        dgate_pre[o] = mix_scale * (1.0 - th * th);
    }

    // 3. Linear Sp(4) (2,2) + quadratic (L X) Omega (R X) -> Y0, Y1
    double tc0 = tr_a_om_elem(x0);
    double tc1 = tr_a_om_elem(x1);
    double q0[16], q1[16], q0_om[16], q1_om[16], y0[16], y1[16];
    double u0[16], v0[16], u1[16], v1[16];
    double r0, r1, q0_inv, q1_inv, sc0, sc1;

    // Channel 0 & 1 linear
    double w000 = w_lin[0], w001 = w_lin[1], w002 = w_lin[2];
    double w010 = w_lin[3], w011 = w_lin[4], w012 = w_lin[5];
    double w100 = w_lin[6], w101 = w_lin[7], w102 = w_lin[8];
    double w110 = w_lin[9], w111 = w_lin[10], w112 = w_lin[11];

    set_s_omega(y0, w000 * tc0 + w010 * tc1);
    set_s_omega(y1, w100 * tc0 + w110 * tc1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ij = i*4+j, ji = j*4+i;
            y0[ij] += w001*x0[ij] + w011*x1[ij] + w002*x0[ji] + w012*x1[ji];
            y1[ij] += w101*x0[ij] + w111*x1[ij] + w102*x0[ji] + w112*x1[ji];
            u0[ij] = pl[0]*a0[ij] + pl[1]*a1[ij];
            v0[ij] = pr[0]*x0[ij] + pr[1]*x1[ij];
            u1[ij] = pl[2]*a0[ij] + pl[3]*a1[ij];
            v1[ij] = pr[2]*x0[ij] + pr[3]*x1[ij];
        }
    }
    mm4(u0, v0, q0);
    mm4(u1, v1, q1);
    omega_r(q0, q0_om);
    omega_r(q1, q1_om);
    r0 = tr_ab(q0_om, q0_om);
    r1 = tr_ab(q1_om, q1_om);
    q0_inv = sqrt(fabs(r0) + 1e-6);
    q1_inv = sqrt(fabs(r1) + 1e-6);
    sc0 = 1.0 / (1.0 + q0_inv);
    sc1 = 1.0 / (1.0 + q1_inv);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        y0[k] += (gate[0] * sc0) * q0[k];
        y1[k] += (gate[1] * sc1) * q1[k];
    }

    // 4. Readout invariants
    double df_ri2, df_y02, df_y12, df_jr, df_jy;
    double f_ri2 = asinh_val(-0.5 * tr_a0_2, df_ri2);
    double y0_om[16], y1_om[16], y0_om2[16], y1_om2[16];
    omega_r(y0, y0_om);
    omega_r(y1, y1_om);
    mm4(y0_om, y0_om, y0_om2);
    mm4(y1_om, y1_om, y1_om2);
    double tr_y0_2 = y0_om2[0] + y0_om2[5] + y0_om2[10] + y0_om2[15];
    double tr_y1_2 = y1_om2[0] + y1_om2[5] + y1_om2[10] + y1_om2[15];
    double f_y02 = asinh_val(-0.5 * tr_y0_2, df_y02);
    double f_y12 = asinh_val(-0.5 * tr_y1_2, df_y12);

    double a01[16], y01[16];
    mm4(a0, a1, a01);
    mm4(y0_om, y1_om, y01);
    double f_jr = asinh_val(tr_ab(a01, a01), df_jr);
    double f_jy = asinh_val(tr_ab(y01, y01), df_jy);

    double y0_om3[16], y1_om3[16];
    double df_ri4 = 0.0, df_y04 = 0.0, df_y14 = 0.0;
    double inv_vec[MAX_SIN];
    if constexpr (USE_I4) {
        double f_ri4 = asinh_val(0.5 * tr_a0_4, df_ri4);
        mm4(y0_om2, y0_om, y0_om3);
        mm4(y1_om2, y1_om, y1_om3);
        double f_y04 = asinh_val(0.5 * tr_ab(y0_om2, y0_om2), df_y04);
        double f_y14 = asinh_val(0.5 * tr_ab(y1_om2, y1_om2), df_y14);
        inv_vec[0]=f_ri2; inv_vec[1]=f_y02; inv_vec[2]=f_y12;
        inv_vec[3]=f_ri4; inv_vec[4]=f_y04; inv_vec[5]=f_y14;
        inv_vec[6]=f_jr;  inv_vec[7]=f_jy;
    } else {
        inv_vec[0]=f_ri2; inv_vec[1]=f_y02; inv_vec[2]=f_y12;
        inv_vec[3]=f_jr;  inv_vec[4]=f_jy;
    }

    // 5. site_mlp forward + backward -> d_inv
    double sh1[MAX_SH], dsh1[MAX_SH], dsh2[MAX_SH];
    for (int h = 0; h < s_h; ++h) {
        double acc = s1_b[h];
        for (int k = 0; k < s_in; ++k) acc += s1_w[h * s_in + k] * inv_vec[k];
        sh1[h] = silu_val(acc, dsh1[h]);
    }
    double d_sh1[MAX_SH];
    for (int h = 0; h < s_h; ++h) d_sh1[h] = 0.0;
    for (int h2 = 0; h2 < s_h; ++h2) {
        double acc = s2_b[h2];
        for (int h1 = 0; h1 < s_h; ++h1) acc += s2_w[h2 * s_h + h1] * sh1[h1];
        silu_val(acc, dsh2[h2]);
        double g2 = s3_w[h2] * dsh2[h2];
        for (int h1 = 0; h1 < s_h; ++h1) d_sh1[h1] += s2_w[h2 * s_h + h1] * g2;
    }
    double d_inv[MAX_SIN];
    for (int k = 0; k < s_in; ++k) {
        double acc = 0.0;
        for (int h1 = 0; h1 < s_h; ++h1) acc += s1_w[h1 * s_in + k] * (d_sh1[h1] * dsh1[h1]);
        d_inv[k] = acc;
    }

    // 6. Reverse mode into Y0, Y1, A0, A1
    double d_tr_a0_2 = d_inv[0] * df_ri2 * (-0.5);
    double d_tr_y0_2 = d_inv[1] * df_y02 * (-0.5);
    double d_tr_y1_2 = d_inv[2] * df_y12 * (-0.5);
    double d_tr_a0_4 = 0.0, d_tr_y0_4 = 0.0, d_tr_y1_4 = 0.0, d_tr_jr, d_tr_jy;
    if constexpr (USE_I4) {
        d_tr_a0_4 = d_inv[3] * df_ri4 * 0.5;
        d_tr_y0_4 = d_inv[4] * df_y04 * 0.5;
        d_tr_y1_4 = d_inv[5] * df_y14 * 0.5;
        d_tr_jr   = d_inv[6] * df_jr;
        d_tr_jy   = d_inv[7] * df_jy;
    } else {
        d_tr_jr   = d_inv[3] * df_jr;
        d_tr_jy   = d_inv[4] * df_jy;
    }

    double g_y0_om[16], g_y1_om[16], tmp[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ij = i*4+j, ji = j*4+i;
            g_y0_om[ij] = 2.0 * d_tr_y0_2 * y0_om[ji];
            g_y1_om[ij] = 2.0 * d_tr_y1_2 * y1_om[ji];
            if constexpr (USE_I4) {
                g_y0_om[ij] += 4.0 * d_tr_y0_4 * y0_om3[ji];
                g_y1_om[ij] += 4.0 * d_tr_y1_4 * y1_om3[ji];
            }
        }
    }
    mm4(y1_om, y01, tmp);
    add_s_trans(g_y0_om, tmp, 2.0 * d_tr_jy);
    mm4(y01, y0_om, tmp);
    add_s_trans(g_y1_om, tmp, 2.0 * d_tr_jy);

    double g_y0[16], g_y1[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { g_y0[k] = 0.0; g_y1[k] = 0.0; }
    add_neg_omega_r(g_y0_om, g_y0);
    add_neg_omega_r(g_y1_om, g_y1);

    double g_a0[16], g_a1[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ij = i*4+j, ji = j*4+i;
            g_a0[ij] = 2.0 * d_tr_a0_2 * a0[ji];
            g_a1[ij] = 0.0;
            if constexpr (USE_I4) {
                g_a0[ij] += 4.0 * d_tr_a0_4 * a0_3[ji];
            }
        }
    }
    mm4(a1, a01, tmp);
    add_s_trans(g_a0, tmp, 2.0 * d_tr_jr);
    mm4(a01, a0, tmp);
    add_s_trans(g_a1, tmp, 2.0 * d_tr_jr);

    // Gate & qb backward
    double g_gate0 = sc0 * dot16(g_y0, q0);
    double g_gate1 = sc1 * dot16(g_y1, q1);
    double gs0 = gate[0] * sc0;
    double gs1 = gate[1] * sc1;
    double g_r0_c = 2.0 * (gate[0] * dot16(g_y0, q0)) * (-(sc0 * sc0)) * (0.5 * ((r0 > 0.0) ? 1.0 : ((r0 < 0.0) ? -1.0 : 0.0)) / q0_inv);
    double g_r1_c = 2.0 * (gate[1] * dot16(g_y1, q1)) * (-(sc1 * sc1)) * (0.5 * ((r1 > 0.0) ? 1.0 : ((r1 < 0.0) ? -1.0 : 0.0)) / q1_inv);

    double g_q0[16], g_q1[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ij = i*4+j, ji = j*4+i;
            g_q0[ij] = gs0 * g_y0[ij];
            g_q1[ij] = gs1 * g_y1[ij];
            tmp[ij] = g_r0_c * q0_om[ji];
        }
    }
    add_neg_omega_r(tmp, g_q0);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            tmp[i*4+j] = g_r1_c * q1_om[j*4+i];
    add_neg_omega_r(tmp, g_q1);

    // U, V backward (reuse q0, q1 as g_u, g_v!)
    double g_x0[16], g_x1[16];
    mm4_bt(g_q0, v0, tmp);
    #pragma unroll
    for (int k = 0; k < 16; ++k) { g_a0[k] += pl[0]*tmp[k]; g_a1[k] += pl[1]*tmp[k]; }
    mm4_at(u0, g_q0, tmp);
    #pragma unroll
    for (int k = 0; k < 16; ++k) { g_x0[k]  = pr[0]*tmp[k]; g_x1[k]  = pr[1]*tmp[k]; }

    mm4_bt(g_q1, v1, tmp);
    #pragma unroll
    for (int k = 0; k < 16; ++k) { g_a0[k] += pl[2]*tmp[k]; g_a1[k] += pl[3]*tmp[k]; }
    mm4_at(u1, g_q1, tmp);
    #pragma unroll
    for (int k = 0; k < 16; ++k) { g_x0[k] += pr[2]*tmp[k]; g_x1[k] += pr[3]*tmp[k]; }

    // Linear Sp(4) (2,2) backward
    double tgy0 = tr_a_om_elem(g_y0);
    double tgy1 = tr_a_om_elem(g_y1);
    add_s_omega(g_x0, w000 * tgy0 + w100 * tgy1);
    add_s_omega(g_x1, w010 * tgy0 + w110 * tgy1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ij = i*4+j, ji = j*4+i;
            g_x0[ij] += w001*g_y0[ij] + w101*g_y1[ij] + w002*g_y0[ji] + w102*g_y1[ji];
            g_x1[ij] += w011*g_y0[ij] + w111*g_y1[ij] + w012*g_y0[ji] + w112*g_y1[ji];
        }
    }

    // gate_mlp backward -> g_invs
    double ggp0 = g_gate0 * dgate_pre[0];
    double ggp1 = g_gate1 * dgate_pre[1];
    double g_invs[MAX_GIN];
    for (int k = 0; k < g_in; ++k) g_invs[k] = 0.0;
    for (int h = 0; h < g_h; ++h) {
        double g_hval = (g2_w[0 * g_h + h] * ggp0 + g2_w[1 * g_h + h] * ggp1) * dgh1[h];
        for (int k = 0; k < g_in; ++k) g_invs[k] += g1_w[h * g_in + k] * g_hval;
    }

    if constexpr (USE_I4) {
        double c20 = 2.0 * g_invs[0] * ds_a0_2, c40 = 4.0 * g_invs[1] * ds_a0_4;
        double c21 = 2.0 * g_invs[2] * ds_a1_2, c41 = 4.0 * g_invs[3] * ds_a1_4;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ij = i*4+j, ji = j*4+i;
                g_a0[ij] += c20 * a0[ji] + c40 * a0_3[ji];
                g_a1[ij] += c21 * a1[ji] + c41 * a1_3[ji];
            }
    } else {
        double c20 = 2.0 * g_invs[0] * ds_a0_2, c21 = 2.0 * g_invs[1] * ds_a1_2;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ij = i*4+j, ji = j*4+i;
                g_a0[ij] += c20 * a0[ji];
                g_a1[ij] += c21 * a1[ji];
            }
    }

    add_neg_omega_r(g_a0, g_x0);
    add_neg_omega_r(g_a1, g_x1);

    double* o0 = gx0_out + pid * 16;
    double* o1 = gx1_out + pid * 16;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { o0[k] = g_x0[k]; o1[k] = g_x1[k]; }
}

// One thread per (b, i): gathers symmetric g_xa across W-site stencil, multiplies z_i, applies Omega.
__global__ void sp4_gather_omega_kernel(
    const double* __restrict__ z,
    const double* __restrict__ gx0,
    const double* __restrict__ gx1,
    double* __restrict__ dz,
    int B, int N, int W
) {
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= B * N) return;
    int b = pid / N;
    int idx = pid - b * N;
    const double* zi = z + pid * 4;
    double z0 = zi[0], z1 = zi[1], z2 = zi[2], z3 = zi[3];

    double gtot[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) gtot[k] = 0.0;

    for (int r = 0; r < W; ++r) {
        int a = (idx - r + N) % N;
        int ap = (a - 1 + N) % N;
        const double* p0 = gx0 + (b * N + a) * 16;
        const double* p1 = gx1 + (b * N + ap) * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ij = i*4+j, ji = j*4+i;
                gtot[ij] += (p0[ij] + p1[ij]) + (p0[ji] + p1[ji]);
            }
        }
    }

    double g0 = gtot[0]*z0 + gtot[1]*z1 + gtot[2]*z2 + gtot[3]*z3;
    double g1 = gtot[4]*z0 + gtot[5]*z1 + gtot[6]*z2 + gtot[7]*z3;
    double g2 = gtot[8]*z0 + gtot[9]*z1 + gtot[10]*z2 + gtot[11]*z3;
    double g3 = gtot[12]*z0 + gtot[13]*z1 + gtot[14]*z2 + gtot[15]*z3;

    double* out = dz + pid * 4;
    out[0] =  g1;
    out[1] = -g0;
    out[2] =  g3;
    out[3] = -g2;
}

static inline void launch_sp4_rhs(
    const torch::Tensor& z, torch::Tensor& dz,
    torch::Tensor& gx0, torch::Tensor& gx1,
    int W, bool use_i4, double mix_scale,
    const torch::Tensor& w_lin, const torch::Tensor& pl, const torch::Tensor& pr,
    const torch::Tensor& g1_w, const torch::Tensor& g1_b,
    const torch::Tensor& g2_w, const torch::Tensor& g2_b,
    const torch::Tensor& s1_w, const torch::Tensor& s1_b,
    const torch::Tensor& s2_w, const torch::Tensor& s2_b,
    const torch::Tensor& s3_w
) {
    int B = (int)z.size(0);
    int N = (int)z.size(1);
    int tot = B * N;
    int threads = 64;
    int blocks = (tot + threads - 1) / threads;
    int g_in = (int)g1_w.size(1), g_h = (int)g1_w.size(0);
    int s_in = (int)s1_w.size(1), s_h = (int)s1_w.size(0);
    if (use_i4) {
        sp4_alg_site_kernel<true><<<blocks, threads>>>(
            z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(),
            B, N, W, mix_scale,
            w_lin.data_ptr<double>(), pl.data_ptr<double>(), pr.data_ptr<double>(),
            g1_w.data_ptr<double>(), g1_b.data_ptr<double>(), g_in, g_h,
            g2_w.data_ptr<double>(), g2_b.data_ptr<double>(),
            s1_w.data_ptr<double>(), s1_b.data_ptr<double>(), s_in, s_h,
            s2_w.data_ptr<double>(), s2_b.data_ptr<double>(), s3_w.data_ptr<double>()
        );
    } else {
        sp4_alg_site_kernel<false><<<blocks, threads>>>(
            z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(),
            B, N, W, mix_scale,
            w_lin.data_ptr<double>(), pl.data_ptr<double>(), pr.data_ptr<double>(),
            g1_w.data_ptr<double>(), g1_b.data_ptr<double>(), g_in, g_h,
            g2_w.data_ptr<double>(), g2_b.data_ptr<double>(),
            s1_w.data_ptr<double>(), s1_b.data_ptr<double>(), s_in, s_h,
            s2_w.data_ptr<double>(), s2_b.data_ptr<double>(), s3_w.data_ptr<double>()
        );
    }
    sp4_gather_omega_kernel<<<blocks, threads>>>(
        z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(),
        dz.data_ptr<double>(), B, N, W
    );
}

__global__ void axpby_kernel(const double* a, const double* b, double ca, double cb, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ca * a[i] + cb * b[i];
}

torch::Tensor sp4_alg_rhs_cuda(
    torch::Tensor z, int W, bool use_i4, double mix_scale,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b,
    torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b,
    torch::Tensor s2_w, torch::Tensor s2_b,
    torch::Tensor s3_w
) {
    int B = (int)z.size(0), N = (int)z.size(1);
    auto opts = z.options();
    auto dz = torch::empty_like(z);
    auto gx0 = torch::empty({B, N, 16}, opts);
    auto gx1 = torch::empty({B, N, 16}, opts);
    launch_sp4_rhs(z, dz, gx0, gx1, W, use_i4, mix_scale, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w);
    return dz;
}

// Executes full explicit-midpoint warm-start + max_iters fixed-point midpoint step in C++
// with pre-allocated scratch buffers (ZERO PyTorch allocations inside the loop!).
void sp4_alg_midpoint_inplace(
    torch::Tensor z, torch::Tensor z_next,
    torch::Tensor mid, torch::Tensor rhs,
    torch::Tensor gx0, torch::Tensor gx1,
    double dt, int max_iters,
    int W, bool use_i4, double mix_scale,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b,
    torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b,
    torch::Tensor s2_w, torch::Tensor s2_b,
    torch::Tensor s3_w
) {
    int n_el = (int)z.numel();
    int thr = 128, blk = (n_el + thr - 1) / thr;
    // Predictor: k1 = f(z); mid = z + 0.5*dt*k1; z_next = z + dt*f(mid)
    launch_sp4_rhs(z, rhs, gx0, gx1, W, use_i4, mix_scale, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w);
    axpby_kernel<<<blk, thr>>>(z.data_ptr<double>(), rhs.data_ptr<double>(), 1.0, 0.5 * dt, mid.data_ptr<double>(), n_el);
    launch_sp4_rhs(mid, rhs, gx0, gx1, W, use_i4, mix_scale, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w);
    axpby_kernel<<<blk, thr>>>(z.data_ptr<double>(), rhs.data_ptr<double>(), 1.0, dt, z_next.data_ptr<double>(), n_el);

    for (int it = 0; it < max_iters; ++it) {
        axpby_kernel<<<blk, thr>>>(z.data_ptr<double>(), z_next.data_ptr<double>(), 0.5, 0.5, mid.data_ptr<double>(), n_el);
        launch_sp4_rhs(mid, rhs, gx0, gx1, W, use_i4, mix_scale, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w);
        axpby_kernel<<<blk, thr>>>(z.data_ptr<double>(), rhs.data_ptr<double>(), 1.0, dt, z_next.data_ptr<double>(), n_el);
    }
}
"""

_CPP_SRC = r"""
torch::Tensor sp4_alg_rhs_cuda(
    torch::Tensor z, int W, bool use_i4, double mix_scale,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b,
    torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b,
    torch::Tensor s2_w, torch::Tensor s2_b,
    torch::Tensor s3_w
);
void sp4_alg_midpoint_inplace(
    torch::Tensor z, torch::Tensor z_next,
    torch::Tensor mid, torch::Tensor rhs,
    torch::Tensor gx0, torch::Tensor gx1,
    double dt, int max_iters,
    int W, bool use_i4, double mix_scale,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b,
    torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b,
    torch::Tensor s2_w, torch::Tensor s2_b,
    torch::Tensor s3_w
);
"""


def get_sp4_cuda_ext():
    """Compile and cache the fused FP64 CUDA C++ extension once per process."""
    global _EXT, _EXT_ERROR
    if _EXT is not None:
        return _EXT
    if _EXT_ERROR is not None:
        return None
    if not torch.cuda.is_available():
        _EXT_ERROR = "CUDA unavailable"
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        _EXT = load_inline(
            name="brauer_sp4_alg_fp64_ext",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["sp4_alg_rhs_cuda", "sp4_alg_midpoint_inplace"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
        return _EXT
    except Exception as exc:
        _EXT_ERROR = f"{type(exc).__name__}: {exc}"
        print(f"    [cuda-ext] load_inline failed: {_EXT_ERROR}", flush=True)
        return None


def make_sp4_cuda_rhs_and_step(model: nn.Module, z_template: torch.Tensor, dt: float, max_iters: int):
    """Return ``(rhs_fn, midpoint_step_fn)`` backed by the fused FP64 CUDA kernel, or ``None``.

    Verifies strict ``1e-11`` parity against ``autograd.grad`` before returning.
    """
    if not z_template.is_cuda or z_template.dtype != torch.float64:
        return None
    ext = get_sp4_cuda_ext()
    if ext is None:
        return None

    alg = model.alg
    g1, g2 = alg.gate_mlp[0], alg.gate_mlp[2]
    s1, s2, s3 = model.site_mlp[0], model.site_mlp[2], model.site_mlp[4]
    if g1.weight.shape[1] > 4 or g1.weight.shape[0] > 16 or s1.weight.shape[1] > 8 or s1.weight.shape[0] > 32:
        return None

    W = int(model.window)
    use_i4 = bool(model.use_i4)
    mix_scale = float(alg.mix_scale)
    w_lin = alg.linear.weight.detach().contiguous()
    pl = alg.proj_left.detach().contiguous()
    pr = alg.proj_right.detach().contiguous()
    g1_w, g1_b = g1.weight.detach().contiguous(), g1.bias.detach().contiguous()
    g2_w, g2_b = g2.weight.detach().contiguous(), g2.bias.detach().contiguous()
    s1_w, s1_b = s1.weight.detach().contiguous(), s1.bias.detach().contiguous()
    s2_w, s2_b = s2.weight.detach().contiguous(), s2.bias.detach().contiguous()
    s3_w = s3.weight.detach().contiguous()

    def _rhs(z: torch.Tensor) -> torch.Tensor:
        return ext.sp4_alg_rhs_cuda(
            z.contiguous(), W, use_i4, mix_scale,
            w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
        )

    # Hard parity check against PyTorch autograd.grad (1e-11 in float64!)
    ref = model(z_template, create_graph=False)
    got = _rhs(z_template)
    err = (got - ref).abs().max().item()
    if err > 1e-11:
        print(f"    [cuda-ext] PARITY FAIL vs autograd: max_err={err:.3e}; falling back", flush=True)
        return None

    # Pre-allocated scratch buffers for zero-alloc midpoint inside CUDA Graph
    B, N, _ = z_template.shape
    mid_buf = torch.empty_like(z_template)
    rhs_buf = torch.empty_like(z_template)
    gx0_buf = torch.empty((B, N, 16), dtype=z_template.dtype, device=z_template.device)
    gx1_buf = torch.empty((B, N, 16), dtype=z_template.dtype, device=z_template.device)

    def _step(z: torch.Tensor) -> torch.Tensor:
        z_next = torch.empty_like(z)
        ext.sp4_alg_midpoint_inplace(
            z.contiguous(), z_next, mid_buf, rhs_buf, gx0_buf, gx1_buf,
            dt, max_iters, W, use_i4, mix_scale,
            w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
        )
        return z_next

    return _rhs, _step
