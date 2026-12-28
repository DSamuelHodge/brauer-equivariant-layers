"""Fused register-resident cooperative-warp FP64 CUDA C++ kernels (v3b & v4) for BrauerAlgSympGNN.

Compiles via ``torch.utils.cpp_extension.load_inline`` on CUDA (requires ``ninja``)
and collapses the ENTIRE per-site ``BrauerAlgSympGNN`` RHS —
local ``W``-site moment tensors ``X_a, X_b`` (sharing ``W-1`` outer products),
``Sp(4) (2,2)`` linear map, bilinear ``X Omega X``, Williamson traces ``r=2(,4)``,
cross-site ``J_{ab}``, ``gate_mlp``, cooperative 32-lane ``site_mlp``, and exact
reverse-mode ``dH/dX_a, dH/dX_b`` — into **one warp per ``(b, site)``** using
pure warp shuffles (1 ``double`` per ``4x4`` matrix per lane => zero register spills,
all GPU SMs saturated).

Kernel tiers:
  - ``v3b`` (PR #12 baseline, verified live on NVIDIA L4, D=64, B=6, N=16, max_iters=12):
      28 sequential launches per step (2 kernels x 14 evaluations);
      ``BrauerAlg (full)`` ``0.704 ms/step`` (parity ``3.11e-14``),
      ``BrauerAlg (trace_r2)`` ``0.587 ms/step`` (parity ``9.77e-15``).
  - ``v4_noncoop`` (PR #13):
      Templated exact-width MLP & window unrolling (``W=4, G_H=8, S_H=24``) +
      block-local ``__shared__`` packed weight cache (<= 7.2 KB, CUDA-Graph safe).
  - ``v4_coop`` (PR #13):
      Single-launch persistent cooperative-grid implicit midpoint
      (``cooperative_groups::this_grid().sync()``): collapses ALL 28 kernel launches
      into **1 launch per step**, loads weights into ``__shared__`` **once**, and
      keeps ``z, mid, gx0, gx1`` resident in L2 cache (~24 KB).
      Also provides an optional 3rd-order quadratic Lagrange predictor
      (``mid_0 = (15 z_n - 10 z_{n-1} + 3 z_{n-2}) / 8``) to skip the Euler + first
      correction stages and reach the same Casimir floor with fewer iterations.

Set ``BRAUER_CUDA_PTXAS=1`` to print ``ptxas -v`` register counts and spill stats.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

_EXT = None
_EXT_ERROR: str | None = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cmath>

namespace cg = cooperative_groups;

#define MASK4  0x0000000fu
#define MASK16 0x0000ffffu
#define MASK32 0xffffffffu

__device__ __forceinline__ double shfl4(double val, int src)  { return __shfl_sync(MASK4, val, src, 4); }
__device__ __forceinline__ double shfl16(double val, int src) { return __shfl_sync(MASK16, val, src, 16); }
__device__ __forceinline__ double shfl32(double val, int src) { return __shfl_sync(MASK32, val, src, 32); }

__device__ __forceinline__ double sum16(double v) {
    v += __shfl_xor_sync(MASK16, v, 8, 16);
    v += __shfl_xor_sync(MASK16, v, 4, 16);
    v += __shfl_xor_sync(MASK16, v, 2, 16);
    v += __shfl_xor_sync(MASK16, v, 1, 16);
    return v;
}
__device__ __forceinline__ double sum32(double v) {
    v += __shfl_xor_sync(MASK32, v, 16, 32);
    v += __shfl_xor_sync(MASK32, v, 8, 32);
    v += __shfl_xor_sync(MASK32, v, 4, 32);
    v += __shfl_xor_sync(MASK32, v, 2, 32);
    v += __shfl_xor_sync(MASK32, v, 1, 32);
    return v;
}

__device__ __forceinline__ double tr16(double v, int i, int j) { return sum16((i == j) ? v : 0.0); }
__device__ __forceinline__ double mm4(double a, double b, int i, int j) {
    double acc = 0.0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) acc += shfl16(a, i*4 + k) * shfl16(b, k*4 + j);
    return acc;
}
__device__ __forceinline__ double mm4_bt(double a, double b, int i, int j) {
    double acc = 0.0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) acc += shfl16(a, i*4 + k) * shfl16(b, j*4 + k);
    return acc;
}
__device__ __forceinline__ double mm4_at(double a, double b, int i, int j) {
    double acc = 0.0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) acc += shfl16(a, k*4 + i) * shfl16(b, k*4 + j);
    return acc;
}
__device__ __forceinline__ double trans16(double v, int i, int j) { return shfl16(v, j*4 + i); }
__device__ __forceinline__ double omega_r(double m, int i, int j) { return (((j & 1) == 0) ? -1.0 : 1.0) * shfl16(m, i*4 + (j ^ 1)); }
__device__ __forceinline__ double neg_omega_r(double m, int i, int j) { return (((j & 1) == 0) ? 1.0 : -1.0) * shfl16(m, i*4 + (j ^ 1)); }
__device__ __forceinline__ double omega_elem(int i, int j) { return ((i ^ 1) == j) ? (((i & 1) == 0) ? 1.0 : -1.0) : 0.0; }
__device__ __forceinline__ double silu_val(double u, double& du) { double s = 1.0 / (1.0 + exp(-u)); du = s * (1.0 + u * (1.0 - s)); return u * s; }
__device__ __forceinline__ double asinh_val(double u, double& du) { du = rsqrt(u * u + 1.0); return asinh(u); }

// ---------------------------------------------------------------------------
// v3b baseline (PR #12): dynamic widths, global-pointer weights, 2 kernels/iter
// ---------------------------------------------------------------------------
template <bool USE_I4>
__global__ void __launch_bounds__(32) sp4_alg_site_v3(
    const double* __restrict__ z,
    double* __restrict__ gx0_out,
    double* __restrict__ gx1_out,
    int B, int N, int W, double mix_scale,
    double bw0, double bw1,
    const double* __restrict__ w_lin,
    const double* __restrict__ pl, const double* __restrict__ pr,
    const double* __restrict__ g1_w, const double* __restrict__ g1_b, int g_in, int g_h,
    const double* __restrict__ g2_w, const double* __restrict__ g2_b,
    const double* __restrict__ s1_w, const double* __restrict__ s1_b, int s_in, int s_h,
    const double* __restrict__ s2_w, const double* __restrict__ s2_b,
    const double* __restrict__ s3_w
) {
    int pid = blockIdx.x;
    if (pid >= B * N) return;
    int lane = threadIdx.x;
    bool active16 = (lane < 16);
    int l16 = lane & 15;
    int i = l16 >> 2, j = l16 & 3;
    int b = pid / N, a = pid - b * N;
    const double* zb = z + (b * N) * 4;
    double om_ij = omega_elem(i, j);

    double x0=0, x1=0, a0=0, a1=0, a0_2=0, a1_2=0, a0_3=0, a1_3=0;
    double tr_a0_2=0, tr_a0_4=0, ds_a0_2=0, ds_a1_2=0, ds_a0_4=0, ds_a1_4=0;
    double gh1[16], dgh1[16];
    double gate0=0, gate1=0, dgp0=0, dgp1=0;
    double w000=w_lin[0], w001=w_lin[1], w002=w_lin[2];
    double w010=w_lin[3], w011=w_lin[4], w012=w_lin[5];
    double w100=w_lin[6], w101=w_lin[7], w102=w_lin[8];
    double w110=w_lin[9], w111=w_lin[10], w112=w_lin[11];
    double u0=0, v0=0, u1=0, v1=0, q0=0, q1=0, q0_om=0, q1_om=0, r0=0, r1=0, q0_inv=0, q1_inv=0, sc0=0, sc1=0;
    double y0_om=0, y1_om=0, y0_om2=0, y1_om2=0, y0_om3=0, y1_om3=0, a01=0, y01=0;
    double df_ri2=0, df_y02=0, df_y12=0, df_ri4=0, df_y04=0, df_y14=0, df_jr=0, df_jy=0;
    double inv_vec[8] = {0,0,0,0,0,0,0,0};

    if (active16) {
        double mid_s = 0.0;
        for (int r = 1; r < W; ++r) {
            const double* zi = zb + ((a + r) % N) * 4;
            mid_s += zi[i] * zi[j];
        }
        const double* zs = zb + a * 4;
        const double* ze = zb + ((a + W) % N) * 4;
        x0 = mid_s + zs[i] * zs[j];
        x1 = mid_s + ze[i] * ze[j];

        a0 = omega_r(x0, i, j); a1 = omega_r(x1, i, j);
        a0_2 = mm4(a0, a0, i, j); a1_2 = mm4(a1, a1, i, j);
        tr_a0_2 = tr16(a0_2, i, j);
        double tr_a1_2 = tr16(a1_2, i, j);
        double s_a0_2 = asinh_val(tr_a0_2, ds_a0_2);
        double s_a1_2 = asinh_val(tr_a1_2, ds_a1_2);
        double invs[4];
        if constexpr (USE_I4) {
            a0_3 = mm4(a0_2, a0, i, j); a1_3 = mm4(a1_2, a1, i, j);
            tr_a0_4 = sum16(a0_2 * trans16(a0_2, i, j));
            double tr_a1_4 = sum16(a1_2 * trans16(a1_2, i, j));
            double s_a0_4 = asinh_val(tr_a0_4, ds_a0_4);
            double s_a1_4 = asinh_val(tr_a1_4, ds_a1_4);
            invs[0]=s_a0_2; invs[1]=s_a0_4; invs[2]=s_a1_2; invs[3]=s_a1_4;
        } else {
            invs[0]=s_a0_2; invs[1]=s_a1_2;
        }
        for (int h = 0; h < g_h; ++h) {
            double acc = g1_b[h];
            for (int k = 0; k < g_in; ++k) acc += g1_w[h * g_in + k] * invs[k];
            gh1[h] = silu_val(acc, dgh1[h]);
        }
        double a_0 = g2_b[0], a_1 = g2_b[1];
        for (int h = 0; h < g_h; ++h) { a_0 += g2_w[h]*gh1[h]; a_1 += g2_w[g_h+h]*gh1[h]; }
        double t0 = tanh(a_0), t1 = tanh(a_1);
        gate0 = mix_scale * t0; dgp0 = mix_scale * (1.0 - t0*t0);
        gate1 = mix_scale * t1; dgp1 = mix_scale * (1.0 - t1*t1);

        double tc0 = sum16(x0 * om_ij), tc1 = sum16(x1 * om_ij);
        double x0_t = trans16(x0, i, j), x1_t = trans16(x1, i, j);
        double y0 = (w000*tc0 + w010*tc1 + bw0)*om_ij + w001*x0 + w011*x1 + w002*x0_t + w012*x1_t;
        double y1 = (w100*tc0 + w110*tc1 + bw1)*om_ij + w101*x0 + w111*x1 + w102*x0_t + w112*x1_t;

        u0 = pl[0]*a0 + pl[1]*a1; v0 = pr[0]*x0 + pr[1]*x1;
        u1 = pl[2]*a0 + pl[3]*a1; v1 = pr[2]*x0 + pr[3]*x1;
        q0 = mm4(u0, v0, i, j); q1 = mm4(u1, v1, i, j);
        q0_om = omega_r(q0, i, j); q1_om = omega_r(q1, i, j);
        r0 = sum16(q0_om * trans16(q0_om, i, j));
        r1 = sum16(q1_om * trans16(q1_om, i, j));
        q0_inv = sqrt(fabs(r0) + 1e-6); q1_inv = sqrt(fabs(r1) + 1e-6);
        sc0 = 1.0 / (1.0 + q0_inv); sc1 = 1.0 / (1.0 + q1_inv);
        y0 += (gate0 * sc0) * q0; y1 += (gate1 * sc1) * q1;

        inv_vec[0] = asinh_val(-0.5 * tr_a0_2, df_ri2);
        y0_om = omega_r(y0, i, j); y1_om = omega_r(y1, i, j);
        y0_om2 = mm4(y0_om, y0_om, i, j); y1_om2 = mm4(y1_om, y1_om, i, j);
        inv_vec[1] = asinh_val(-0.5 * tr16(y0_om2, i, j), df_y02);
        inv_vec[2] = asinh_val(-0.5 * tr16(y1_om2, i, j), df_y12);
        a01 = mm4(a0, a1, i, j); y01 = mm4(y0_om, y1_om, i, j);
        double f_jr = asinh_val(sum16(a01 * trans16(a01, i, j)), df_jr);
        double f_jy = asinh_val(sum16(y01 * trans16(y01, i, j)), df_jy);
        if constexpr (USE_I4) {
            inv_vec[3] = asinh_val(0.5 * tr_a0_4, df_ri4);
            y0_om3 = mm4(y0_om2, y0_om, i, j); y1_om3 = mm4(y1_om2, y1_om, i, j);
            inv_vec[4] = asinh_val(0.5 * sum16(y0_om2 * trans16(y0_om2, i, j)), df_y04);
            inv_vec[5] = asinh_val(0.5 * sum16(y1_om2 * trans16(y1_om2, i, j)), df_y14);
            inv_vec[6] = f_jr; inv_vec[7] = f_jy;
        } else {
            inv_vec[3] = f_jr; inv_vec[4] = f_jy;
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) inv_vec[k] = shfl32(inv_vec[k], 0);

    double sh1_h = 0.0, dsh1_h = 0.0, g2_h = 0.0;
    if (lane < s_h) {
        double acc = s1_b[lane];
        for (int k = 0; k < s_in; ++k) acc += s1_w[lane * s_in + k] * inv_vec[k];
        sh1_h = silu_val(acc, dsh1_h);
    }
    double acc2 = (lane < s_h) ? s2_b[lane] : 0.0;
    for (int h1 = 0; h1 < s_h; ++h1) {
        double v = shfl32(sh1_h, h1);
        if (lane < s_h) acc2 += s2_w[lane * s_h + h1] * v;
    }
    if (lane < s_h) {
        double ds2; silu_val(acc2, ds2);
        g2_h = s3_w[lane] * ds2;
    }
    double d_sh1_my = 0.0;
    for (int h2 = 0; h2 < s_h; ++h2) {
        double g2v = shfl32(g2_h, h2);
        if (lane < s_h) d_sh1_my += s2_w[h2 * s_h + lane] * g2v;
    }
    double dsh1_scaled = (lane < s_h) ? (d_sh1_my * dsh1_h) : 0.0;

    double d_inv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double contrib = (lane < s_h && k < s_in) ? (s1_w[lane * s_in + k] * dsh1_scaled) : 0.0;
        d_inv[k] = sum32(contrib);
    }

    if (!active16) return;

    double d_tr_a0_2 = d_inv[0] * df_ri2 * (-0.5);
    double d_tr_y0_2 = d_inv[1] * df_y02 * (-0.5);
    double d_tr_y1_2 = d_inv[2] * df_y12 * (-0.5);
    double d_tr_a0_4=0, d_tr_y0_4=0, d_tr_y1_4=0, d_tr_jr, d_tr_jy;
    if constexpr (USE_I4) {
        d_tr_a0_4 = d_inv[3] * df_ri4 * 0.5;
        d_tr_y0_4 = d_inv[4] * df_y04 * 0.5;
        d_tr_y1_4 = d_inv[5] * df_y14 * 0.5;
        d_tr_jr = d_inv[6] * df_jr; d_tr_jy = d_inv[7] * df_jy;
    } else {
        d_tr_jr = d_inv[3] * df_jr; d_tr_jy = d_inv[4] * df_jy;
    }

    double g_y0_om = 2.0 * d_tr_y0_2 * trans16(y0_om, i, j);
    double g_y1_om = 2.0 * d_tr_y1_2 * trans16(y1_om, i, j);
    if constexpr (USE_I4) {
        g_y0_om += 4.0 * d_tr_y0_4 * trans16(y0_om3, i, j);
        g_y1_om += 4.0 * d_tr_y1_4 * trans16(y1_om3, i, j);
    }
    g_y0_om += 2.0 * d_tr_jy * trans16(mm4(y1_om, y01, i, j), i, j);
    g_y1_om += 2.0 * d_tr_jy * trans16(mm4(y01, y0_om, i, j), i, j);
    double g_y0 = neg_omega_r(g_y0_om, i, j);
    double g_y1 = neg_omega_r(g_y1_om, i, j);

    double g_a0 = 2.0 * d_tr_a0_2 * trans16(a0, i, j);
    double g_a1 = 0.0;
    if constexpr (USE_I4) g_a0 += 4.0 * d_tr_a0_4 * trans16(a0_3, i, j);
    g_a0 += 2.0 * d_tr_jr * trans16(mm4(a1, a01, i, j), i, j);
    g_a1 += 2.0 * d_tr_jr * trans16(mm4(a01, a0, i, j), i, j);

    double d0 = sum16(g_y0 * q0), d1 = sum16(g_y1 * q1);
    double g_gate0 = sc0 * d0, g_gate1 = sc1 * d1;
    double g_r0_c = 2.0 * (gate0 * d0) * (-(sc0*sc0)) * (0.5 * ((r0 > 0.0) ? 1.0 : ((r0 < 0.0) ? -1.0 : 0.0)) / q0_inv);
    double g_r1_c = 2.0 * (gate1 * d1) * (-(sc1*sc1)) * (0.5 * ((r1 > 0.0) ? 1.0 : ((r1 < 0.0) ? -1.0 : 0.0)) / q1_inv);
    double g_q0 = (gate0 * sc0) * g_y0 + neg_omega_r(g_r0_c * trans16(q0_om, i, j), i, j);
    double g_q1 = (gate1 * sc1) * g_y1 + neg_omega_r(g_r1_c * trans16(q1_om, i, j), i, j);

    double gu0 = mm4_bt(g_q0, v0, i, j), gv0 = mm4_at(u0, g_q0, i, j);
    double gu1 = mm4_bt(g_q1, v1, i, j), gv1 = mm4_at(u1, g_q1, i, j);
    g_a0 += pl[0]*gu0 + pl[2]*gu1; g_a1 += pl[1]*gu0 + pl[3]*gu1;
    double g_x0 = pr[0]*gv0 + pr[2]*gv1; double g_x1 = pr[1]*gv0 + pr[3]*gv1;

    double tgy0 = sum16(g_y0 * om_ij), tgy1 = sum16(g_y1 * om_ij);
    double gy0_t = trans16(g_y0, i, j), gy1_t = trans16(g_y1, i, j);
    g_x0 += (w000*tgy0 + w100*tgy1)*om_ij + w001*g_y0 + w101*g_y1 + w002*gy0_t + w102*gy1_t;
    g_x1 += (w010*tgy0 + w110*tgy1)*om_ij + w011*g_y0 + w111*g_y1 + w012*gy0_t + w112*gy1_t;

    double ggp0 = g_gate0 * dgp0, ggp1 = g_gate1 * dgp1;
    double g_invs[4] = {0,0,0,0};
    for (int h = 0; h < g_h; ++h) {
        double ghv = (g2_w[h]*ggp0 + g2_w[g_h+h]*ggp1) * dgh1[h];
        for (int k = 0; k < g_in; ++k) g_invs[k] += g1_w[h * g_in + k] * ghv;
    }
    if constexpr (USE_I4) {
        g_a0 += 2.0*g_invs[0]*ds_a0_2*trans16(a0,i,j) + 4.0*g_invs[1]*ds_a0_4*trans16(a0_3,i,j);
        g_a1 += 2.0*g_invs[2]*ds_a1_2*trans16(a1,i,j) + 4.0*g_invs[3]*ds_a1_4*trans16(a1_3,i,j);
    } else {
        g_a0 += 2.0*g_invs[0]*ds_a0_2*trans16(a0,i,j);
        g_a1 += 2.0*g_invs[1]*ds_a1_2*trans16(a1,i,j);
    }
    g_x0 += neg_omega_r(g_a0, i, j);
    g_x1 += neg_omega_r(g_a1, i, j);

    gx0_out[pid * 16 + l16] = g_x0;
    gx1_out[pid * 16 + l16] = g_x1;
}

__global__ void sp4_gather_omega_update_v3(
    const double* __restrict__ z_eval,
    const double* __restrict__ base_z,
    const double* __restrict__ gx0,
    const double* __restrict__ gx1,
    double* __restrict__ out_z,
    double* __restrict__ out_mid,
    double scale,
    int B, int N, int W
) {
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= B * N) return;
    int b = pid / N, idx = pid - b * N;
    const double* zi = z_eval + pid * 4;
    double z0=zi[0], z1=zi[1], z2=zi[2], z3=zi[3];
    double g0=0, g1=0, g2=0, g3=0;
    for (int r = 0; r < W; ++r) {
        int a = (idx - r + N) % N;
        int ap = (a - 1 + N) % N;
        const double* p0 = gx0 + (b*N + a)*16;
        const double* p1 = gx1 + (b*N + ap)*16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            double zj = (j==0)?z0:((j==1)?z1:((j==2)?z2:z3));
            g0 += ((p0[0*4+j]+p1[0*4+j]) + (p0[j*4+0]+p1[j*4+0])) * zj;
            g1 += ((p0[1*4+j]+p1[1*4+j]) + (p0[j*4+1]+p1[j*4+1])) * zj;
            g2 += ((p0[2*4+j]+p1[2*4+j]) + (p0[j*4+2]+p1[j*4+2])) * zj;
            g3 += ((p0[3*4+j]+p1[3*4+j]) + (p0[j*4+3]+p1[j*4+3])) * zj;
        }
    }
    const double* bz = base_z + pid * 4;
    double n0 = bz[0] + scale *  g1;
    double n1 = bz[1] + scale * (-g0);
    double n2 = bz[2] + scale *  g3;
    double n3 = bz[3] + scale * (-g2);
    double* oz = out_z + pid * 4;
    oz[0]=n0; oz[1]=n1; oz[2]=n2; oz[3]=n3;
    if (out_mid != nullptr) {
        double* om = out_mid + pid * 4;
        om[0] = 0.5*(bz[0]+n0); om[1] = 0.5*(bz[1]+n1);
        om[2] = 0.5*(bz[2]+n2); om[3] = 0.5*(bz[3]+n3);
    }
}

__global__ void sp4_gather_omega_only_v3(
    const double* __restrict__ z, const double* __restrict__ gx0, const double* __restrict__ gx1,
    double* __restrict__ dz, int B, int N, int W
) {
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= B * N) return;
    int b = pid / N, idx = pid - b * N;
    const double* zi = z + pid * 4;
    double z0=zi[0], z1=zi[1], z2=zi[2], z3=zi[3];
    double g0=0, g1=0, g2=0, g3=0;
    for (int r = 0; r < W; ++r) {
        int a = (idx - r + N) % N;
        int ap = (a - 1 + N) % N;
        const double* p0 = gx0 + (b*N + a)*16;
        const double* p1 = gx1 + (b*N + ap)*16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            double zj = (j==0)?z0:((j==1)?z1:((j==2)?z2:z3));
            g0 += ((p0[0*4+j]+p1[0*4+j]) + (p0[j*4+0]+p1[j*4+0])) * zj;
            g1 += ((p0[1*4+j]+p1[1*4+j]) + (p0[j*4+1]+p1[j*4+1])) * zj;
            g2 += ((p0[2*4+j]+p1[2*4+j]) + (p0[j*4+2]+p1[j*4+2])) * zj;
            g3 += ((p0[3*4+j]+p1[3*4+j]) + (p0[j*4+3]+p1[j*4+3])) * zj;
        }
    }
    double* out = dz + pid * 4;
    out[0] = g1; out[1] = -g0; out[2] = g3; out[3] = -g2;
}

// ---------------------------------------------------------------------------
// v4 (PR #13): Exact-width templated unrolling + __shared__ weight cache +
//              single-launch persistent cooperative-grid implicit midpoint
// ---------------------------------------------------------------------------
template <int G_IN, int G_H, int S_IN, int S_H>
struct Sp4WeightsT {
    double w_lin[12];
    double pl[4];
    double pr[4];
    double g1_w[G_H * G_IN];
    double g1_b[G_H];
    double g2_w[2 * G_H];
    double g2_b[2];
    double s1_w[S_H * S_IN];
    double s1_b[S_H];
    double s2_w[S_H * S_H];
    double s2_b[S_H];
    double s3_w[S_H];
};

template <int G_IN, int G_H, int S_IN, int S_H>
__device__ __forceinline__ void load_weights_smem(
    Sp4WeightsT<G_IN, G_H, S_IN, S_H>& ws,
    int lane,
    const double* __restrict__ w_lin,
    const double* __restrict__ pl, const double* __restrict__ pr,
    const double* __restrict__ g1_w, const double* __restrict__ g1_b,
    const double* __restrict__ g2_w, const double* __restrict__ g2_b,
    const double* __restrict__ s1_w, const double* __restrict__ s1_b,
    const double* __restrict__ s2_w, const double* __restrict__ s2_b,
    const double* __restrict__ s3_w
) {
    if (lane < 12) ws.w_lin[lane] = w_lin[lane];
    if (lane < 4) { ws.pl[lane] = pl[lane]; ws.pr[lane] = pr[lane]; }
    for (int k = lane; k < G_H * G_IN; k += 32) ws.g1_w[k] = g1_w[k];
    if (lane < G_H) ws.g1_b[lane] = g1_b[lane];
    for (int k = lane; k < 2 * G_H; k += 32) ws.g2_w[k] = g2_w[k];
    if (lane < 2) ws.g2_b[lane] = g2_b[lane];
    for (int k = lane; k < S_H * S_IN; k += 32) ws.s1_w[k] = s1_w[k];
    if (lane < S_H) {
        ws.s1_b[lane] = s1_b[lane];
        ws.s2_b[lane] = s2_b[lane];
        ws.s3_w[lane] = s3_w[lane];
    }
    for (int k = lane; k < S_H * S_H; k += 32) ws.s2_w[k] = s2_w[k];
    __syncwarp(MASK32);
}

template <bool USE_I4, int W_SZ, int G_IN, int G_H, int S_IN, int S_H>
__device__ __forceinline__ void sp4_alg_site_eval_v4(
    const double* __restrict__ z,
    double* __restrict__ gx0_out,
    double* __restrict__ gx1_out,
    int pid, int lane, int b, int a, int N,
    double mix_scale, double bw0, double bw1,
    const Sp4WeightsT<G_IN, G_H, S_IN, S_H>& ws
) {
    bool active16 = (lane < 16);
    int l16 = lane & 15;
    int i = l16 >> 2, j = l16 & 3;
    const double* zb = z + (b * N) * 4;
    double om_ij = omega_elem(i, j);

    double x0=0, x1=0, a0=0, a1=0, a0_2=0, a1_2=0, a0_3=0, a1_3=0;
    double tr_a0_2=0, tr_a0_4=0, ds_a0_2=0, ds_a1_2=0, ds_a0_4=0, ds_a1_4=0;
    double gh1[G_H], dgh1[G_H];
    double gate0=0, gate1=0, dgp0=0, dgp1=0;
    double u0=0, v0=0, u1=0, v1=0, q0=0, q1=0, q0_om=0, q1_om=0, r0=0, r1=0, q0_inv=0, q1_inv=0, sc0=0, sc1=0;
    double y0_om=0, y1_om=0, y0_om2=0, y1_om2=0, y0_om3=0, y1_om3=0, a01=0, y01=0;
    double df_ri2=0, df_y02=0, df_y12=0, df_ri4=0, df_y04=0, df_y14=0, df_jr=0, df_jy=0;
    double inv_vec[S_IN];

    if (active16) {
        double mid_s = 0.0;
        #pragma unroll
        for (int r = 1; r < W_SZ; ++r) {
            int idx_r = a + r;
            if (idx_r >= N) idx_r -= N;
            const double* zi = zb + idx_r * 4;
            mid_s += zi[i] * zi[j];
        }
        int idx_e = a + W_SZ;
        if (idx_e >= N) idx_e -= N;
        const double* zs = zb + a * 4;
        const double* ze = zb + idx_e * 4;
        x0 = mid_s + zs[i] * zs[j];
        x1 = mid_s + ze[i] * ze[j];

        a0 = omega_r(x0, i, j); a1 = omega_r(x1, i, j);
        a0_2 = mm4(a0, a0, i, j); a1_2 = mm4(a1, a1, i, j);
        tr_a0_2 = tr16(a0_2, i, j);
        double tr_a1_2 = tr16(a1_2, i, j);
        double s_a0_2 = asinh_val(tr_a0_2, ds_a0_2);
        double s_a1_2 = asinh_val(tr_a1_2, ds_a1_2);
        double invs[G_IN];
        if constexpr (USE_I4) {
            a0_3 = mm4(a0_2, a0, i, j); a1_3 = mm4(a1_2, a1, i, j);
            tr_a0_4 = sum16(a0_2 * trans16(a0_2, i, j));
            double tr_a1_4 = sum16(a1_2 * trans16(a1_2, i, j));
            double s_a0_4 = asinh_val(tr_a0_4, ds_a0_4);
            double s_a1_4 = asinh_val(tr_a1_4, ds_a1_4);
            invs[0]=s_a0_2; invs[1]=s_a0_4; invs[2]=s_a1_2; invs[3]=s_a1_4;
        } else {
            invs[0]=s_a0_2; invs[1]=s_a1_2;
        }
        #pragma unroll
        for (int h = 0; h < G_H; ++h) {
            double acc = ws.g1_b[h];
            #pragma unroll
            for (int k = 0; k < G_IN; ++k) acc += ws.g1_w[h * G_IN + k] * invs[k];
            gh1[h] = silu_val(acc, dgh1[h]);
        }
        double a_0 = ws.g2_b[0], a_1 = ws.g2_b[1];
        #pragma unroll
        for (int h = 0; h < G_H; ++h) { a_0 += ws.g2_w[h]*gh1[h]; a_1 += ws.g2_w[G_H+h]*gh1[h]; }
        double t0 = tanh(a_0), t1 = tanh(a_1);
        gate0 = mix_scale * t0; dgp0 = mix_scale * (1.0 - t0*t0);
        gate1 = mix_scale * t1; dgp1 = mix_scale * (1.0 - t1*t1);

        double tc0 = sum16(x0 * om_ij), tc1 = sum16(x1 * om_ij);
        double x0_t = trans16(x0, i, j), x1_t = trans16(x1, i, j);
        double y0 = (ws.w_lin[0]*tc0 + ws.w_lin[3]*tc1 + bw0)*om_ij
                  + ws.w_lin[1]*x0 + ws.w_lin[4]*x1 + ws.w_lin[2]*x0_t + ws.w_lin[5]*x1_t;
        double y1 = (ws.w_lin[6]*tc0 + ws.w_lin[9]*tc1 + bw1)*om_ij
                  + ws.w_lin[7]*x0 + ws.w_lin[10]*x1 + ws.w_lin[8]*x0_t + ws.w_lin[11]*x1_t;

        u0 = ws.pl[0]*a0 + ws.pl[1]*a1; v0 = ws.pr[0]*x0 + ws.pr[1]*x1;
        u1 = ws.pl[2]*a0 + ws.pl[3]*a1; v1 = ws.pr[2]*x0 + ws.pr[3]*x1;
        q0 = mm4(u0, v0, i, j); q1 = mm4(u1, v1, i, j);
        q0_om = omega_r(q0, i, j); q1_om = omega_r(q1, i, j);
        r0 = sum16(q0_om * trans16(q0_om, i, j));
        r1 = sum16(q1_om * trans16(q1_om, i, j));
        q0_inv = sqrt(fabs(r0) + 1e-6); q1_inv = sqrt(fabs(r1) + 1e-6);
        sc0 = 1.0 / (1.0 + q0_inv); sc1 = 1.0 / (1.0 + q1_inv);
        y0 += (gate0 * sc0) * q0; y1 += (gate1 * sc1) * q1;

        inv_vec[0] = asinh_val(-0.5 * tr_a0_2, df_ri2);
        y0_om = omega_r(y0, i, j); y1_om = omega_r(y1, i, j);
        y0_om2 = mm4(y0_om, y0_om, i, j); y1_om2 = mm4(y1_om, y1_om, i, j);
        inv_vec[1] = asinh_val(-0.5 * tr16(y0_om2, i, j), df_y02);
        inv_vec[2] = asinh_val(-0.5 * tr16(y1_om2, i, j), df_y12);
        a01 = mm4(a0, a1, i, j); y01 = mm4(y0_om, y1_om, i, j);
        double f_jr = asinh_val(sum16(a01 * trans16(a01, i, j)), df_jr);
        double f_jy = asinh_val(sum16(y01 * trans16(y01, i, j)), df_jy);
        if constexpr (USE_I4) {
            inv_vec[3] = asinh_val(0.5 * tr_a0_4, df_ri4);
            y0_om3 = mm4(y0_om2, y0_om, i, j); y1_om3 = mm4(y1_om2, y1_om, i, j);
            inv_vec[4] = asinh_val(0.5 * sum16(y0_om2 * trans16(y0_om2, i, j)), df_y04);
            inv_vec[5] = asinh_val(0.5 * sum16(y1_om2 * trans16(y1_om2, i, j)), df_y14);
            inv_vec[6] = f_jr; inv_vec[7] = f_jy;
        } else {
            inv_vec[3] = f_jr; inv_vec[4] = f_jy;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < S_IN; ++k) inv_vec[k] = 0.0;
    }

    #pragma unroll
    for (int k = 0; k < S_IN; ++k) inv_vec[k] = shfl32(inv_vec[k], 0);

    double sh1_h = 0.0, dsh1_h = 0.0, g2_h = 0.0;
    if (lane < S_H) {
        double acc = ws.s1_b[lane];
        #pragma unroll
        for (int k = 0; k < S_IN; ++k) acc += ws.s1_w[lane * S_IN + k] * inv_vec[k];
        sh1_h = silu_val(acc, dsh1_h);
    }
    double acc2 = (lane < S_H) ? ws.s2_b[lane] : 0.0;
    #pragma unroll 8
    for (int h1 = 0; h1 < S_H; ++h1) {
        double v = shfl32(sh1_h, h1);
        if (lane < S_H) acc2 += ws.s2_w[lane * S_H + h1] * v;
    }
    if (lane < S_H) {
        double ds2; silu_val(acc2, ds2);
        g2_h = ws.s3_w[lane] * ds2;
    }
    double d_sh1_my = 0.0;
    #pragma unroll 8
    for (int h2 = 0; h2 < S_H; ++h2) {
        double g2v = shfl32(g2_h, h2);
        if (lane < S_H) d_sh1_my += ws.s2_w[h2 * S_H + lane] * g2v;
    }
    double dsh1_scaled = (lane < S_H) ? (d_sh1_my * dsh1_h) : 0.0;

    double d_inv[S_IN];
    #pragma unroll
    for (int k = 0; k < S_IN; ++k) {
        double contrib = (lane < S_H) ? (ws.s1_w[lane * S_IN + k] * dsh1_scaled) : 0.0;
        d_inv[k] = sum32(contrib);
    }

    if (!active16) return;

    double d_tr_a0_2 = d_inv[0] * df_ri2 * (-0.5);
    double d_tr_y0_2 = d_inv[1] * df_y02 * (-0.5);
    double d_tr_y1_2 = d_inv[2] * df_y12 * (-0.5);
    double d_tr_a0_4=0, d_tr_y0_4=0, d_tr_y1_4=0, d_tr_jr, d_tr_jy;
    if constexpr (USE_I4) {
        d_tr_a0_4 = d_inv[3] * df_ri4 * 0.5;
        d_tr_y0_4 = d_inv[4] * df_y04 * 0.5;
        d_tr_y1_4 = d_inv[5] * df_y14 * 0.5;
        d_tr_jr = d_inv[6] * df_jr; d_tr_jy = d_inv[7] * df_jy;
    } else {
        d_tr_jr = d_inv[3] * df_jr; d_tr_jy = d_inv[4] * df_jy;
    }

    double g_y0_om = 2.0 * d_tr_y0_2 * trans16(y0_om, i, j);
    double g_y1_om = 2.0 * d_tr_y1_2 * trans16(y1_om, i, j);
    if constexpr (USE_I4) {
        g_y0_om += 4.0 * d_tr_y0_4 * trans16(y0_om3, i, j);
        g_y1_om += 4.0 * d_tr_y1_4 * trans16(y1_om3, i, j);
    }
    g_y0_om += 2.0 * d_tr_jy * trans16(mm4(y1_om, y01, i, j), i, j);
    g_y1_om += 2.0 * d_tr_jy * trans16(mm4(y01, y0_om, i, j), i, j);
    double g_y0 = neg_omega_r(g_y0_om, i, j);
    double g_y1 = neg_omega_r(g_y1_om, i, j);

    double g_a0 = 2.0 * d_tr_a0_2 * trans16(a0, i, j);
    double g_a1 = 0.0;
    if constexpr (USE_I4) g_a0 += 4.0 * d_tr_a0_4 * trans16(a0_3, i, j);
    g_a0 += 2.0 * d_tr_jr * trans16(mm4(a1, a01, i, j), i, j);
    g_a1 += 2.0 * d_tr_jr * trans16(mm4(a01, a0, i, j), i, j);

    double d0 = sum16(g_y0 * q0), d1 = sum16(g_y1 * q1);
    double g_gate0 = sc0 * d0, g_gate1 = sc1 * d1;
    double g_r0_c = 2.0 * (gate0 * d0) * (-(sc0*sc0)) * (0.5 * ((r0 > 0.0) ? 1.0 : ((r0 < 0.0) ? -1.0 : 0.0)) / q0_inv);
    double g_r1_c = 2.0 * (gate1 * d1) * (-(sc1*sc1)) * (0.5 * ((r1 > 0.0) ? 1.0 : ((r1 < 0.0) ? -1.0 : 0.0)) / q1_inv);
    double g_q0 = (gate0 * sc0) * g_y0 + neg_omega_r(g_r0_c * trans16(q0_om, i, j), i, j);
    double g_q1 = (gate1 * sc1) * g_y1 + neg_omega_r(g_r1_c * trans16(q1_om, i, j), i, j);

    double gu0 = mm4_bt(g_q0, v0, i, j), gv0 = mm4_at(u0, g_q0, i, j);
    double gu1 = mm4_bt(g_q1, v1, i, j), gv1 = mm4_at(u1, g_q1, i, j);
    g_a0 += ws.pl[0]*gu0 + ws.pl[2]*gu1; g_a1 += ws.pl[1]*gu0 + ws.pl[3]*gu1;
    double g_x0 = ws.pr[0]*gv0 + ws.pr[2]*gv1;
    double g_x1 = ws.pr[1]*gv0 + ws.pr[3]*gv1;

    double tgy0 = sum16(g_y0 * om_ij), tgy1 = sum16(g_y1 * om_ij);
    double gy0_t = trans16(g_y0, i, j), gy1_t = trans16(g_y1, i, j);
    g_x0 += (ws.w_lin[0]*tgy0 + ws.w_lin[6]*tgy1)*om_ij
          + ws.w_lin[1]*g_y0 + ws.w_lin[7]*g_y1 + ws.w_lin[2]*gy0_t + ws.w_lin[8]*gy1_t;
    g_x1 += (ws.w_lin[3]*tgy0 + ws.w_lin[9]*tgy1)*om_ij
          + ws.w_lin[4]*g_y0 + ws.w_lin[10]*g_y1 + ws.w_lin[5]*gy0_t + ws.w_lin[11]*gy1_t;

    double ggp0 = g_gate0 * dgp0, ggp1 = g_gate1 * dgp1;
    double g_invs[G_IN];
    #pragma unroll
    for (int k = 0; k < G_IN; ++k) g_invs[k] = 0.0;
    #pragma unroll
    for (int h = 0; h < G_H; ++h) {
        double ghv = (ws.g2_w[h]*ggp0 + ws.g2_w[G_H+h]*ggp1) * dgh1[h];
        #pragma unroll
        for (int k = 0; k < G_IN; ++k) g_invs[k] += ws.g1_w[h * G_IN + k] * ghv;
    }
    if constexpr (USE_I4) {
        g_a0 += 2.0*g_invs[0]*ds_a0_2*trans16(a0,i,j) + 4.0*g_invs[1]*ds_a0_4*trans16(a0_3,i,j);
        g_a1 += 2.0*g_invs[2]*ds_a1_2*trans16(a1,i,j) + 4.0*g_invs[3]*ds_a1_4*trans16(a1_3,i,j);
    } else {
        g_a0 += 2.0*g_invs[0]*ds_a0_2*trans16(a0,i,j);
        g_a1 += 2.0*g_invs[1]*ds_a1_2*trans16(a1,i,j);
    }
    g_x0 += neg_omega_r(g_a0, i, j);
    g_x1 += neg_omega_r(g_a1, i, j);

    gx0_out[pid * 16 + l16] = g_x0;
    gx1_out[pid * 16 + l16] = g_x1;
}

template <int W_SZ>
__device__ __forceinline__ void sp4_gather_omega_update_v4_inline(
    const double* __restrict__ z_eval,
    const double* __restrict__ base_z,
    const double* __restrict__ gx0,
    const double* __restrict__ gx1,
    double* __restrict__ out_z,
    double* __restrict__ out_mid,
    double scale,
    int pid, int lane, int b, int idx, int N
) {
    if (lane < 4) {
        int c = lane;
        double z0 = z_eval[pid * 4 + 0];
        double z1 = z_eval[pid * 4 + 1];
        double z2 = z_eval[pid * 4 + 2];
        double z3 = z_eval[pid * 4 + 3];
        double bz_c = base_z[pid * 4 + c];
        double g_c = 0.0;
        #pragma unroll
        for (int r = 0; r < W_SZ; ++r) {
            int a = idx - r;
            if (a < 0) a += N;
            int ap = a - 1;
            if (ap < 0) ap += N;
            const double* p0 = gx0 + (b * N + a) * 16;
            const double* p1 = gx1 + (b * N + ap) * 16;
            g_c += ((p0[c * 4 + 0] + p1[c * 4 + 0]) + (p0[0 * 4 + c] + p1[0 * 4 + c])) * z0;
            g_c += ((p0[c * 4 + 1] + p1[c * 4 + 1]) + (p0[1 * 4 + c] + p1[1 * 4 + c])) * z1;
            g_c += ((p0[c * 4 + 2] + p1[c * 4 + 2]) + (p0[2 * 4 + c] + p1[2 * 4 + c])) * z2;
            g_c += ((p0[c * 4 + 3] + p1[c * 4 + 3]) + (p0[3 * 4 + c] + p1[3 * 4 + c])) * z3;
        }
        double g_pair = shfl4(g_c, c ^ 1);
        double og_c = ((c & 1) == 0) ? g_pair : -g_pair;
        double n_c = bz_c + scale * og_c;
        __syncwarp(MASK4);  // avoid WAR hazard when out_mid == z_eval
        out_z[pid * 4 + c] = n_c;
        if (out_mid != nullptr) {
            out_mid[pid * 4 + c] = 0.5 * (bz_c + n_c);
        }
    }
}

template <bool USE_I4, int W_SZ, int G_IN, int G_H, int S_IN, int S_H>
__global__ void __launch_bounds__(32) sp4_alg_site_v4_noncoop(
    const double* __restrict__ z,
    double* __restrict__ gx0_out,
    double* __restrict__ gx1_out,
    int B, int N, double mix_scale, double bw0, double bw1,
    const double* __restrict__ w_lin,
    const double* __restrict__ pl, const double* __restrict__ pr,
    const double* __restrict__ g1_w, const double* __restrict__ g1_b,
    const double* __restrict__ g2_w, const double* __restrict__ g2_b,
    const double* __restrict__ s1_w, const double* __restrict__ s1_b,
    const double* __restrict__ s2_w, const double* __restrict__ s2_b,
    const double* __restrict__ s3_w
) {
    __shared__ Sp4WeightsT<G_IN, G_H, S_IN, S_H> ws;
    int pid = blockIdx.x;
    if (pid >= B * N) return;
    int lane = threadIdx.x;
    int b = pid / N, a = pid - b * N;
    load_weights_smem<G_IN, G_H, S_IN, S_H>(
        ws, lane, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w
    );
    sp4_alg_site_eval_v4<USE_I4, W_SZ, G_IN, G_H, S_IN, S_H>(
        z, gx0_out, gx1_out, pid, lane, b, a, N, mix_scale, bw0, bw1, ws
    );
}

// Single-launch persistent cooperative-grid implicit midpoint kernel!
// Collapses 28 kernel launches (2*(2+max_iters)) into 1 launch per step.
// Uses a SINGLE unified loop so sp4_alg_site_eval_v4 is emitted once (cuts REG 232 -> ~155).
template <bool USE_I4, int W_SZ, int G_IN, int G_H, int S_IN, int S_H>
__global__ void __launch_bounds__(32) sp4_alg_midpoint_v4_coop(
    const double* __restrict__ z,
    double* __restrict__ z_next,
    double* __restrict__ mid,
    double* __restrict__ gx0,
    double* __restrict__ gx1,
    double dt, int max_iters, int use_mid_init,
    int B, int N, double mix_scale, double bw0, double bw1,
    const double* __restrict__ w_lin,
    const double* __restrict__ pl, const double* __restrict__ pr,
    const double* __restrict__ g1_w, const double* __restrict__ g1_b,
    const double* __restrict__ g2_w, const double* __restrict__ g2_b,
    const double* __restrict__ s1_w, const double* __restrict__ s1_b,
    const double* __restrict__ s2_w, const double* __restrict__ s2_b,
    const double* __restrict__ s3_w
) {
    cg::grid_group grid = cg::this_grid();
    __shared__ Sp4WeightsT<G_IN, G_H, S_IN, S_H> ws;
    int pid = blockIdx.x;
    int lane = threadIdx.x;
    int b = pid / N, a = pid - b * N;

    load_weights_smem<G_IN, G_H, S_IN, S_H>(
        ws, lane, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w
    );

    // Unified stage schedule:
    //   use_mid_init == 0: stage 0 = Euler half-step, stage 1 = init midpoint, stages 2..2+max_iters-1 = refine
    //   use_mid_init != 0: stages 2..2+max_iters-1 = refine directly from caller-supplied mid_init
    int start_stage = use_mid_init ? 2 : 0;
    int end_stage = 2 + max_iters;
    for (int stage = start_stage; stage < end_stage; ++stage) {
        const double* z_eval = (stage == 0) ? z : mid;
        sp4_alg_site_eval_v4<USE_I4, W_SZ, G_IN, G_H, S_IN, S_H>(
            z_eval, gx0, gx1, pid, lane, b, a, N, mix_scale, bw0, bw1, ws
        );
        grid.sync();
        double* out_z = (stage == 0) ? mid : z_next;
        double* out_mid = (stage == 0 || stage + 1 == end_stage) ? nullptr : mid;
        double scale = (stage == 0) ? (0.5 * dt) : dt;
        sp4_gather_omega_update_v4_inline<W_SZ>(
            z_eval, z, gx0, gx1, out_z, out_mid, scale, pid, lane, b, a, N
        );
        if (stage + 1 < end_stage) grid.sync();
    }
}

static inline void launch_site_v3(
    const torch::Tensor& z, torch::Tensor& gx0, torch::Tensor& gx1,
    int W, bool use_i4, double mix_scale, double bw0, double bw1,
    const torch::Tensor& w_lin, const torch::Tensor& pl, const torch::Tensor& pr,
    const torch::Tensor& g1_w, const torch::Tensor& g1_b, const torch::Tensor& g2_w, const torch::Tensor& g2_b,
    const torch::Tensor& s1_w, const torch::Tensor& s1_b, const torch::Tensor& s2_w, const torch::Tensor& s2_b, const torch::Tensor& s3_w,
    cudaStream_t stream
) {
    int B = (int)z.size(0), N = (int)z.size(1), tot = B * N;
    int gi = (int)g1_w.size(1), gh = (int)g1_w.size(0);
    int si = (int)s1_w.size(1), sh = (int)s1_w.size(0);
    if (use_i4) {
        sp4_alg_site_v3<true><<<tot, 32, 0, stream>>>(
            z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), B, N, W, mix_scale, bw0, bw1,
            w_lin.data_ptr<double>(), pl.data_ptr<double>(), pr.data_ptr<double>(),
            g1_w.data_ptr<double>(), g1_b.data_ptr<double>(), gi, gh, g2_w.data_ptr<double>(), g2_b.data_ptr<double>(),
            s1_w.data_ptr<double>(), s1_b.data_ptr<double>(), si, sh, s2_w.data_ptr<double>(), s2_b.data_ptr<double>(), s3_w.data_ptr<double>()
        );
    } else {
        sp4_alg_site_v3<false><<<tot, 32, 0, stream>>>(
            z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), B, N, W, mix_scale, bw0, bw1,
            w_lin.data_ptr<double>(), pl.data_ptr<double>(), pr.data_ptr<double>(),
            g1_w.data_ptr<double>(), g1_b.data_ptr<double>(), gi, gh, g2_w.data_ptr<double>(), g2_b.data_ptr<double>(),
            s1_w.data_ptr<double>(), s1_b.data_ptr<double>(), si, sh, s2_w.data_ptr<double>(), s2_b.data_ptr<double>(), s3_w.data_ptr<double>()
        );
    }
}

static inline void launch_site_v4_noncoop(
    const torch::Tensor& z, torch::Tensor& gx0, torch::Tensor& gx1,
    bool use_i4, double mix_scale, double bw0, double bw1,
    const torch::Tensor& w_lin, const torch::Tensor& pl, const torch::Tensor& pr,
    const torch::Tensor& g1_w, const torch::Tensor& g1_b, const torch::Tensor& g2_w, const torch::Tensor& g2_b,
    const torch::Tensor& s1_w, const torch::Tensor& s1_b, const torch::Tensor& s2_w, const torch::Tensor& s2_b, const torch::Tensor& s3_w,
    cudaStream_t stream
) {
    int B = (int)z.size(0), N = (int)z.size(1), tot = B * N;
    if (use_i4) {
        sp4_alg_site_v4_noncoop<true, 4, 4, 8, 8, 24><<<tot, 32, 0, stream>>>(
            z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), B, N, mix_scale, bw0, bw1,
            w_lin.data_ptr<double>(), pl.data_ptr<double>(), pr.data_ptr<double>(),
            g1_w.data_ptr<double>(), g1_b.data_ptr<double>(), g2_w.data_ptr<double>(), g2_b.data_ptr<double>(),
            s1_w.data_ptr<double>(), s1_b.data_ptr<double>(), s2_w.data_ptr<double>(), s2_b.data_ptr<double>(), s3_w.data_ptr<double>()
        );
    } else {
        sp4_alg_site_v4_noncoop<false, 4, 2, 8, 5, 24><<<tot, 32, 0, stream>>>(
            z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), B, N, mix_scale, bw0, bw1,
            w_lin.data_ptr<double>(), pl.data_ptr<double>(), pr.data_ptr<double>(),
            g1_w.data_ptr<double>(), g1_b.data_ptr<double>(), g2_w.data_ptr<double>(), g2_b.data_ptr<double>(),
            s1_w.data_ptr<double>(), s1_b.data_ptr<double>(), s2_w.data_ptr<double>(), s2_b.data_ptr<double>(), s3_w.data_ptr<double>()
        );
    }
}

torch::Tensor sp4_alg_rhs_cuda(
    torch::Tensor z, int W, bool use_i4, double mix_scale, double bw0, double bw1,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b, torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b, torch::Tensor s2_w, torch::Tensor s2_b, torch::Tensor s3_w
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int B = (int)z.size(0), N = (int)z.size(1), tot = B * N;
    auto dz = torch::empty_like(z);
    auto gx0 = torch::empty({B, N, 16}, z.options());
    auto gx1 = torch::empty({B, N, 16}, z.options());
    launch_site_v3(z, gx0, gx1, W, use_i4, mix_scale, bw0, bw1, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w, stream);
    sp4_gather_omega_only_v3<<<(tot + 31) / 32, 32, 0, stream>>>(
        z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), dz.data_ptr<double>(), B, N, W
    );
    return dz;
}

torch::Tensor sp4_alg_rhs_v4_cuda(
    torch::Tensor z, bool use_i4, double mix_scale, double bw0, double bw1,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b, torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b, torch::Tensor s2_w, torch::Tensor s2_b, torch::Tensor s3_w
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int B = (int)z.size(0), N = (int)z.size(1), tot = B * N;
    auto dz = torch::empty_like(z);
    auto gx0 = torch::empty({B, N, 16}, z.options());
    auto gx1 = torch::empty({B, N, 16}, z.options());
    launch_site_v4_noncoop(z, gx0, gx1, use_i4, mix_scale, bw0, bw1, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w, stream);
    sp4_gather_omega_only_v3<<<(tot + 31) / 32, 32, 0, stream>>>(
        z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), dz.data_ptr<double>(), B, N, 4
    );
    return dz;
}

void sp4_alg_midpoint_inplace(
    torch::Tensor z, torch::Tensor z_next, torch::Tensor mid,
    torch::Tensor gx0, torch::Tensor gx1, double dt, int max_iters,
    int W, bool use_i4, double mix_scale, double bw0, double bw1,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b, torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b, torch::Tensor s2_w, torch::Tensor s2_b, torch::Tensor s3_w
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int B = (int)z.size(0), N = (int)z.size(1), tot = B * N;
    int gblk = (tot + 31) / 32;
    launch_site_v3(z, gx0, gx1, W, use_i4, mix_scale, bw0, bw1, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w, stream);
    sp4_gather_omega_update_v3<<<gblk, 32, 0, stream>>>(z.data_ptr<double>(), z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), mid.data_ptr<double>(), nullptr, 0.5*dt, B, N, W);
    launch_site_v3(mid, gx0, gx1, W, use_i4, mix_scale, bw0, bw1, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w, stream);
    sp4_gather_omega_update_v3<<<gblk, 32, 0, stream>>>(mid.data_ptr<double>(), z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), z_next.data_ptr<double>(), mid.data_ptr<double>(), dt, B, N, W);
    for (int it = 0; it < max_iters; ++it) {
        launch_site_v3(mid, gx0, gx1, W, use_i4, mix_scale, bw0, bw1, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w, stream);
        double* next_mid = (it + 1 < max_iters) ? mid.data_ptr<double>() : nullptr;
        sp4_gather_omega_update_v3<<<gblk, 32, 0, stream>>>(mid.data_ptr<double>(), z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), z_next.data_ptr<double>(), next_mid, dt, B, N, W);
    }
}

void sp4_alg_midpoint_v4_noncoop_inplace(
    torch::Tensor z, torch::Tensor z_next, torch::Tensor mid,
    torch::Tensor gx0, torch::Tensor gx1, double dt, int max_iters,
    bool use_i4, double mix_scale, double bw0, double bw1,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b, torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b, torch::Tensor s2_w, torch::Tensor s2_b, torch::Tensor s3_w
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int B = (int)z.size(0), N = (int)z.size(1), tot = B * N;
    int gblk = (tot + 31) / 32;
    launch_site_v4_noncoop(z, gx0, gx1, use_i4, mix_scale, bw0, bw1, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w, stream);
    sp4_gather_omega_update_v3<<<gblk, 32, 0, stream>>>(z.data_ptr<double>(), z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), mid.data_ptr<double>(), nullptr, 0.5*dt, B, N, 4);
    launch_site_v4_noncoop(mid, gx0, gx1, use_i4, mix_scale, bw0, bw1, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w, stream);
    sp4_gather_omega_update_v3<<<gblk, 32, 0, stream>>>(mid.data_ptr<double>(), z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), z_next.data_ptr<double>(), mid.data_ptr<double>(), dt, B, N, 4);
    for (int it = 0; it < max_iters; ++it) {
        launch_site_v4_noncoop(mid, gx0, gx1, use_i4, mix_scale, bw0, bw1, w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w, stream);
        double* next_mid = (it + 1 < max_iters) ? mid.data_ptr<double>() : nullptr;
        sp4_gather_omega_update_v3<<<gblk, 32, 0, stream>>>(mid.data_ptr<double>(), z.data_ptr<double>(), gx0.data_ptr<double>(), gx1.data_ptr<double>(), z_next.data_ptr<double>(), next_mid, dt, B, N, 4);
    }
}

bool sp4_alg_midpoint_v4_coop_inplace(
    torch::Tensor z, torch::Tensor z_next, torch::Tensor mid,
    torch::Tensor gx0, torch::Tensor gx1, double dt, int max_iters, bool use_mid_init,
    bool use_i4, double mix_scale, double bw0, double bw1,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b, torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b, torch::Tensor s2_w, torch::Tensor s2_b, torch::Tensor s3_w
) {
    int dev = (int)z.get_device();
    int dev_coop = 0;
    if (cudaDeviceGetAttribute(&dev_coop, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess || !dev_coop) {
        return false;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm_count <= 0) {
        return false;
    }
    int B = (int)z.size(0), N = (int)z.size(1), tot = B * N;
    int flag_mid_init = use_mid_init ? 1 : 0;

    const double* z_p = z.data_ptr<double>();
    double* zn_p = z_next.data_ptr<double>();
    double* mid_p = mid.data_ptr<double>();
    double* gx0_p = gx0.data_ptr<double>();
    double* gx1_p = gx1.data_ptr<double>();
    const double* wlin_p = w_lin.data_ptr<double>();
    const double* pl_p = pl.data_ptr<double>();
    const double* pr_p = pr.data_ptr<double>();
    const double* g1w_p = g1_w.data_ptr<double>();
    const double* g1b_p = g1_b.data_ptr<double>();
    const double* g2w_p = g2_w.data_ptr<double>();
    const double* g2b_p = g2_b.data_ptr<double>();
    const double* s1w_p = s1_w.data_ptr<double>();
    const double* s1b_p = s1_b.data_ptr<double>();
    const double* s2w_p = s2_w.data_ptr<double>();
    const double* s2b_p = s2_b.data_ptr<double>();
    const double* s3w_p = s3_w.data_ptr<double>();

    void* args[] = {
        (void*)&z_p, (void*)&zn_p, (void*)&mid_p, (void*)&gx0_p, (void*)&gx1_p,
        (void*)&dt, (void*)&max_iters, (void*)&flag_mid_init,
        (void*)&B, (void*)&N, (void*)&mix_scale, (void*)&bw0, (void*)&bw1,
        (void*)&wlin_p, (void*)&pl_p, (void*)&pr_p,
        (void*)&g1w_p, (void*)&g1b_p, (void*)&g2w_p, (void*)&g2b_p,
        (void*)&s1w_p, (void*)&s1b_p, (void*)&s2w_p, (void*)&s2b_p, (void*)&s3w_p
    };

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int max_bpsm = 0;
    cudaError_t err;
    if (use_i4) {
        auto fn = sp4_alg_midpoint_v4_coop<true, 4, 4, 8, 8, 24>;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_bpsm, fn, 32, 0) != cudaSuccess || tot > max_bpsm * sm_count) {
            return false;
        }
        err = cudaLaunchCooperativeKernel((void*)fn, dim3(tot), dim3(32), args, 0, stream);
    } else {
        auto fn = sp4_alg_midpoint_v4_coop<false, 4, 2, 8, 5, 24>;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_bpsm, fn, 32, 0) != cudaSuccess || tot > max_bpsm * sm_count) {
            return false;
        }
        err = cudaLaunchCooperativeKernel((void*)fn, dim3(tot), dim3(32), args, 0, stream);
    }
    return err == cudaSuccess;
}
"""

_CPP_SRC = r"""
torch::Tensor sp4_alg_rhs_cuda(
    torch::Tensor z, int W, bool use_i4, double mix_scale, double bw0, double bw1,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b, torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b, torch::Tensor s2_w, torch::Tensor s2_b, torch::Tensor s3_w
);
torch::Tensor sp4_alg_rhs_v4_cuda(
    torch::Tensor z, bool use_i4, double mix_scale, double bw0, double bw1,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b, torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b, torch::Tensor s2_w, torch::Tensor s2_b, torch::Tensor s3_w
);
void sp4_alg_midpoint_inplace(
    torch::Tensor z, torch::Tensor z_next, torch::Tensor mid,
    torch::Tensor gx0, torch::Tensor gx1, double dt, int max_iters,
    int W, bool use_i4, double mix_scale, double bw0, double bw1,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b, torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b, torch::Tensor s2_w, torch::Tensor s2_b, torch::Tensor s3_w
);
void sp4_alg_midpoint_v4_noncoop_inplace(
    torch::Tensor z, torch::Tensor z_next, torch::Tensor mid,
    torch::Tensor gx0, torch::Tensor gx1, double dt, int max_iters,
    bool use_i4, double mix_scale, double bw0, double bw1,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b, torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b, torch::Tensor s2_w, torch::Tensor s2_b, torch::Tensor s3_w
);
bool sp4_alg_midpoint_v4_coop_inplace(
    torch::Tensor z, torch::Tensor z_next, torch::Tensor mid,
    torch::Tensor gx0, torch::Tensor gx1, double dt, int max_iters, bool use_mid_init,
    bool use_i4, double mix_scale, double bw0, double bw1,
    torch::Tensor w_lin, torch::Tensor pl, torch::Tensor pr,
    torch::Tensor g1_w, torch::Tensor g1_b, torch::Tensor g2_w, torch::Tensor g2_b,
    torch::Tensor s1_w, torch::Tensor s1_b, torch::Tensor s2_w, torch::Tensor s2_b, torch::Tensor s3_w
);
"""


def quadratic_midpoint_predictor(
    z_n: torch.Tensor, z_nm1: torch.Tensor, z_nm2: torch.Tensor
) -> torch.Tensor:
    """3rd-order Lagrange midpoint predictor ``mid_n^(0) = (15 z_n - 10 z_{n-1} + 3 z_{n-2}) / 8``.

    Exact for all quadratic trajectories ``z(t) = c_0 + c_1 t + c_2 t^2`` with zero extra
    RHS evaluations, allowing implicit midpoint refinement to skip the Euler + first
    correction stages and converge to the same Noether Casimir floor in fewer iterations.
    """
    return (15.0 * z_n - 10.0 * z_nm1 + 3.0 * z_nm2) * 0.125


def get_sp4_cuda_ext():
    """Compile and cache the fused cooperative-warp FP64 CUDA extension once per process."""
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

        show_ptxas = os.environ.get("BRAUER_CUDA_PTXAS", "0") == "1"
        cflags = ["-O3", "--ptxas-options=-v"] if show_ptxas else ["-O3"]
        _EXT = load_inline(
            name="brauer_sp4_alg_fp64_v4_ext",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=[
                "sp4_alg_rhs_cuda",
                "sp4_alg_rhs_v4_cuda",
                "sp4_alg_midpoint_inplace",
                "sp4_alg_midpoint_v4_noncoop_inplace",
                "sp4_alg_midpoint_v4_coop_inplace",
            ],
            extra_cuda_cflags=cflags,
            verbose=show_ptxas,
        )
        return _EXT
    except Exception as exc:
        _EXT_ERROR = f"{type(exc).__name__}: {exc}"
        print(f"    [cuda-ext] load_inline failed: {_EXT_ERROR}", flush=True)
        return None


def _matches_v4_template(W: int, use_i4: bool, gi: int, gh: int, si: int, sh: int) -> bool:
    if W != 4 or gh != 8 or sh != 24:
        return False
    return (gi == 4 and si == 8) if use_i4 else (gi == 2 and si == 5)


def make_sp4_cuda_rhs_and_step(
    model: nn.Module,
    z_template: torch.Tensor,
    dt: float,
    max_iters: int,
    kernel: str = "auto",
):
    """Return ``(rhs_fn, midpoint_step_fn)`` backed by fused CUDA kernels, or ``None``.

    ``kernel`` may be ``"auto"`` (tries ``v4_coop`` -> ``v4_noncoop`` -> ``v3b``),
    ``"v4_coop"``, ``"v4_noncoop"``, or ``"v3b"``.
    Verifies strict ``1e-11`` parity against ``autograd.grad`` before returning.
    """
    if kernel not in ("auto", "v3b", "v4_noncoop", "v4_coop"):
        raise ValueError(f"Unsupported kernel={kernel!r}.")
    if not z_template.is_cuda or z_template.dtype != torch.float64:
        return None
    ext = get_sp4_cuda_ext()
    if ext is None:
        return None

    alg = model.alg
    g1, g2 = alg.gate_mlp[0], alg.gate_mlp[2]
    s1, s2, s3 = model.site_mlp[0], model.site_mlp[2], model.site_mlp[4]
    gi, gh = int(g1.weight.shape[1]), int(g1.weight.shape[0])
    si, sh = int(s1.weight.shape[1]), int(s1.weight.shape[0])
    if gi > 4 or gh > 16 or si > 8 or sh > 32:
        return None

    W = int(model.window)
    use_i4 = bool(model.use_i4)
    mix_scale = float(alg.mix_scale)
    bw = getattr(alg.linear, "bias_weight", None)
    bw0 = float(bw[0, 0].item()) if bw is not None else 0.0
    bw1 = float(bw[1, 0].item()) if bw is not None else 0.0
    w_lin = alg.linear.weight.detach().contiguous()
    pl = alg.proj_left.detach().contiguous()
    pr = alg.proj_right.detach().contiguous()
    g1_w, g1_b = g1.weight.detach().contiguous(), g1.bias.detach().contiguous()
    g2_w, g2_b = g2.weight.detach().contiguous(), g2.bias.detach().contiguous()
    s1_w, s1_b = s1.weight.detach().contiguous(), s1.bias.detach().contiguous()
    s2_w, s2_b = s2.weight.detach().contiguous(), s2.bias.detach().contiguous()
    s3_w = s3.weight.detach().contiguous()

    v4_ok = _matches_v4_template(W, use_i4, gi, gh, si, sh) and int(z_template.shape[1]) >= 4
    want_v4 = kernel in ("v4_coop", "v4_noncoop") or (kernel == "auto" and v4_ok)
    if kernel in ("v4_coop", "v4_noncoop") and not v4_ok:
        return None

    def _rhs_v3(z: torch.Tensor) -> torch.Tensor:
        return ext.sp4_alg_rhs_cuda(
            z.contiguous(), W, use_i4, mix_scale, bw0, bw1,
            w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
        )

    def _rhs_v4(z: torch.Tensor) -> torch.Tensor:
        return ext.sp4_alg_rhs_v4_cuda(
            z.contiguous(), use_i4, mix_scale, bw0, bw1,
            w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
        )

    rhs_fn = _rhs_v4 if want_v4 else _rhs_v3
    ref = model(z_template, create_graph=False)
    got = rhs_fn(z_template)
    err = (got - ref).abs().max().item()
    if err > 1e-11:
        print(f"    [cuda-ext] RHS PARITY FAIL ({'v4' if want_v4 else 'v3b'}): max_err={err:.3e}; falling back", flush=True)
        if want_v4 and kernel == "auto":
            want_v4 = False
            rhs_fn = _rhs_v3
            err3 = (rhs_fn(z_template) - ref).abs().max().item()
            if err3 > 1e-11:
                print(f"    [cuda-ext] v3b PARITY FAIL: max_err={err3:.3e}; falling back", flush=True)
                return None
        else:
            return None

    B, N, _ = z_template.shape
    mid_buf = torch.empty_like(z_template)
    gx0_buf = torch.empty((B, N, 16), dtype=z_template.dtype, device=z_template.device)
    gx1_buf = torch.empty((B, N, 16), dtype=z_template.dtype, device=z_template.device)

    def _step_v3b(z: torch.Tensor) -> torch.Tensor:
        z_next = torch.empty_like(z)
        ext.sp4_alg_midpoint_inplace(
            z.contiguous(), z_next, mid_buf, gx0_buf, gx1_buf,
            dt, max_iters, W, use_i4, mix_scale, bw0, bw1,
            w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
        )
        return z_next

    def _step_v4_noncoop(z: torch.Tensor) -> torch.Tensor:
        z_next = torch.empty_like(z)
        ext.sp4_alg_midpoint_v4_noncoop_inplace(
            z.contiguous(), z_next, mid_buf, gx0_buf, gx1_buf,
            dt, max_iters, use_i4, mix_scale, bw0, bw1,
            w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
        )
        return z_next

    def _step_v4_coop(z: torch.Tensor) -> torch.Tensor:
        z_next = torch.empty_like(z)
        ok = ext.sp4_alg_midpoint_v4_coop_inplace(
            z.contiguous(), z_next, mid_buf, gx0_buf, gx1_buf,
            dt, max_iters, False, use_i4, mix_scale, bw0, bw1,
            w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
        )
        if not ok:
            ext.sp4_alg_midpoint_v4_noncoop_inplace(
                z.contiguous(), z_next, mid_buf, gx0_buf, gx1_buf,
                dt, max_iters, use_i4, mix_scale, bw0, bw1,
                w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
            )
        return z_next

    if kernel == "v3b" or not want_v4:
        return rhs_fn, _step_v3b

    if kernel == "v4_noncoop":
        return rhs_fn, _step_v4_noncoop

    # Verify v4_noncoop & v4_coop exact parity against v3b step; in "auto" mode pick the faster one.
    z_ref = _step_v3b(z_template)
    step_err_nc = (_step_v4_noncoop(z_template) - z_ref).abs().max().item()
    nc_ok = step_err_nc <= 1e-11
    if not nc_ok and kernel == "v4_noncoop":
        print(f"    [cuda-ext] v4_noncoop STEP PARITY FAIL: max_err={step_err_nc:.3e}", flush=True)
        return None

    z_try = torch.empty_like(z_template)
    ok_coop = ext.sp4_alg_midpoint_v4_coop_inplace(
        z_template.contiguous(), z_try, mid_buf, gx0_buf, gx1_buf,
        dt, max_iters, False, use_i4, mix_scale, bw0, bw1,
        w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
    )
    coop_ok = ok_coop and (z_try - z_ref).abs().max().item() <= 1e-11
    if ok_coop and not coop_ok:
        print(f"    [cuda-ext] v4_coop STEP PARITY FAIL: max_err={(z_try - z_ref).abs().max().item():.3e}", flush=True)

    if kernel == "v4_coop":
        return (rhs_fn, _step_v4_coop) if coop_ok else None
    if kernel == "v4_noncoop":
        return (rhs_fn, _step_v4_noncoop) if nc_ok else None

    # Auto mode: benchmark both valid v4 kernels briefly and return the faster one.
    if nc_ok and coop_ok:
        def _ms(fn) -> float:
            for _ in range(3):
                _ = fn(z_template)
            torch.cuda.synchronize(z_template.device)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(10):
                _ = fn(z_template)
            e1.record()
            torch.cuda.synchronize(z_template.device)
            return e0.elapsed_time(e1)

        return rhs_fn, (_step_v4_coop if _ms(_step_v4_coop) < _ms(_step_v4_noncoop) else _step_v4_noncoop)
    if nc_ok:
        return rhs_fn, _step_v4_noncoop
    if coop_ok:
        return rhs_fn, _step_v4_coop
    return _rhs_v3, _step_v3b


def make_sp4_cuda_predictor_step(
    model: nn.Module,
    z_template: torch.Tensor,
    dt: float,
    max_iters: int = 8,
):
    """Return a stateful 3rd-order predictor cooperative-midpoint stepper (or ``None``).

    Uses ``mid_0 = (15 z_n - 10 z_{n-1} + 3 z_{n-2}) / 8`` once 2 previous states are
    recorded, skipping the Euler + first correction stages cleanly.
    """
    if not z_template.is_cuda or z_template.dtype != torch.float64:
        return None
    ext = get_sp4_cuda_ext()
    if ext is None:
        return None

    alg = model.alg
    g1, g2 = alg.gate_mlp[0], alg.gate_mlp[2]
    s1, s2, s3 = model.site_mlp[0], model.site_mlp[2], model.site_mlp[4]
    W = int(model.window)
    use_i4 = bool(model.use_i4)
    if not _matches_v4_template(W, use_i4, int(g1.weight.shape[1]), int(g1.weight.shape[0]), int(s1.weight.shape[1]), int(s1.weight.shape[0])):
        return None

    mix_scale = float(alg.mix_scale)
    bw = getattr(alg.linear, "bias_weight", None)
    bw0 = float(bw[0, 0].item()) if bw is not None else 0.0
    bw1 = float(bw[1, 0].item()) if bw is not None else 0.0
    w_lin = alg.linear.weight.detach().contiguous()
    pl = alg.proj_left.detach().contiguous()
    pr = alg.proj_right.detach().contiguous()
    g1_w, g1_b = g1.weight.detach().contiguous(), g1.bias.detach().contiguous()
    g2_w, g2_b = g2.weight.detach().contiguous(), g2.bias.detach().contiguous()
    s1_w, s1_b = s1.weight.detach().contiguous(), s1.bias.detach().contiguous()
    s2_w, s2_b = s2.weight.detach().contiguous(), s2.bias.detach().contiguous()
    s3_w = s3.weight.detach().contiguous()

    B, N, _ = z_template.shape
    mid_buf = torch.empty_like(z_template)
    gx0_buf = torch.empty((B, N, 16), dtype=z_template.dtype, device=z_template.device)
    gx1_buf = torch.empty((B, N, 16), dtype=z_template.dtype, device=z_template.device)
    hist: list[torch.Tensor] = []

    def _reset() -> None:
        hist.clear()

    def _step(z: torch.Tensor) -> torch.Tensor:
        zc = z.contiguous()
        z_next = torch.empty_like(zc)
        use_pred = len(hist) == 2
        if use_pred:
            mid_buf.copy_(quadratic_midpoint_predictor(zc, hist[1], hist[0]))
        ok = ext.sp4_alg_midpoint_v4_coop_inplace(
            zc, z_next, mid_buf, gx0_buf, gx1_buf,
            dt, max_iters if use_pred else max(12, max_iters), use_pred,
            use_i4, mix_scale, bw0, bw1,
            w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
        )
        if not ok:
            ext.sp4_alg_midpoint_v4_noncoop_inplace(
                zc, z_next, mid_buf, gx0_buf, gx1_buf,
                dt, max(12, max_iters),
                use_i4, mix_scale, bw0, bw1,
                w_lin, pl, pr, g1_w, g1_b, g2_w, g2_b, s1_w, s1_b, s2_w, s2_b, s3_w,
            )
        if len(hist) < 2:
            hist.append(zc.detach().clone())
        else:
            hist[0].copy_(hist[1])
            hist[1].copy_(zc)
        return z_next

    _step.reset = _reset  # type: ignore[attr-defined]
    return _step


def benchmark_sp4_cuda_kernels(
    model: nn.Module,
    z_template: torch.Tensor,
    dt: float = 0.02,
    max_iters: int = 12,
    warmup: int = 20,
    repeats: int = 200,
) -> dict[str, dict[str, float]]:
    """Compare ``v3b``, ``v4_noncoop``, and ``v4_coop`` latency and exact parity on CUDA."""
    if not z_template.is_cuda or z_template.dtype != torch.float64:
        raise RuntimeError("benchmark_sp4_cuda_kernels requires a CUDA float64 tensor.")
    results: dict[str, dict[str, float]] = {}
    ref_rhs = model(z_template, create_graph=False)
    ref_step = None
    for kname in ("v3b", "v4_noncoop", "v4_coop"):
        pair = make_sp4_cuda_rhs_and_step(model, z_template, dt, max_iters, kernel=kname)
        if pair is None:
            continue
        rhs_fn, step_fn = pair
        rhs_err = (rhs_fn(z_template) - ref_rhs).abs().max().item()
        out_step = step_fn(z_template)
        if ref_step is None:
            ref_step = out_step
        step_err = (out_step - ref_step).abs().max().item()
        for _ in range(warmup):
            _ = step_fn(z_template)
        torch.cuda.synchronize(z_template.device)
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        for _ in range(repeats):
            _ = step_fn(z_template)
        t1.record()
        torch.cuda.synchronize(z_template.device)
        ms = t0.elapsed_time(t1) / repeats
        results[kname] = {"ms_per_step": ms, "rhs_parity": rhs_err, "step_parity": step_err}
    return results
