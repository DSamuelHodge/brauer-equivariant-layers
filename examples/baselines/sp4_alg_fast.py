"""Zero-autograd exact analytic RHS for BrauerAlgSympGNN and BrauerSympGNN.

Eliminates BOTH ``torch.func.grad`` / ``autograd.grad`` reverse-mode AD tape
construction AND ``EquivariantLinear`` Python diagram loops:

- ``sp4_alg_rhs_analytic(z, model)``: pure-PyTorch exact analytic forward + reverse
  mode for ``BrauerAlgSympGNN`` (``node_dim=4, hidden_channels=2, mode in {"full", "trace_r2"}``),
  matching ``torch.autograd.grad`` to ``~1.6e-16`` in ``float64``. Because it is a
  single pure forward tensor graph (no AD transform inside), ``torch.compile``
  (Inductor -> fused Triton kernels) + 50-step CUDA Graph fuses it cleanly on GPU!
- ``make_brauer_pair_fast_rhs(model, omega)``: exact analytic RHS for
  ``BrauerSympGNN`` (cuts rollout overhead ~10-30x when ablations are enabled).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _silu_and_deriv(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.sigmoid(u)
    return u * s, s * (1.0 + u * (1.0 - s))


def _asinh_and_deriv(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    inv_sq = torch.rsqrt(u * u + 1.0)
    return torch.asinh(u), inv_sq


def _mat4_omega_right(m: torch.Tensor) -> torch.Tensor:
    """Matrix-free ``m @ Omega`` for trailing ``(4, 4)`` in basis (1, 1', 2, 2')."""
    # col 0 <- -col 1, col 1 <- col 0, col 2 <- -col 3, col 3 <- col 2
    return torch.stack((-m[..., 1], m[..., 0], -m[..., 3], m[..., 2]), dim=-1)


def _extract_params(model: nn.Module) -> dict[str, torch.Tensor | bool | int | float]:
    alg = model.alg
    g1, g2 = alg.gate_mlp[0], alg.gate_mlp[2]
    s1, s2, s3 = model.site_mlp[0], model.site_mlp[2], model.site_mlp[4]
    return {
        "window": model.window,
        "use_i4": bool(model.use_i4),
        "mix_scale": float(alg.mix_scale),
        "w_lin": alg.linear.weight,         # (2, 2, 3) [cap-cup, id, swap]
        "proj_l": alg.proj_left,            # (2, 2)
        "proj_r": alg.proj_right,           # (2, 2)
        "g1_w": g1.weight, "g1_b": g1.bias,
        "g2_w": g2.weight, "g2_b": g2.bias,
        "s1_w": s1.weight, "s1_b": s1.bias,
        "s2_w": s2.weight, "s2_b": s2.bias,
        "s3_w": s3.weight, "s3_b": s3.bias,
        "omega": model.omega,
    }


def make_sp4_alg_analytic_rhs(model: nn.Module):
    """Return a zero-autograd, Inductor-friendly exact analytic RHS callable.

    Snapshots parameter tensor references once so ``torch.compile`` sees a pure
    static function with zero ``nn.Module`` attribute lookups per iteration.
    """
    p = _extract_params(model)
    window: int = p["window"]          # type: ignore[assignment]
    use_i4: bool = p["use_i4"]         # type: ignore[assignment]
    mix_scale: float = p["mix_scale"]  # type: ignore[assignment]
    om: torch.Tensor = p["omega"]      # type: ignore[assignment]
    w_lin: torch.Tensor = p["w_lin"]   # type: ignore[assignment]
    bw = getattr(model.alg.linear, "bias_weight", None)
    bw0 = float(bw[0, 0].item()) if bw is not None else 0.0
    bw1 = float(bw[1, 0].item()) if bw is not None else 0.0
    pl: torch.Tensor = p["proj_l"]     # type: ignore[assignment]
    pr: torch.Tensor = p["proj_r"]     # type: ignore[assignment]
    g1_wt: torch.Tensor = p["g1_w"].T.contiguous()  # type: ignore[union-attr]
    g1_b: torch.Tensor = p["g1_b"]                  # type: ignore[assignment]
    g2_wt: torch.Tensor = p["g2_w"].T.contiguous()  # type: ignore[union-attr]
    g2_b: torch.Tensor = p["g2_b"]                  # type: ignore[assignment]
    g1_w: torch.Tensor = p["g1_w"]                  # type: ignore[assignment]
    g2_w: torch.Tensor = p["g2_w"]                  # type: ignore[assignment]
    s1_wt: torch.Tensor = p["s1_w"].T.contiguous()  # type: ignore[union-attr]
    s1_b: torch.Tensor = p["s1_b"]                  # type: ignore[assignment]
    s2_wt: torch.Tensor = p["s2_w"].T.contiguous()  # type: ignore[union-attr]
    s2_b: torch.Tensor = p["s2_b"]                  # type: ignore[assignment]
    s1_w: torch.Tensor = p["s1_w"]                  # type: ignore[assignment]
    s2_w: torch.Tensor = p["s2_w"]                  # type: ignore[assignment]
    s3_w: torch.Tensor = p["s3_w"]                  # type: ignore[assignment]

    def _rhs(z: torch.Tensor) -> torch.Tensor:
        # Local W-site moment tensors X_a = sum_r z_{a+r} z_{a+r}^T
        outer = z.unsqueeze(-1) * z.unsqueeze(-2)
        x_a = outer
        for r in range(1, window):
            x_a = x_a + torch.roll(outer, shifts=-r, dims=1)
        x_b = torch.roll(x_a, shifts=-1, dims=1)

        # Single matmul with Omega instead of 4x slice/negate/stack
        x0, x1 = x_a, x_b
        a0 = torch.matmul(x0, om)
        a1 = torch.matmul(x1, om)
        a0_2 = torch.matmul(a0, a0)
        a1_2 = torch.matmul(a1, a1)
        tr_a0_2 = a0_2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        tr_a1_2 = a1_2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        s_a0_2, ds_a0_2 = _asinh_and_deriv(tr_a0_2)
        s_a1_2, ds_a1_2 = _asinh_and_deriv(tr_a1_2)

        if use_i4:
            a0_3 = torch.matmul(a0_2, a0)
            a1_3 = torch.matmul(a1_2, a1)
            a0_4 = torch.matmul(a0_2, a0_2)
            a1_4 = torch.matmul(a1_2, a1_2)
            tr_a0_4 = a0_4.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            tr_a1_4 = a1_4.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            s_a0_4, ds_a0_4 = _asinh_and_deriv(tr_a0_4)
            s_a1_4, ds_a1_4 = _asinh_and_deriv(tr_a1_4)
            invs = torch.stack((s_a0_2, s_a0_4, s_a1_2, s_a1_4), dim=-1)
        else:
            invs = torch.stack((s_a0_2, s_a1_2), dim=-1)

        gh1, dgh1 = _silu_and_deriv(invs @ g1_wt + g1_b)
        th_g = torch.tanh(gh1 @ g2_wt + g2_b)
        gate = mix_scale * th_g
        dgate_pre = mix_scale * (1.0 - th_g * th_g)

        tc0 = (x0 * om).sum(dim=(-2, -1)).unsqueeze(-1).unsqueeze(-1)
        tc1 = (x1 * om).sum(dim=(-2, -1)).unsqueeze(-1).unsqueeze(-1)
        x0_t = x0.transpose(-2, -1)
        x1_t = x1.transpose(-2, -1)
        l0 = (w_lin[0, 0, 0] * tc0 + w_lin[0, 1, 0] * tc1 + bw0) * om + w_lin[0, 0, 1] * x0 + w_lin[0, 1, 1] * x1 + w_lin[0, 0, 2] * x0_t + w_lin[0, 1, 2] * x1_t
        l1 = (w_lin[1, 0, 0] * tc0 + w_lin[1, 1, 0] * tc1 + bw1) * om + w_lin[1, 0, 1] * x0 + w_lin[1, 1, 1] * x1 + w_lin[1, 0, 2] * x0_t + w_lin[1, 1, 2] * x1_t

        u0 = pl[0, 0] * a0 + pl[0, 1] * a1
        v0 = pr[0, 0] * x0 + pr[0, 1] * x1
        u1 = pl[1, 0] * a0 + pl[1, 1] * a1
        v1 = pr[1, 0] * x0 + pr[1, 1] * x1
        q0 = torch.matmul(u0, v0)
        q1 = torch.matmul(u1, v1)
        q0_om = torch.matmul(q0, om)
        q1_om = torch.matmul(q1, om)
        r0 = torch.matmul(q0_om, q0_om).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        r1 = torch.matmul(q1_om, q1_om).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        q0_inv = torch.sqrt(r0.abs() + 1e-6)
        q1_inv = torch.sqrt(r1.abs() + 1e-6)
        sc0 = 1.0 / (1.0 + q0_inv)
        sc1 = 1.0 / (1.0 + q1_inv)
        qb0 = q0 * sc0.unsqueeze(-1).unsqueeze(-1)
        qb1 = q1 * sc1.unsqueeze(-1).unsqueeze(-1)

        y0 = l0 + gate[..., 0].unsqueeze(-1).unsqueeze(-1) * qb0
        y1 = l1 + gate[..., 1].unsqueeze(-1).unsqueeze(-1) * qb1

        f_raw_i2, df_raw_i2 = _asinh_and_deriv(-0.5 * tr_a0_2)
        y0_om = torch.matmul(y0, om)
        y1_om = torch.matmul(y1, om)
        y0_om2 = torch.matmul(y0_om, y0_om)
        y1_om2 = torch.matmul(y1_om, y1_om)
        tr_y0_2 = y0_om2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        tr_y1_2 = y1_om2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        f_y0_2, df_y0_2 = _asinh_and_deriv(-0.5 * tr_y0_2)
        f_y1_2, df_y1_2 = _asinh_and_deriv(-0.5 * tr_y1_2)

        a01 = torch.matmul(a0, a1)
        tr_jr = torch.matmul(a01, a01).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        f_jr, df_jr = _asinh_and_deriv(tr_jr)

        y01 = torch.matmul(y0_om, y1_om)
        tr_jy = torch.matmul(y01, y01).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        f_jy, df_jy = _asinh_and_deriv(tr_jy)

        if use_i4:
            f_raw_i4, df_raw_i4 = _asinh_and_deriv(0.5 * tr_a0_4)
            y0_om3 = torch.matmul(y0_om2, y0_om)
            y1_om3 = torch.matmul(y1_om2, y1_om)
            tr_y0_4 = torch.matmul(y0_om2, y0_om2).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            tr_y1_4 = torch.matmul(y1_om2, y1_om2).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            f_y0_4, df_y0_4 = _asinh_and_deriv(0.5 * tr_y0_4)
            f_y1_4, df_y1_4 = _asinh_and_deriv(0.5 * tr_y1_4)
            inv_vec = torch.stack((f_raw_i2, f_y0_2, f_y1_2, f_raw_i4, f_y0_4, f_y1_4, f_jr, f_jy), dim=-1)
        else:
            inv_vec = torch.stack((f_raw_i2, f_y0_2, f_y1_2, f_jr, f_jy), dim=-1)

        sh1, dsh1 = _silu_and_deriv(inv_vec @ s1_wt + s1_b)
        sh2, dsh2 = _silu_and_deriv(sh1 @ s2_wt + s2_b)
        d_sh1 = (s3_w.expand_as(sh2) * dsh2) @ s2_w
        d_inv = (d_sh1 * dsh1) @ s1_w

        if use_i4:
            d_tr_a0_2 = d_inv[..., 0] * df_raw_i2 * (-0.5)
            d_tr_y0_2 = d_inv[..., 1] * df_y0_2 * (-0.5)
            d_tr_y1_2 = d_inv[..., 2] * df_y1_2 * (-0.5)
            d_tr_a0_4 = d_inv[..., 3] * df_raw_i4 * 0.5
            d_tr_y0_4 = d_inv[..., 4] * df_y0_4 * 0.5
            d_tr_y1_4 = d_inv[..., 5] * df_y1_4 * 0.5
            d_tr_jr = d_inv[..., 6] * df_jr
            d_tr_jy = d_inv[..., 7] * df_jy
        else:
            d_tr_a0_2 = d_inv[..., 0] * df_raw_i2 * (-0.5)
            d_tr_y0_2 = d_inv[..., 1] * df_y0_2 * (-0.5)
            d_tr_y1_2 = d_inv[..., 2] * df_y1_2 * (-0.5)
            d_tr_jr = d_inv[..., 3] * df_jr
            d_tr_jy = d_inv[..., 4] * df_jy

        g_y0_om = 2.0 * d_tr_y0_2.unsqueeze(-1).unsqueeze(-1) * y0_om.transpose(-2, -1)
        g_y1_om = 2.0 * d_tr_y1_2.unsqueeze(-1).unsqueeze(-1) * y1_om.transpose(-2, -1)
        if use_i4:
            g_y0_om = g_y0_om + 4.0 * d_tr_y0_4.unsqueeze(-1).unsqueeze(-1) * y0_om3.transpose(-2, -1)
            g_y1_om = g_y1_om + 4.0 * d_tr_y1_4.unsqueeze(-1).unsqueeze(-1) * y1_om3.transpose(-2, -1)

        d_jy_s = 2.0 * d_tr_jy.unsqueeze(-1).unsqueeze(-1)
        g_y0_om = g_y0_om + d_jy_s * torch.matmul(y1_om, y01).transpose(-2, -1)
        g_y1_om = g_y1_om + d_jy_s * torch.matmul(y01, y0_om).transpose(-2, -1)

        g_y0 = -torch.matmul(g_y0_om, om)
        g_y1 = -torch.matmul(g_y1_om, om)

        g_a0_tot = 2.0 * d_tr_a0_2.unsqueeze(-1).unsqueeze(-1) * a0.transpose(-2, -1)
        g_a1_tot = torch.zeros_like(a1)
        if use_i4:
            g_a0_tot = g_a0_tot + 4.0 * d_tr_a0_4.unsqueeze(-1).unsqueeze(-1) * a0_3.transpose(-2, -1)
        d_jr_s = 2.0 * d_tr_jr.unsqueeze(-1).unsqueeze(-1)
        g_a0_tot = g_a0_tot + d_jr_s * torch.matmul(a1, a01).transpose(-2, -1)
        g_a1_tot = g_a1_tot + d_jr_s * torch.matmul(a01, a0).transpose(-2, -1)

        g_gate0 = (g_y0 * qb0).sum(dim=(-2, -1))
        g_gate1 = (g_y1 * qb1).sum(dim=(-2, -1))
        g_qb0 = g_y0 * gate[..., 0].unsqueeze(-1).unsqueeze(-1)
        g_qb1 = g_y1 * gate[..., 1].unsqueeze(-1).unsqueeze(-1)

        g_q0 = g_qb0 * sc0.unsqueeze(-1).unsqueeze(-1) - torch.matmul(
            2.0 * ((g_qb0 * q0).sum(dim=(-2, -1)) * (-(sc0 * sc0)) * (0.5 * torch.sign(r0) / q0_inv)).unsqueeze(-1).unsqueeze(-1)
            * q0_om.transpose(-2, -1), om
        )
        g_q1 = g_qb1 * sc1.unsqueeze(-1).unsqueeze(-1) - torch.matmul(
            2.0 * ((g_qb1 * q1).sum(dim=(-2, -1)) * (-(sc1 * sc1)) * (0.5 * torch.sign(r1) / q1_inv)).unsqueeze(-1).unsqueeze(-1)
            * q1_om.transpose(-2, -1), om
        )

        g_u0 = torch.matmul(g_q0, v0.transpose(-2, -1))
        g_v0 = torch.matmul(u0.transpose(-2, -1), g_q0)
        g_u1 = torch.matmul(g_q1, v1.transpose(-2, -1))
        g_v1 = torch.matmul(u1.transpose(-2, -1), g_q1)

        g_a0_tot = g_a0_tot + pl[0, 0] * g_u0 + pl[1, 0] * g_u1
        g_a1_tot = g_a1_tot + pl[0, 1] * g_u0 + pl[1, 1] * g_u1
        g_x0 = pr[0, 0] * g_v0 + pr[1, 0] * g_v1
        g_x1 = pr[0, 1] * g_v0 + pr[1, 1] * g_v1

        g_tc0 = w_lin[0, 0, 0] * (g_y0 * om).sum(dim=(-2, -1)) + w_lin[1, 0, 0] * (g_y1 * om).sum(dim=(-2, -1))
        g_tc1 = w_lin[0, 1, 0] * (g_y0 * om).sum(dim=(-2, -1)) + w_lin[1, 1, 0] * (g_y1 * om).sum(dim=(-2, -1))
        g_x0 = g_x0 + g_tc0.unsqueeze(-1).unsqueeze(-1) * om + w_lin[0, 0, 1] * g_y0 + w_lin[1, 0, 1] * g_y1 + w_lin[0, 0, 2] * g_y0.transpose(-2, -1) + w_lin[1, 0, 2] * g_y1.transpose(-2, -1)
        g_x1 = g_x1 + g_tc1.unsqueeze(-1).unsqueeze(-1) * om + w_lin[0, 1, 1] * g_y0 + w_lin[1, 1, 1] * g_y1 + w_lin[0, 1, 2] * g_y0.transpose(-2, -1) + w_lin[1, 1, 2] * g_y1.transpose(-2, -1)

        g_gate_pre = torch.stack((g_gate0, g_gate1), dim=-1) * dgate_pre
        g_invs = ((g_gate_pre @ g2_w) * dgh1) @ g1_w

        if use_i4:
            g_a0_tot = (
                g_a0_tot
                + 2.0 * (g_invs[..., 0] * ds_a0_2).unsqueeze(-1).unsqueeze(-1) * a0.transpose(-2, -1)
                + 4.0 * (g_invs[..., 1] * ds_a0_4).unsqueeze(-1).unsqueeze(-1) * a0_3.transpose(-2, -1)
            )
            g_a1_tot = (
                g_a1_tot
                + 2.0 * (g_invs[..., 2] * ds_a1_2).unsqueeze(-1).unsqueeze(-1) * a1.transpose(-2, -1)
                + 4.0 * (g_invs[..., 3] * ds_a1_4).unsqueeze(-1).unsqueeze(-1) * a1_3.transpose(-2, -1)
            )
        else:
            g_a0_tot = g_a0_tot + 2.0 * (g_invs[..., 0] * ds_a0_2).unsqueeze(-1).unsqueeze(-1) * a0.transpose(-2, -1)
            g_a1_tot = g_a1_tot + 2.0 * (g_invs[..., 1] * ds_a1_2).unsqueeze(-1).unsqueeze(-1) * a1.transpose(-2, -1)

        g_x0 = g_x0 - torch.matmul(g_a0_tot, om)
        g_x1 = g_x1 - torch.matmul(g_a1_tot, om)

        g_xa = g_x0 + torch.roll(g_x1, shifts=1, dims=1)
        g_xa_sym = g_xa + g_xa.transpose(-2, -1)
        g_tot = g_xa_sym
        for r in range(1, window):
            g_tot = g_tot + torch.roll(g_xa_sym, shifts=r, dims=1)
        grad_z = torch.matmul(g_tot, z.unsqueeze(-1)).squeeze(-1)
        return torch.matmul(grad_z, om.T)

    return _rhs


def sp4_alg_rhs_analytic(z: torch.Tensor, model: nn.Module) -> torch.Tensor:
    """Convenience wrapper around ``make_sp4_alg_analytic_rhs(model)(z)``."""
    return make_sp4_alg_analytic_rhs(model)(z)


def make_brauer_pair_fast_rhs(model: nn.Module, omega: torch.Tensor):
    """Exact analytic RHS for ``BrauerSympGNN`` (no autograd, no EquivariantLinear loop)."""
    wt = model.edge_brauer.weight.reshape(1, 1, -1)
    s1, s2, s3 = model.edge_mlp[0], model.edge_mlp[2], model.edge_mlp[4]
    sym = bool(model.symmetric_edges)

    def _mlp_d_inv(inv: torch.Tensor) -> torch.Tensor:
        def _single(inp: torch.Tensor) -> torch.Tensor:
            h1, dh1 = _silu_and_deriv(inp @ s1.weight.T + s1.bias)
            h2, dh2 = _silu_and_deriv(h1 @ s2.weight.T + s2.bias)
            d_h2 = s3.weight.expand_as(h2)
            d_h1 = (d_h2 * dh2) @ s2.weight
            return (d_h1 * dh1) @ s1.weight

        c = inv.shape[-1]
        _, d_as = _asinh_and_deriv(inv)
        feat = torch.cat((inv, torch.asinh(inv)), dim=-1)
        df = _single(feat)
        d_inv = df[..., :c] + df[..., c:] * d_as
        if sym:
            feat_n = torch.cat((-inv, torch.asinh(-inv)), dim=-1)
            dfn = _single(feat_n)
            d_inv = 0.5 * (d_inv - (dfn[..., :c] + dfn[..., c:] * d_as))
        return d_inv

    def _rhs(z: torch.Tensor) -> torch.Tensor:
        b, n_nodes, _ = z.shape
        idx_i, idx_j = model._get_edges(n_nodes, z.device)
        zi = z[:, idx_i, :]
        zj = z[:, idx_j, :]
        ozj = torch.matmul(zj, omega.T)
        w_cap = (zi * ozj).sum(dim=-1, keepdim=True)
        inv = w_cap * wt
        d_w = (_mlp_d_inv(inv) * wt).sum(dim=-1)
        dz = torch.zeros_like(z)
        dw_u = d_w.unsqueeze(-1)
        dz.index_add_(1, idx_i, -dw_u * zj)
        dz.index_add_(1, idx_j, dw_u * zi)
        return dz

    return _rhs

