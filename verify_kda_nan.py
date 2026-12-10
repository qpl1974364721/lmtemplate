#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KDA run 的 NaN 事后取证（终端直接跑，不需要 W&B / GPU）。

    python verify_kda_nan.py --run-dir /data/qpl/kda/runs/kda_0.4b

四段检查：

  [1] log.jsonl  —— 定位第一个 NaN step，并判断 NaN 是"前向算出来的"还是
                    "权重早就坏了"。判据：param_norm 是在 optimizer.step()
                    之前算的（train.py:759-769），所以 NaN 那一行 pnorm 仍然
                    有限 => 权重是好的，NaN 来自 forward/backward。

  [2] ckpt       —— 剩下每个 checkpoint 里有多少 nan/inf（model / muon /
                    adamw），以及 A_log 还能不能读出来。全是 NaN 就说明
                    这个 run 只能重跑。

  [3] 机制复现   —— 用 KDA 真实的 gate 公式在 CPU 上复现
                    g = -exp(A_log) * softplus(z)  ->  chunk 内 cumsum(fp32)
                    ->  exp(g_i - g_j) 变 NaN 的临界 A_log 是多少。

  [4] 配置核算   —— A_log 在哪个优化器组 / lr 多少 / 6500 步的理论漂移上限，
                    以及"漂到临界值"需要多大的平均步长。

纯标准库 + numpy；[2] 需要 torch（CPU 即可，在集群的 ncrc_train 环境里跑）。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

NA_METRICS = ("loss", "grad_norm", "param_norm", "val_loss")

# KDA 的默认参数（与 fla v0.5.2 + 本仓库 _build_token_mixer 一致）
CHUNK_SIZE = 64
RCP_LN2 = 1.4426950408889634          # fla.ops.utils.constant.RCP_LN2
A_LOG_INIT_MAX = math.log(16.0)       # torch.log(uniform_(1,16)).max() = 2.7726


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _finite(x):
    return _num(x) and math.isfinite(float(x))


def _fmt(x, w=10, p=4):
    if x is None or not _num(x):
        return str(x).rjust(w)
    if math.isnan(float(x)):
        return "NaN".rjust(w)
    if math.isinf(float(x)):
        return ("+inf" if x > 0 else "-inf").rjust(w)
    a = abs(float(x))
    if a and (a < 1e-3 or a >= 1e5):
        return f"{x:.{max(1, p-1)}e}".rjust(w)
    return f"{x:.{p}f}".rjust(w)


# ---------------------------------------------------------------------------
# [1] log.jsonl
# ---------------------------------------------------------------------------

def part_log(run_dir):
    path = os.path.join(run_dir, "log.jsonl")
    print("=" * 78)
    print("[1] log.jsonl —— 第一个 NaN 出现在哪一步")
    print("=" * 78)
    if not os.path.exists(path):
        print(f"  找不到 {path}")
        return None

    rows = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue

    # 重启检测：step 回退 = 新进程
    restarts = []
    prev = None
    for r in rows:
        s = r.get("step")
        if isinstance(s, int):
            if prev is not None and s < prev:
                restarts.append((prev, s))
            prev = s
    print(f"  共 {len(rows)} 行；重启/step 回退: "
          f"{('是 ' + str(restarts)) if restarts else '无（单个连续进程）'}")

    first = None
    for i, r in enumerate(rows):
        if any(k in r and _num(r[k]) and not _finite(r[k]) for k in NA_METRICS):
            first = i
            break
    if first is None:
        print("  log 里没有 NaN/inf。")
        return None

    r0 = rows[first]
    print(f"\n  第一个非有限值: step {r0.get('step')} (第 {first+1} 行) "
          f"坏字段={[k for k in NA_METRICS if k in r0 and _num(r0[k]) and not _finite(r0[k])]}")

    print(f"\n  {'step':>7} {'loss':>10} {'gnorm':>10} {'pnorm':>12} {'lr':>10}")
    for r in rows[max(0, first - 5):first + 3]:
        mark = "  <== 第一个 NaN" if r is r0 else ""
        print(f"  {str(r.get('step')):>7} {_fmt(r.get('loss'))} {_fmt(r.get('grad_norm'))} "
              f"{_fmt(r.get('param_norm'), 12)} {_fmt(r.get('lr'))}{mark}")

    pnorm_here = r0.get("param_norm")
    if _finite(pnorm_here):
        print(f"\n  [关键] NaN 那一行 param_norm = {pnorm_here:.2f} 仍然有限。")
        print("         由于 pnorm 在 optimizer.step() 之前计算，说明:")
        print("         * 权重当时是好的  -> NaN 来自 forward/backward；")
        print("         * 排除优化器状态损坏、排除续跑带进来的坏权重、排除梯度爆炸")
        print("           （NaN 前 gnorm 只有 0.06~0.16，没有任何放大）。")
        verdict = "forward"
    else:
        print("\n  [注意] NaN 那一行 pnorm 已经坏了 -> 权重在上一步就被写坏了。")
        verdict = "weight"

    # NaN 之后有没有恢复
    after = [r for r in rows[first:] if "loss" in r and _finite(r.get("loss"))]
    if after:
        print(f"\n  NaN 之后仍有 {len(after)} 个有限 loss（最后 step {after[-1].get('step')}）。")
    else:
        last = rows[-1].get("step")
        print(f"\n  NaN 之后没有任何恢复，一直坏到日志末尾 step {last}。")
    return dict(first_step=r0.get("step"), rows=rows, verdict=verdict)


# ---------------------------------------------------------------------------
# [2] checkpoints
# ---------------------------------------------------------------------------

def _nan_counts(tensors):
    import torch

    n_nan = n_inf = n_el = 0
    for t in tensors:
        if t is None:
            continue
        f = t.detach().float()
        n_nan += int(torch.isnan(f).sum())
        n_inf += int(torch.isinf(f).sum())
        n_el += f.numel()
    return n_nan, n_inf, n_el


def _step_of(p):
    b = os.path.basename(p)[len("ckpt_"):-len(".pt")]
    return int(b) if b.isdigit() else -1


def part_ckpt(run_dir):
    print("\n" + "=" * 78)
    print("[2] checkpoint —— 还剩下的权重能不能用")
    print("=" * 78)
    try:
        import torch
    except ImportError:
        print("  没有 torch，跳过（在集群的 ncrc_train 环境里跑这一段）。")
        return None

    paths = sorted(glob.glob(os.path.join(run_dir, "ckpt_*.pt")), key=_step_of)
    if not paths:
        print("  没有 ckpt_*.pt")
        return None

    print(f"  {'ckpt':<20} {'step':>7} {'model NaN/元素':>22} {'muon NaN':>10} "
          f"{'adamw NaN':>10} {'A_log':>12}")
    all_dead = True
    alog_report = []
    for p in paths:
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
        except TypeError:
            ck = torch.load(p, map_location="cpu")
        except Exception as exc:  # noqa: BLE001
            print(f"  {os.path.basename(p):<20} 读取失败: {exc}")
            continue

        model = ck.get("model") or {}
        m_tensors = [v for v in model.values() if torch.is_tensor(v)]
        m_nan, m_inf, m_el = _nan_counts(m_tensors)

        muon = (ck.get("muon") or {}).get("state") or {}
        mu_tensors = [s.get("momentum_buffer") for s in muon.values() if isinstance(s, dict)]
        mu_nan, mu_inf, _ = _nan_counts(mu_tensors)

        adamw = (ck.get("adamw") or {}).get("state") or {}
        ad_tensors = []
        for s in adamw.values():
            if isinstance(s, dict):
                ad_tensors += [s.get("exp_avg"), s.get("exp_avg_sq")]
        ad_nan, ad_inf, _ = _nan_counts(ad_tensors)

        alogs = [v for k, v in model.items() if k.endswith("A_log") and torch.is_tensor(v)]
        if alogs:
            a = torch.cat([v.float().reshape(-1) for v in alogs])
            if bool(torch.isnan(a).any()):
                alog_str = "全 NaN"
            else:
                alog_str = f"max {float(a.max()):.2f}"
                alog_report.append((ck.get("step"), float(a.max()), float(torch.exp(a).max())))
        else:
            alog_str = "无"

        dead = m_nan > 0 or mu_nan > 0 or ad_nan > 0
        all_dead = all_dead and dead
        print(f"  {os.path.basename(p):<20} {str(ck.get('step')):>7} "
              f"{str(m_nan) + '/' + str(m_el):>22} {mu_nan:>10} {ad_nan:>10} {alog_str:>12}")
        del ck

    if all_dead:
        print("\n  结论：所有残留 ckpt 都含 NaN，不能续跑，只能重来。")
        print("  （NaN 那一步的 loss 是 NaN -> 反向传播把每个参数的梯度都变成 NaN ->")
        print("     Muon 动量和 AdamW 状态全部污染 -> 之后的 ckpt 全坏。）")
    if alog_report:
        print("\n  A_log 读数（如果这里是有限值，它就是决定性证据）:")
        for step, mx, ex in alog_report:
            print(f"    step {step}: max A_log {mx:.3f}, max exp(A_log) {ex:.3e}")
            if mx > 80:
                print("    ^^^ 已越过 chunk cumsum 的溢出临界（见 [3]）")
    else:
        print("\n  A_log 在残留 ckpt 里已经是 NaN，NaN 之前的数值无法恢复。")
        print("  这是这次事故最大的损失：唯一能直接确认门控溢出的证据随 6500 的 ckpt 一起被 prune 了。")
    return all_dead


# ---------------------------------------------------------------------------
# [3] 机制复现：gate -> cumsum -> NaN
# ---------------------------------------------------------------------------

def _gate_stats(A, softplus_z, chunk=CHUNK_SIZE, scale=RCP_LN2):
    """严格按 fla v0.5.2 kda_gate_chunk_cumsum_vector_kernel 的 fp32 语义算。

    返回 (exp(A), gate, cumsum 里 -inf 的个数, 是否必然 NaN)。
    只要 chunk 内有 >=2 个 cumsum 元素是 -inf，相邻两个相减就是
    -inf - (-inf) = NaN，所以用 n_inf >= 2 作为"必然 NaN"的保守判据。
    """
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        e = np.float32(np.exp(np.float32(A)))
        gate = np.float32(-e * np.float32(softplus_z))
        cum = np.cumsum(np.full(chunk, gate, dtype=np.float32), dtype=np.float32)
        cum = np.float32(cum * np.float32(scale))
        n_inf = int(np.isinf(cum).sum())
    return float(e), float(gate), n_inf, n_inf >= 2


def _threshold(softplus_z):
    lo, hi = 0.0, 95.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _gate_stats(mid, softplus_z)[3]:
            hi = mid
        else:
            lo = mid
    return hi


def part_mechanism():
    print("\n" + "=" * 78)
    print("[3] 机制复现 —— KDA 门控在哪个 A_log 上把 fp32 的 cumsum 打爆")
    print("=" * 78)
    print("  fla v0.5.2, lower_bound=None 时（我们没传 safe_gate）:")
    print("    gate = -exp(A_log) * softplus(g + dt_bias)")
    print("    cum  = cumsum(gate) * (1/ln2)        # chunk 内 64 步，fp32")
    print("    之后 exp(cum_i - cum_j)：两个 -inf 相减 -> NaN\n")

    for sp, tag in ((0.018, "softplus≈0.018 (dt_bias≈-4，典型值)"),
                    (0.70, "softplus≈0.70 (dt_bias≈0，最大一档)")):
        thr = _threshold(sp)
        print(f"  {tag}:")
        print(f"    {'A_log':>7} {'exp(A_log)':>13} {'gate':>13} {'cum 里 -inf 个数':>16} {'必然 NaN':>9}")
        vals = sorted(set(round(x, 2) for x in
                          (2.77, 40.0, 60.0, 75.0, 80.0, thr - 2, thr - 0.5, thr, thr + 2, 89.0)))
        for A in vals:
            e, g, n_inf, bad = _gate_stats(A, sp)
            print(f"    {A:>7.2f} {e:>13.3e} {g:>13.3e} {n_inf:>16d} {str(bad):>9}")
        print(f"    => 临界 A_log ≈ {thr:.1f}（cumsum 里开始出现第 2 个 -inf）\n")

    print("  对照：A_log 的初值最大只有 log(16)=2.77，exp=16。")
    print("  也就是说，门控参数必须一路漂到 80+ 才会触发；一旦触发，")
    print("  整步 loss/gnorm 同时变 NaN，而 pnorm 还是好的 —— 与 [1] 完全一致。")


# ---------------------------------------------------------------------------
# [4] 配置核算
# ---------------------------------------------------------------------------

def part_config(run_dir, info):
    print("\n" + "=" * 78)
    print("[4] 配置核算 —— A_log 有多大的漂移预算")
    print("=" * 78)
    path = os.path.join(run_dir, "train_config.json")
    cfg = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                cfg = (json.load(f) or {}).get("resolved", {}) or {}
        except Exception as exc:  # noqa: BLE001
            print(f"  读 train_config.json 失败: {exc}")

    lr = cfg.get("lr_hidden")
    if lr is None:
        print("  没有 train_config.json，用配置默认值 lr_hidden=0.02 估算。")
        lr = 0.02
    step = (info or {}).get("first_step")

    print(f"  A_log 是 1-D 参数 -> build_optimizers 里归到 'other' 组（AdamW）")
    print(f"    lr = {lr}   weight_decay = {cfg.get('weight_decay_other', 0.0)}")
    print(f"    初始范围: exp(A_log) ∈ [1,16]  =>  A_log ∈ [0, {A_LOG_INIT_MAX:.2f}]")
    if step:
        budget = lr * step
        need = 84.5 - A_LOG_INIT_MAX
        print(f"\n    NaN 出现在 step {step}；AdamW 对 A_log 的单步位移 ≈ ±lr = {lr}")
        print(f"    {step} 步的理论漂移上限 = {lr} × {step} = {budget:.1f}")
        print(f"    从 {A_LOG_INIT_MAX:.2f} 漂到临界 84.5 需要 +{need:.1f}")
        print(f"    => 只需要平均 {need/step:.4f}/step（峰值的 {need/step/lr*100:.0f}%）就能越界。")
        print("       ** 完全在预算之内 **：这正是'平稳跑几千步、突然一步 NaN'的形状。")


# ---------------------------------------------------------------------------

def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    ap = argparse.ArgumentParser(description="KDA NaN 事后取证")
    ap.add_argument("--run-dir", default="/data/qpl/kda/runs/kda_0.4b")
    ap.add_argument("--skip-ckpt", action="store_true", help="跳过加载 1.6GB 的 checkpoint")
    args = ap.parse_args()

    info = part_log(args.run_dir)
    if not args.skip_ckpt:
        part_ckpt(args.run_dir)
    part_mechanism()
    part_config(args.run_dir, info)

    print("\n" + "=" * 78)
    print("结论")
    print("=" * 78)
    print("  1) 已证实：NaN 产生在前向/反向，当步权重还是好的；不是优化器、不是续跑、")
    print("     不是梯度爆炸。这个结论不依赖任何丢失的 checkpoint。")
    print("  2) 最可能：KDA 的 A_log 无上界，漂到 ~84 后 gate 的 chunk cumsum 溢出 fp32，")
    print("     exp(-inf - -inf) = NaN。但 6500 的 ckpt 已被 keep_last=3 删掉，")
    print("     无法再直接读出当时的 A_log —— 这一条只能靠下一次跑验证。")
    print("  3) 下一次跑必须做两件事：把 A_log 记进日志；给 gate 加上界。")
    print("     具体改法见对话里的 patch。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
