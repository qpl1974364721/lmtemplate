#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NaN 取证：不依赖 W&B，直接从 run 目录里的 ``log.jsonl`` / ``ckpt_*.pt``
定位"从哪一步开始 NaN"以及"NaN 到底发生在权重、梯度还是优化器状态"。

两个子命令（都能在集群上、训练 job 不动的情况下跑）：

    # 1) 看日志：第一个 NaN 是哪一步、它前面 10 行长什么样、之后有没有重跑
    python nan_forensics.py log  --run-dir /data/qpl/delta_net/runs/delta_net_0.4b_v7

    # 2) 看 checkpoint：哪个 ckpt 开始出现 nan/inf，是权重还是 muon/adamw 状态
    python nan_forensics.py ckpt --run-dir /data/qpl/delta_net/runs/delta_net_0.4b_v7 --all

为什么需要它：train.py 没有 ``torch.isfinite`` 检查、没有梯度裁剪，NaN 一旦写进
bf16 主权重就永远出不来（Muon 的 momentum buffer 也会一直带着 NaN），所以
W&B 上看到的"某个时间段开始全是 nan"其实只对应**一步**的数值事故。找到那一步
前面几行的 loss / gnorm / pnorm 走势，才能判断是数据尖峰、反向溢出还是 resume
带进来的坏状态。

注意：``log`` 子命令只用标准库；``ckpt`` 子命令需要 torch（在集群的
ncrc_train 环境里跑即可，CPU 就够，不会占 GPU）。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

TRAIN_METRICS = ("loss", "grad_norm", "param_norm")
ALL_METRICS = TRAIN_METRICS + ("val_loss",)

# log.jsonl 是 append 模式（训练重启不会清空），所以 step 会回退；按回退切段。
# 每一段 = 一次连续的训练进程。


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _finite(x) -> bool:
    return _is_num(x) and math.isfinite(float(x))


def _fmt(x, width=10, prec=4) -> str:
    if x is None:
        return "-".rjust(width)
    if not _is_num(x):
        return str(x).rjust(width)
    if math.isnan(float(x)):
        return "NaN".rjust(width)
    if math.isinf(float(x)):
        return ("+inf" if x > 0 else "-inf").rjust(width)
    a = abs(float(x))
    if a != 0 and (a < 1e-3 or a >= 1e5):
        return f"{x:.{max(1, prec - 1)}e}".rjust(width)
    return f"{x:.{prec}f}".rjust(width)


def load_log(path):
    rows = []
    # utf-8-sig: 兼容 Windows 上用 PowerShell/记事本写出的 BOM 头
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                # 训练被 kill 时可能留下半行，跳过即可
                continue
            if not isinstance(obj, dict):
                continue
            obj["__line__"] = lineno
            rows.append(obj)
    return rows


def split_segments(rows):
    """按 step 回退切段：一次训练进程 = 一段。"""
    segs, cur, prev = [], [], None
    for r in rows:
        s = r.get("step")
        if prev is not None and isinstance(s, int) and s < prev:
            segs.append(cur)
            cur = []
        cur.append(r)
        if isinstance(s, int):
            prev = s
    if cur:
        segs.append(cur)
    return segs


def bad_fields(row):
    return [k for k in ALL_METRICS if k in row and _is_num(row[k]) and not _finite(row[k])]


def print_header():
    print(f"{'line':>6} {'step':>8} {'loss':>10} {'gnorm':>10} {'pnorm':>10} "
          f"{'val_loss':>10} {'lr':>10}")


def print_row(r):
    print(f"{str(r.get('__line__', '')):>6} {str(r.get('step', '')):>8} "
          f"{_fmt(r.get('loss'))} {_fmt(r.get('grad_norm'))} {_fmt(r.get('param_norm'))} "
          f"{_fmt(r.get('val_loss'))} {_fmt(r.get('lr'))}")


def describe_segment(seg, window):
    """打印一段里的 NaN 起点及其上下文。返回是否有 NaN。"""
    seg = [r for r in seg if isinstance(r.get("step"), int)]
    if not seg:
        return False
    first_bad = None
    for i, r in enumerate(seg):
        if bad_fields(r):
            first_bad = i
            break

    steps = [r["step"] for r in seg]
    train_rows = [r for r in seg if "loss" in r]
    print(f"\n--- 进程段: step {steps[0]} -> {steps[-1]} "
          f"({len(seg)} 行, 其中训练行 {len(train_rows)}) ---")

    if first_bad is None:
        print("  这一段没有 NaN/inf。")
        return False

    r = seg[first_bad]
    print(f"  第一个非有限值: step {r['step']} (log.jsonl 第 {r['__line__']} 行), "
          f"坏字段 = {', '.join(bad_fields(r))}")
    if first_bad > 0:
        prev_step = seg[first_bad - 1]["step"]
        print(f"  上一个正常 step: {prev_step}  (相差 {r['step'] - prev_step} 步; "
              f"log_every=10 -> 若相差 10 说明是紧接着的下一行日志)")

    lo = max(0, first_bad - window)
    hi = min(len(seg), first_bad + 4)
    print(f"\n  NaN 前 {first_bad - lo} 行 + 之后 {hi - first_bad - 1} 行:")
    print_header()
    for x in seg[lo:hi]:
        if x is r:
            print("  " + "-" * 62)
        print_row(x)

    # 第一个坏的指标是哪一个？顺序能区分"前向爆"和"反向爆"
    order = []
    for k in ALL_METRICS:
        for x in seg:
            if k in x and _is_num(x[k]) and not _finite(x[k]):
                order.append((x["step"], k))
                break
    if order:
        print("\n  各指标第一次出现非有限值的 step:")
        for step, k in sorted(order):
            print(f"    {k:<10} step {step}")

    # 之后是否恢复过（同一段内）
    tail = [x for x in seg[first_bad:] if "loss" in x]
    finite_after = [x for x in tail if _finite(x.get("loss"))]
    if finite_after:
        print(f"\n  ! 同一进程段内 NaN 之后又有 {len(finite_after)} 个有限 loss"
              f"（最后一个是 step {finite_after[-1]['step']}），不是一坏到底。")
    return True


def cmd_log(args):
    path = args.log
    if not path:
        if not args.run_dir:
            raise SystemExit("需要 --log 或 --run-dir")
        path = os.path.join(args.run_dir, "log.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"找不到 {path}")

    rows = load_log(path)
    if not rows:
        raise SystemExit(f"{path} 是空的")

    print(f"log: {path}  ({len(rows)} 行)")
    segs = split_segments(rows)
    print(f"检测到 {len(segs)} 个训练进程段（step 回退 = 重启过）")

    any_bad = False
    for seg in segs:
        any_bad |= describe_segment(seg, args.window)

    if not any_bad:
        print("\n==> log.jsonl 里没有 NaN/inf。")
        print("    那 W&B 上的 NaN 只可能来自：(a) 那个 run 的 log.jsonl 不在这台机器上；"
              "(b) NaN 发生在别的 run（同名不同 run id）；"
              "(c) 上报的是 wandb 的 history 而不是 console log。")
    else:
        print("\n==> 下一步：用 `python nan_forensics.py ckpt --run-dir ... --all` "
              "看第一个 NaN step 之前/之后的 checkpoint 里权重和优化器状态。")
    return 0


# ---------------------------------------------------------------------------
# checkpoint 取证
# ---------------------------------------------------------------------------

def _torch_load(path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:          # torch < 2.0 没有 weights_only
        return torch.load(path, map_location="cpu")


def _stats(tensors):
    """返回 (nan 个数, inf 个数, max|.|, 平方和)。tensors 是生成器。"""
    import torch

    n_nan = n_inf = 0
    max_abs = 0.0
    sumsq = 0.0
    for t in tensors:
        if t is None:
            continue
        f = t.detach().float()
        n_nan += int(torch.isnan(f).sum())
        n_inf += int(torch.isinf(f).sum())
        if f.numel():
            max_abs = max(max_abs, float(f.abs().max()))
            sumsq += float(f.pow(2).sum())
    return n_nan, n_inf, max_abs, math.sqrt(sumsq)


def inspect_ckpt(path):
    import torch

    ckpt = _torch_load(path)
    step = ckpt.get("step")
    model = ckpt.get("model") or {}
    dt = ckpt.get("save_dtype")
    print(f"\n=== {os.path.basename(path)}  step={step}  save_dtype={dt} ===")

    tensors = [v for v in model.values() if torch.is_tensor(v)]
    n_nan, n_inf, mx, norm = _stats(tensors)
    print(f"  model : nan {n_nan:>6} | inf {n_inf:>6} | max|w| {mx:.4e} | |w|2 {norm:.4e}")
    if n_nan or n_inf:
        bad = []
        for k, v in model.items():
            if torch.is_tensor(v) and v.is_floating_point():
                f = v.float()
                if not bool(torch.isfinite(f).all()):
                    bad.append(k)
        print(f"          坏张量 {len(bad)} 个，前 5 个: {bad[:5]}")

    muon = ckpt.get("muon") or {}
    m_state = (muon.get("state") or {})
    bufs = [s.get("momentum_buffer") for s in m_state.values() if isinstance(s, dict)]
    if bufs:
        n_nan, n_inf, mx, norm = _stats(bufs)
        print(f"  muon  : nan {n_nan:>6} | inf {n_inf:>6} | max|buf| {mx:.4e} | |buf|2 {norm:.4e}")

    adamw = ckpt.get("adamw") or {}
    a_state = (adamw.get("state") or {})
    m_list = [s.get("exp_avg") for s in a_state.values() if isinstance(s, dict)]
    v_list = [s.get("exp_avg_sq") for s in a_state.values() if isinstance(s, dict)]
    if m_list:
        n_nan, n_inf, mx, norm = _stats(m_list)
        print(f"  adamw m: nan {n_nan:>6} | inf {n_inf:>6} | max|m| {mx:.4e} | |m|2 {norm:.4e}")
        n_nan, n_inf, mx, norm = _stats(v_list)
        v_zero = v_tiny = 0
        for s in a_state.values():
            v = s.get("exp_avg_sq")
            if torch.is_tensor(v):
                f = v.float()
                v_zero += int((f == 0).sum())
                v_tiny += int(((f > 0) & (f < 1e-30)).sum())
        print(f"  adamw v: nan {n_nan:>6} | inf {n_inf:>6} | max|v| {mx:.4e} | "
              f"v==0 {v_zero} | 0<v<1e-30 {v_tiny}")

    ss = ckpt.get("stream_states")
    if ss:
        try:
            s0 = ss[0]
            print(f"  stream : file_idx={s0.get('file_idx')} "
                  f"docs_in_file={s0.get('docs_in_file')} pending={len(s0.get('pending') or [])}")
        except Exception:  # noqa: BLE001
            pass
    del ckpt
    return None


def _step_of(path):
    base = os.path.basename(path)[len("ckpt_"):-len(".pt")]
    return int(base) if base.isdigit() else -1


def cmd_ckpt(args):
    if args.ckpt:
        paths = [args.ckpt]
    else:
        if not args.run_dir:
            raise SystemExit("需要 --ckpt 或 --run-dir")
        paths = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")), key=_step_of)
        if not args.all:
            paths = paths[-1:]
    if not paths:
        raise SystemExit("没有找到 ckpt_*.pt")

    print(f"检查 {len(paths)} 个 checkpoint")
    for p in paths:
        try:
            inspect_ckpt(p)
        except Exception as exc:  # noqa: BLE001
            print(f"\n=== {os.path.basename(p)} ===\n  读取失败: {exc}")
    print("\n判读：")
    print("  * model 里 nan/inf > 0  -> 这个 step 的权重已经坏了，之后的 ckpt 都不可用；")
    print("  * muon buffer nan/inf   -> Muon 动量被污染（train.py 没有任何清理逻辑，会一直坏下去）；")
    print("  * adamw v 出现 v==0 但 m 非零 -> AdamW 分母只剩 eps，更新会被放大；")
    print("  * 全部干净但 log 里 NaN  -> 事故发生在下一次 log 之前，用 log 子命令看前后 10 行。")
    return 0


def cmd_gate(args):
    """KDA 专查：A_log 有没有漂到 exp 溢出（chunk 内 cumsum 超 fp32）。"""
    import torch

    if args.ckpt:
        paths = [args.ckpt]
    else:
        if not args.run_dir:
            raise SystemExit("需要 --ckpt 或 --run-dir")
        paths = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")), key=_step_of)
        if not args.all:
            paths = paths[-1:]
    if not paths:
        raise SystemExit("没有找到 ckpt_*.pt")

    # gate = -exp(A_log) * softplus(z)，chunk 内 cumsum 存 fp32。
    # chunk_size=64 -> cumsum 溢出 fp32 的临界大约 A_log ≈ log(3.4e38 / 64) ≈ 84.5
    # （softplus(z)≈1 时）。到 88.7 时 exp(A_log) 自己就 inf 了。
    print(f"chunk 内 cumsum(fp32) 溢出临界: A_log ≈ 84.5 ；exp(A_log) 溢出临界: A_log ≈ 88.7\n")
    print(f"{'ckpt':<22} {'step':>7} {'max A_log':>10} {'max exp(A_log)':>15} "
          f"{'max|dt_bias|':>12}  最危险的一层")
    for p in paths:
        try:
            ck = _torch_load(p)
        except Exception as exc:  # noqa: BLE001
            print(f"{os.path.basename(p):<22} 读取失败: {exc}")
            continue
        model = ck.get("model") or {}
        worst = (-1e9, "", -1e9)
        max_bias = 0.0
        for k, v in model.items():
            if not torch.is_tensor(v) or not v.is_floating_point():
                continue
            if k.endswith("A_log"):
                f = v.float()
                e = float(torch.exp(f).max())
                if e > worst[2]:
                    worst = (float(f.max()), k, e)
            elif k.endswith("dt_bias"):
                max_bias = max(max_bias, float(v.float().abs().max()))
        if worst[1] == "":
            print(f"{os.path.basename(p):<22} 没有 A_log（不是 KDA 模型？）")
            continue
        print(f"{os.path.basename(p):<22} {str(ck.get('step')):>7} {worst[0]:>10.3f} "
              f"{worst[2]:>15.3e} {max_bias:>12.3f}  {worst[1]}")
    print("\n判读：")
    print("  * max A_log 到 80+ / max exp(A_log) 到 1e34+ -> 就是它：gate 的 chunk cumsum 溢出 fp32，")
    print("    下一步 exp(g_i - g_j) = exp(-inf - -inf) = NaN，loss/gnorm 同一步变 NaN 而 pnorm 仍正常。")
    print("  * A_log 都在 ±5 内 -> 不是门控溢出，去查数据 batch（intra-chunk 求逆在 beta→1、")
    print("    key 高度重复时接近奇异）。")
    return 0


def main(argv=None):
    # Windows 控制台默认 GBK，中文会乱码；Linux 上这句是 no-op
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    p = argparse.ArgumentParser(description="log.jsonl / checkpoint NaN 取证")
    sub = p.add_subparsers(dest="cmd")

    pl = sub.add_parser("log", help="分析 log.jsonl 里的第一个 NaN")
    pl.add_argument("--log", default=None)
    pl.add_argument("--run-dir", default=None)
    pl.add_argument("--window", type=int, default=10)
    pl.set_defaults(func=cmd_log)

    pc = sub.add_parser("ckpt", help="检查 checkpoint 里的 nan/inf")
    pc.add_argument("--ckpt", default=None)
    pc.add_argument("--run-dir", default=None)
    pc.add_argument("--all", action="store_true", help="检查全部 ckpt（默认只看最新的）")
    pc.set_defaults(func=cmd_ckpt)

    pg = sub.add_parser("gate", help="KDA 专查：A_log 是否漂到 exp 溢出")
    pg.add_argument("--ckpt", default=None)
    pg.add_argument("--run-dir", default=None)
    pg.add_argument("--all", action="store_true", help="检查全部 ckpt（默认只看最新的）")
    pg.set_defaults(func=cmd_gate)

    args = p.parse_args(argv)
    if not getattr(args, "func", None):
        p.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
