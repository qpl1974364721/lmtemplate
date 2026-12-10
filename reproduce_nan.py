#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线复现 ``train.py --nan-action abort`` 保存下来的 NaN 现场。

用法::

    python reproduce_nan.py /data/qpl/kda/runs/kda_0.4b/nan_dump/step_0006530_loss
    python reproduce_nan.py <dump> --batch-index 3        # 只重放某一个 microbatch
    python reproduce_nan.py <dump> --rank 1               # 用 rank1 的 batch
    python reproduce_nan.py <dump> --anomaly              # 强制开 anomaly（默认对第一个坏 batch 自动开）

它做什么
========
1. 读 ``meta.json`` 里的 ``model_config`` 重建模型；
2. 加载 ``nan_ckpt_*.pt``（触发**之前**的权重，正常情况）或
   ``broken_model_*.pt``（优化器已经把权重写坏的情况）；
3. 用 dump 里保存的 batch 逐个重放 forward + backward；
4. 打印每个 microbatch 的 loss / grad_norm，以及每层输出的 ``max|.|``；
   一旦哪层出现非有限，后面会带 ``!``；
5. 第一个非有限的 microbatch 会自动用 ``torch.autograd.set_detect_anomaly(True)``
   再跑一遍，直接打印出产生 NaN 的算子链（forward 的 traceback）。

注意
====
* 需要和训练时一致的 fla / torch 环境，以及 GPU（fla 的 chunk kernel 只支持 CUDA）；
  没有 CUDA 时脚本仍可跑通流程，但真实模型会失败。
* ``rng.pt`` 只是随现场一起存下来备查，这里不重放 RNG（模型没有 dropout，
  前向对 RNG 不敏感）。
* 如果 dump 是 ``kind=weight``（权重已被写坏），第一个 microbatch 必然 NaN，
  anomaly 会指向第一个消费 NaN 权重的算子——那属于预期结果。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from contextlib import nullcontext

import torch

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_DTYPES = {
    "fp32": torch.float32, "float32": torch.float32,
    "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
    "fp16": torch.float16, "float16": torch.float16,
}


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_state(dump: str) -> str | None:
    for pat in ("nan_ckpt_*.pt", "broken_model_*.pt", "*.pt"):
        hits = sorted(glob.glob(os.path.join(dump, pat)))
        if hits:
            return hits[-1]
    return None


def _load_model(dump: str, meta: dict, device: torch.device, ckpt_path: str | None):
    from module.modeling import ModelConfig, ModelForCausalLM

    model_cfg = ModelConfig.from_dict(meta.get("model_config") or {})
    model = ModelForCausalLM(model_cfg)

    ckpt_path = ckpt_path or _find_state(dump)
    if not ckpt_path:
        raise SystemExit(f"{dump} 里没有权重文件（nan_ckpt_*.pt / broken_model_*.pt）")

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:          # torch < 2.0 没有 weights_only
        ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"[warn] 缺 {len(missing)} 个参数，例如 {missing[:3]}")
    if unexpected:
        print(f"[warn] 多 {len(unexpected)} 个参数，例如 {unexpected[:3]}")

    dtype_name = str((meta.get("train_config") or {}).get("param_dtype", "fp32")).lower()
    dtype = _DTYPES.get(dtype_name, torch.float32)
    model = model.to(device=device, dtype=dtype)
    model.train()

    print(f"[repro] 权重: {ckpt_path}")
    print(f"[repro] 模型: {model.num_parameters()/1e6:.1f}M | dtype={dtype} | device={device}")
    return model


def _install_layer_hooks(model):
    """记录每层输出的 max|.| 和是否有限。"""
    stats: dict[int, tuple[float, bool]] = {}

    def make(i):
        def hook(_mod, _inputs, output):
            t = output[0] if isinstance(output, tuple) else output
            if torch.is_tensor(t):
                f = t.detach().float()
                stats[i] = (float(f.abs().max()), bool(torch.isfinite(f).all()))
        return hook

    handles = [layer.register_forward_hook(make(i))
               for i, layer in enumerate(model.model.layers)]
    return stats, handles


def _grad_norm(model) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().float().pow(2).sum())
    return math.sqrt(total)


def _run_batch(model, batch, device, dropout=0.0):
    """跑一个 microbatch 的 forward+backward，返回 (loss, grad_norm)。"""
    model.zero_grad(set_to_none=True)
    batch = batch.to(device)
    x, y = batch[:, :-1], batch[:, 1:]
    # CPU 上不要用 autocast("cuda")：torch 会去查 CUDA 设备，纯 CPU 版直接抛错
    amp = (torch.autocast("cuda", dtype=torch.bfloat16)
           if device.type == "cuda" else nullcontext())
    with amp:
        out = model(input_ids=x, labels=y)
        loss = out.loss
    loss.backward()
    return float(loss.detach().float()), _grad_norm(model)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    ap = argparse.ArgumentParser(description="离线复现 dump_nan_snapshot 保存的 NaN 现场")
    ap.add_argument("dump", help="nan_dump/step_XXXXXX_<kind> 目录")
    ap.add_argument("--rank", type=int, default=0, help="用哪个 rank 的 batch（默认 0）")
    ap.add_argument("--batch-index", type=int, default=None, help="只重放指定的 microbatch")
    ap.add_argument("--ckpt", default=None, help="手动指定权重文件")
    ap.add_argument("--device", default=None, help="cpu / cuda（默认自动）")
    ap.add_argument("--anomaly", action="store_true",
                    help="对第一个坏 batch 之外也强制开 anomaly（默认只对第一个坏的自动开）")
    args = ap.parse_args()

    dump = args.dump
    meta_path = os.path.join(dump, "meta.json")
    if not os.path.exists(meta_path):
        raise SystemExit(f"找不到 {meta_path}（--nan-dump-dir 生成的目录）")
    meta = _load_json(meta_path)

    print(f"[repro] dump: {dump}")
    print(f"[repro] step={meta.get('step')} kind={meta.get('kind')} "
          f"loss={meta.get('loss')} gnorm={meta.get('grad_norm')} "
          f"params_all_finite={meta.get('params_all_finite')} "
          f"@ {meta.get('timestamp')}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda":
        print("[warn] 没有 CUDA：真实模型用的是 fla 的 chunk kernel，只能在 GPU 上复现；"
              "这里仅用于验证流程。")

    model = _load_model(dump, meta, device, args.ckpt)

    bpath = os.path.join(dump, f"batch_rank{args.rank}.pt")
    if not os.path.exists(bpath):
        raise SystemExit(f"找不到 {bpath}（dump 里每个 rank 各存一份）")
    batches = torch.load(bpath, map_location="cpu")
    print(f"[repro] batch: {bpath} | {len(batches)} 个 microbatch | "
          f"shape={tuple(batches[0].shape)}")

    stats, handles = _install_layer_hooks(model)
    first_bad = None
    try:
        for i, b in enumerate(batches):
            if args.batch_index is not None and i != args.batch_index:
                continue
            stats.clear()
            loss, gnorm = _run_batch(model, b, device)
            bad = not (math.isfinite(loss) and math.isfinite(gnorm))
            if i == 0 or bad:
                layers = " ".join(
                    f"L{k}:{v[0]:.2e}{'' if v[1] else '!'}" for k, v in sorted(stats.items()))
                print(f"[batch {i}] loss={loss:.6g} gnorm={gnorm:.3e} | {layers}")
            if bad:
                first_bad = i
                print(f"  -> 非有限：loss={loss} gnorm={gnorm}")
                break
    finally:
        for h in handles:
            h.remove()

    if first_bad is None:
        print("\n==> 用保存的 batch 没有复现出 NaN。")
        print("    可能原因：")
        print("    * dump 是 kind=weight（权重已坏），但这次没跑到坏权重对应的路径；")
        print("    * NaN 依赖 kernel 内部状态（autograd 看不到），或需要多卡/特定设备。")
        return 0

    print(f"\n==> 第一个非有限 microbatch = {first_bad}，开 anomaly 重放 ...")
    try:
        with torch.autograd.set_detect_anomaly(True):
            _run_batch(model, batches[first_bad], device)
    except RuntimeError as exc:
        print("\n[anomaly] 捕获到（下面就是产生 NaN 的算子链）:\n")
        print(exc)
        return 0

    print("[anomaly] 没有抛错：NaN 可能是在 Triton kernel 内部产生的，"
          "autograd 的 anomaly 检测不到；可以按 layer 输出的 ! 标记往上游查。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
