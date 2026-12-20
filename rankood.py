#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RankOOD-HSI：把 CVPR 2026 论文《RankOOD: Class Ranking-based Out-of-Distribution
Detection》的排序思想迁移到高光谱图像（HSI）开放集分类，以 WHU-Hi-LongKou 为例。

硬约束（对应需求）：
  1. 只有测试集可以出现 OOD 样本：训练 / 验证 / PCA 拟合 / 标准化 / 阈值标定
     全部只使用 ID 类别像素，OOD 类别像素仅在构造测试集时被采样。
  2. 充分利用 CUDA：整幅 PCA 图像常驻显存，13x13 patch 用 F.unfold 在 GPU 上
     分块并行提取；全部样本 patch 常驻 GPU，训练/推理用 index_select 零拷贝取批；
     AMP 混合精度 + channels_last + cuDNN 并行。
  3. Python 3.9 兼容语法（不使用 3.10+ 的 match / X | Y 运行时联合类型等）。
  4. 默认 5 个随机种子一次命令批量跑完，输出每个 seed、均值、标准差、极差。
  5. 指标：ID 分类 OA / AA / Kappa；OOD 检测 ood_acc / AUROC / FPR95 / 召回率。
  6. 默认读取 WHU-Hi-LongKou（550x400x270，9 类）。
  7. PCA 降到 64 维，patch 大小 13x13。

用法：
  python rankood_hsi.py --data-dir ./datasets/WHU-Hi-LongKou
  python rankood_hsi.py --smoke-test          # 无数据、无 GPU 时用合成数据自检
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score

# -----------------------------------------------------------------------------
# 基础工具
# -----------------------------------------------------------------------------

def seed_all(seed: int, deterministic: bool = True) -> None:
    """固定 python / numpy / torch / CUDA 随机源。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # 保证 5 次 seed 之间的差异来自「数据划分 + 初始化」而非 cuDNN 不确定性
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def amp_autocast(enabled: bool, device: torch.device):
    """兼容 torch 1.x / 2.x 的 AMP 上下文。"""
    if device.type != "cuda" or not enabled:
        return contextlib.nullcontext()
    try:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(enabled=True)


def make_grad_scaler(enabled: bool, device: torch.device):
    if device.type != "cuda" or not enabled:
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def to_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return t.to(device, non_blocking=True)


# -----------------------------------------------------------------------------
# 数据加载与划分
# -----------------------------------------------------------------------------

def _mat_pick(mat: Dict, ndim: int, prefer: Sequence[str]) -> np.ndarray:
    """自动探测 .mat 里的变量名，不依赖具体发行版 key。"""
    cands = [(k, v) for k, v in mat.items()
             if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == ndim]
    for key in prefer:
        for k, v in cands:
            if k.lower() == key.lower():
                return v
    if not cands:
        raise ValueError("在 .mat 中找不到 %d 维数组，实际 keys=%s" % (ndim, list(mat.keys())))
    if len(cands) > 1:
        print("[warn] .mat 中存在多个 %d 维数组 %s，默认取第一个 %s"
              % (ndim, [k for k, _ in cands], cands[0][0]))
    return cands[0][1]


def load_longkou(data_dir: str, img_name: str, gt_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """返回 img(H,W,B) float32 与 gt(H,W) int64（0=未标注，1..9=类别）。"""
    img_path = Path(data_dir) / img_name
    gt_path = Path(data_dir) / gt_name
    if not img_path.exists() or not gt_path.exists():
        raise FileNotFoundError(
            "找不到 Longkou 数据：\n  %s\n  %s\n"
            "请从武汉大学 RSIDEA / Zenodo 下载 WHU_Hi_LongKou.mat 与 "
            "WHU_Hi_LongKou_gt.mat 放到 --data-dir 目录，或用 --smoke-test 自检。"
            % (img_path, gt_path))
    img = _mat_pick(loadmat(str(img_path)), 3,
                    ["WHU_Hi_LongKou", "longkou", "data", "img"])
    gt = _mat_pick(loadmat(str(gt_path)), 2,
                   ["WHU_Hi_LongKou_gt", "gt", "label", "ground_truth"])
    img = np.asarray(img, dtype=np.float32)
    gt = np.asarray(gt).astype(np.int64)
    # 兼容 (B,H,W) 排布
    if img.shape[0] in (270, 274) and img.shape[1] != img.shape[0]:
        img = np.transpose(img, (1, 2, 0))
    img = np.ascontiguousarray(img)
    if gt.T.shape == img.shape[:2] and gt.shape != img.shape[:2]:
        gt = np.ascontiguousarray(gt.T)
    if gt.shape != img.shape[:2]:
        raise ValueError("影像与真值图尺寸不一致：img=%s gt=%s" % (img.shape, gt.shape))
    return img, gt


def make_synthetic(h: int = 64, w: int = 64, bands: int = 270,
                   num_classes: int = 9, seed: int = 1234):
    """--smoke-test 用的合成 HSI，保证每类像素数足够。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((h, w))
    blocks = (yy // 8) * 8 + (xx // 8)
    gt = (blocks % num_classes + 1).astype(np.int64)
    centers = rng.normal(0.0, 1.0, (num_classes + 1, bands)).astype(np.float32)
    img = centers[gt] + 0.25 * rng.standard_normal((h, w, bands)).astype(np.float32)
    return np.ascontiguousarray(img, dtype=np.float32), gt


def build_splits(gt: np.ndarray, ood_classes: Sequence[int], seed: int,
                 train_per_class: int, val_per_class: int):
    """
    划分口径（用户指定）：
      - train：每个 ID 类随机取 train_per_class 个像素（按个数指定）
      - val  ：每个 ID 类再随机取 val_per_class 个像素（按个数指定）
      - test ：全部非背景像素 (gt > 0) 中，去掉 train + val 后的**剩余所有像素**；
               OOD 类没有 train / val，因此其全部像素都在 test
      - 背景 gt == 0 不进入任何集合

    关键约束：train / val 100% 为 ID 像素；OOD 像素仅进入 test。
    返回 (coords, labels, is_ood) 三元组 × 3、ID 类数 C、各类划分计数。
    """
    rng = np.random.default_rng(seed)
    num_orig = int(gt.max())
    ood_set = set(int(c) for c in ood_classes)
    assert all(1 <= c <= num_orig for c in ood_set), "OOD 类别必须在 1..%d 内" % num_orig
    id_orig = [c for c in range(1, num_orig + 1) if c not in ood_set]
    assert len(id_orig) >= 2, "至少保留 2 个 ID 类别"
    assert train_per_class > 0 and val_per_class > 0, "每类训练/验证个数必须为正"
    label_map = {c: i for i, c in enumerate(id_orig)}
    C = len(id_orig)

    tr_c, tr_y, tr_o = [], [], []
    va_c, va_y, va_o = [], [], []
    te_c, te_y, te_o = [], [], []
    counts = {}

    for c in id_orig:
        coords = np.argwhere(gt == c).astype(np.int64)
        rng.shuffle(coords)
        n = len(coords)
        n_tr = min(train_per_class, n)
        n_va = min(val_per_class, max(0, n - n_tr))
        tr, va, rest = coords[:n_tr], coords[n_tr:n_tr + n_va], coords[n_tr + n_va:]
        y = label_map[c]
        tr_c.append(tr); tr_y += [y] * len(tr); tr_o += [0] * len(tr)
        va_c.append(va); va_y += [y] * len(va); va_o += [0] * len(va)
        te_c.append(rest); te_y += [y] * len(rest); te_o += [0] * len(rest)
        counts[c] = (len(tr), len(va), len(rest))

    for c in sorted(ood_set):
        coords = np.argwhere(gt == c).astype(np.int64)
        rng.shuffle(coords)                  # 全量进测试，shuffle 只为随机化批次顺序
        te_c.append(coords)
        te_y += [-1] * len(coords)          # -1 表示该像素无 ID 类别标签
        te_o += [1] * len(coords)           # 仅测试集出现 OOD
        counts[c] = (0, 0, len(coords))

    def pack(cl, yl, ol):
        return (np.concatenate(cl, axis=0).astype(np.int64),
                np.asarray(yl, dtype=np.int64),
                np.asarray(ol, dtype=np.int64))

    train, val, test = pack(tr_c, tr_y, tr_o), pack(va_c, va_y, va_o), pack(te_c, te_y, te_o)

    # 硬性校验：test 恰好 = 所有非背景像素 - train - val，无遗漏、无重复
    n_labeled = int((gt > 0).sum())
    n_expected_test = n_labeled - len(train[0]) - len(val[0])
    assert len(test[0]) == n_expected_test, \
        "测试集未覆盖全部剩余样本：%d != %d" % (len(test[0]), n_expected_test)
    assert np.all(train[2] == 0) and np.all(val[2] == 0), "训练/验证集绝不能含 OOD 样本"
    assert int(test[2].sum()) > 0, "测试集必须含 OOD 样本"
    n_ood_pixels = int(np.isin(gt, list(ood_set)).sum())
    assert int(test[2].sum()) == n_ood_pixels, "OOD 像素必须全部且仅出现在测试集"
    # 三个集合的坐标两两不重叠（编码成 y*W+x 做集合运算，避免构造大 tuple set）
    width = gt.shape[1]
    enc = lambda a: a[0][:, 0].astype(np.int64) * width + a[0][:, 1]
    e_tr, e_va, e_te = enc(train), enc(val), enc(test)
    assert len(np.intersect1d(e_tr, e_va)) == 0 and \
           len(np.intersect1d(e_tr, e_te)) == 0 and \
           len(np.intersect1d(e_va, e_te)) == 0, "train / val / test 出现重叠像素"
    return train, val, test, C, counts


def pca_preprocess(img: np.ndarray, train_coords: np.ndarray, pca_dim: int
                   ) -> np.ndarray:
    """
    标准化 + PCA 的拟合统计量只来自 ID 训练像素；变换固定后应用于整幅影像。
    OOD 测试像素只经过这个「已冻结」的变换，不参与任何拟合。
    """
    ty, tx = train_coords[:, 0], train_coords[:, 1]
    tr = img[ty, tx].astype(np.float32)
    mean = tr.mean(axis=0)
    std = tr.std(axis=0) + 1e-6
    flat = np.ascontiguousarray((img.reshape(-1, img.shape[-1]) - mean) / std)
    pca = PCA(n_components=min(pca_dim, img.shape[-1]), svd_solver="full")
    pca.fit((tr - mean) / std)               # 只在 ID 训练像素上拟合
    out = pca.transform(flat).astype(np.float32)
    out = out.reshape(img.shape[0], img.shape[1], -1)
    return np.ascontiguousarray(out), pca


# -----------------------------------------------------------------------------
# Patch 提取：GPU 分块 unfold（CUDA 并行）/ CPU 回退
# -----------------------------------------------------------------------------

def extract_patches_gpu(img_chw: torch.Tensor, coords: np.ndarray, patch: int,
                        chunk_rows: int) -> torch.Tensor:
    """
    img_chw: (C,H,W) 常驻 GPU；coords: (N,2)=[y,x]。
    用 F.unfold 按行分块一次性生成该行块所有像素的 13x13 patch，再按坐标 gather，
    避免 CPU->GPU 逐样本拷贝，也避免一次性展开整图 ~9.5GB 的中间张量。
    """
    C, H, W = img_chw.shape
    p = patch // 2
    device = img_chw.device
    padded = F.pad(img_chw.unsqueeze(0), (p, p, p, p), mode="reflect")
    ys = torch.as_tensor(coords[:, 0], dtype=torch.long, device=device)
    xs = torch.as_tensor(coords[:, 1], dtype=torch.long, device=device)
    N = len(coords)
    out = torch.empty((N, C, patch, patch), dtype=img_chw.dtype, device=device)
    for rs in range(0, H, max(1, chunk_rows)):
        re = min(rs + chunk_rows, H)
        sel = (ys >= rs) & (ys < re)
        if not bool(sel.any()):
            continue
        idx = sel.nonzero(as_tuple=False).flatten()
        sub = padded[:, :, rs:re + 2 * p, :].contiguous()
        cols = F.unfold(sub, kernel_size=patch)           # (1, C*P*P, (re-rs)*W)
        flat = ((ys[idx] - rs) * W + xs[idx]).long()      # 行优先列索引
        pf = cols[0, :, flat].transpose(0, 1).contiguous()  # (M, C*P*P)
        out[idx] = pf.reshape(-1, C, patch, patch)
    return out


def extract_patches_cpu(img_chw: np.ndarray, coords: np.ndarray, patch: int) -> np.ndarray:
    """无 GPU / 显存不足时的 numpy 滑窗回退路径。"""
    p = patch // 2
    padded = np.pad(img_chw, ((0, 0), (p, p), (p, p)), mode="reflect")
    sw = np.lib.stride_tricks.sliding_window_view(padded, (patch, patch), axis=(1, 2))
    patches = sw[:, coords[:, 0], coords[:, 1], :, :]      # (C,N,P,P)
    return np.ascontiguousarray(np.transpose(patches, (1, 0, 2, 3)))


def build_patch_cache(img_pca: np.ndarray, all_coords: np.ndarray,
                      patch: int, patch_device: str, device: torch.device,
                      chunk_rows: int) -> Tuple[Callable[[torch.Tensor], torch.Tensor], str, int]:
    """
    返回 take(idx_cpu) -> (B,C,P,P) on device；以及缓存位置、显存占用字节数。
    all_coords 为 train/val/test 全部坐标的拼接，各集合用切片索引。
    """
    H, W, C = img_pca.shape
    N = len(all_coords)
    bytes_needed = N * C * patch * patch * 4
    use_gpu = False
    if device.type == "cuda":
        if patch_device == "gpu":
            use_gpu = True
        elif patch_device == "cpu":
            use_gpu = False
        else:  # auto：留出 chunk 临时显存与模型/激活空间
            free, total = torch.cuda.mem_get_info(device)
            chunk_bytes = C * patch * patch * chunk_rows * W * 4
            use_gpu = (bytes_needed + chunk_bytes) < 0.55 * free
            print("[info] patch 缓存 %.2f GB / 可用显存 %.2f GB -> %s"
                  % (bytes_needed / 2**30, free / 2**30, "GPU" if use_gpu else "CPU pinned"))
    elif patch_device == "gpu":
        print("[warn] 未检测到 CUDA，patch 缓存回退到 CPU")

    if use_gpu:
        img_t = torch.from_numpy(np.transpose(img_pca, (2, 0, 1)).copy()).to(device)
        cache = extract_patches_gpu(img_t, all_coords, patch, chunk_rows)
        del img_t
        def take(idx_cpu: torch.Tensor) -> torch.Tensor:
            return cache.index_select(0, idx_cpu.to(device, non_blocking=True))
        return take, "gpu", bytes_needed

    cache_cpu = torch.from_numpy(extract_patches_cpu(
        np.transpose(img_pca, (2, 0, 1)).copy(), all_coords, patch))
    if device.type == "cuda":
        cache_cpu = cache_cpu.pin_memory()
    def take(idx_cpu: torch.Tensor) -> torch.Tensor:
        return cache_cpu[idx_cpu].to(device, non_blocking=True)
    return take, "cpu_pinned", 0


class OnTheFlyPatches:
    """
    全量测试集专用：整幅 PCA 影像常驻显存，每个 batch 用一次高级索引在 GPU 上
    即时生成 13x13 patch。显存占用与总样本数解耦（只有 O(B*C*P*P)），
    全程无 CPU->GPU 逐样本拷贝，仍是完整 CUDA 并行。

    做法：padded[:, gy.ravel(), gx.ravel()] -> (C, B*P*P) -> (B,C,P,P)，
    等价于对每个 (y+dy, x+dx) 取邻域，但只需一次张量索引 kernel。

    坐标约定：反射填充后，原图像素 (y,x) 落在 padded 的 (y+p, x+p)；
    以它为中心的 13x13 patch 对应 padded[y : y+P, x : x+P]，
    因此索引偏移是 0..P-1（而不是 -p..p）。
    """

    def __init__(self, img_chw: np.ndarray, all_coords: np.ndarray,
                 patch: int, device: torch.device):
        p = patch // 2
        self.patch = patch
        self.device = device
        self.cuda = (device.type == "cuda")
        padded_np = np.ascontiguousarray(
            np.pad(img_chw, ((0, 0), (p, p), (p, p)), mode="reflect"))
        if self.cuda:
            self.padded = torch.from_numpy(padded_np).to(device)
            self.coords = torch.as_tensor(all_coords, dtype=torch.long, device=device)
            self.off = torch.arange(patch, dtype=torch.long, device=device)
            self.padded_np = None
        else:
            self.padded_np = padded_np
            self.coords = np.ascontiguousarray(all_coords, dtype=np.int64)
            self.off = np.arange(patch, dtype=np.int64)

    def take(self, idx_cpu: torch.Tensor) -> torch.Tensor:
        P = self.patch
        if self.cuda:
            idx = idx_cpu.to(self.device, non_blocking=True)
            ys, xs = self.coords[idx, 0], self.coords[idx, 1]
            B = int(ys.numel())
            gy = (ys[:, None, None] + self.off[None, :, None]).expand(B, P, P)
            gx = (xs[:, None, None] + self.off[None, None, :]).expand(B, P, P)
            C = self.padded.shape[0]
            flat = self.padded[:, gy.reshape(-1), gx.reshape(-1)]  # (C, B*P*P)
            return flat.reshape(C, B, P, P).permute(1, 0, 2, 3).contiguous()

        idx = idx_cpu.numpy()
        ys, xs = self.coords[idx, 0], self.coords[idx, 1]
        B = len(ys)
        gy = np.broadcast_to(ys[:, None, None] + self.off[None, :, None], (B, P, P))
        gx = np.broadcast_to(xs[:, None, None] + self.off[None, None, :], (B, P, P))
        C = self.padded_np.shape[0]
        flat = self.padded_np[:, gy.reshape(-1), gx.reshape(-1)]
        pat = flat.reshape(C, B, P, P).transpose(1, 0, 2, 3).copy()
        return torch.from_numpy(pat).to(self.device)


def build_patch_source(img_pca: np.ndarray, all_coords: np.ndarray,
                       patch: int, patch_mode: str, patch_device: str,
                       device: torch.device, chunk_rows: int
                       ) -> Tuple[Callable[[torch.Tensor], torch.Tensor], str, int]:
    """
    统一 patch 源。全量测试集下 N≈20 万，全量缓存需 N*64*13*13*4 ≈ 8.6 GB，
    因此默认 auto：显存放得下就 cache，放不下自动切到 onthefly（纯 GPU 即时生成）。
    返回 take(idx_cpu) -> (B,C,P,P)、模式名、估算显存/内存字节数。
    """
    H, W, C = img_pca.shape
    N = len(all_coords)
    bytes_full = N * C * patch * patch * 4
    img_chw = np.ascontiguousarray(np.transpose(img_pca, (2, 0, 1)))

    free = 0
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
    chunk_bytes = C * patch * patch * chunk_rows * W * 4

    if patch_mode == "auto":
        if device.type != "cuda":
            mode = "onthefly"
        elif patch_device == "cpu":
            mode = "onthefly"          # 强制 CPU 缓存对全量数据不划算
        elif (bytes_full + chunk_bytes) < 0.5 * free:
            mode = "cache"
        else:
            mode = "onthefly"
    else:
        mode = patch_mode            # "cache" / "onthefly"

    if mode == "onthefly":
        src = OnTheFlyPatches(img_chw, all_coords, patch, device)
        bytes_used = (C * (H + patch - 1) * (W + patch - 1) * 4
                      + N * 2 * 8)
        print("[info] 全量测试集 N=%d，全量缓存需 %.2f GB；采用 %s 即时生成，"
              "整图常驻显存 %.2f MB"
              % (N, bytes_full / 2**30,
                 "GPU" if device.type == "cuda" else "CPU",
                 bytes_used / 2**20))
        return src.take, "onthefly_gpu" if device.type == "cuda" else "onthefly_cpu", bytes_used

    take, loc, b = build_patch_cache(img_pca, all_coords, patch, patch_device,
                                    device, chunk_rows)
    return take, "cache_" + loc, b


# -----------------------------------------------------------------------------
# 模型与 RankOOD 损失
# -----------------------------------------------------------------------------

class HSINet(nn.Module):
    """轻量 2D CNN：输入 (B,64,13,13) -> C 个 ID 类 logits。"""

    def __init__(self, in_ch: int = 64, num_classes: int = 6, width: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(width * 2), nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, width * 2, 1, bias=False),
            nn.BatchNorm2d(width * 2), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(width * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x).flatten(1))


def listmle_loss(logits: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """
    Plackett-Luce / ListMLE（论文 Eq.2-3）：
      L = -sum_i [ l_{pi_i} - log sum_{j>=i} exp(l_{pi_j}) ]
    用 logcumsumexp 全向量化实现，数值稳定、完全 GPU 并行。
    logits: (B,C) float32；perm: (B,K) 目标排列（每个样本真类的 canonical rank）。
    """
    s = logits.gather(1, perm)                       # (B,K)
    suffix = torch.logcumsumexp(s.flip(1), dim=1).flip(1)  # log sum_{j>=i} exp(s_j)
    return (suffix - s).sum(dim=1).mean()


def compute_canonical(logits: torch.Tensor, y: torch.Tensor, C: int, K: int
                      ) -> torch.Tensor:
    """
    论文 Sec.3.1：由预训练 CE 模型的「正确分类 ID 样本」统计 RPM（C x K），
    再解 0-1 ILP 得到每个类固定的 canonical ranking。
    因目标函数 max sum x_ij p_ij 且约束为「每 rank 一类、每类至多一次」，
    K<=C 时等价于矩形线性分配问题，用 Hungarian 精确求解（无 MILP 依赖）。
    另外固定 rank0 = 该类自身，与论文示例一致。
    """
    device = logits.device
    pred = logits.argmax(1)
    order = torch.argsort(logits, dim=1, descending=True)[:, :K]
    canonical = torch.zeros((C, K), dtype=torch.long, device=device)
    for c in range(C):
        sel = (y == c) & (pred == c)
        M = int(sel.sum())
        P = np.zeros((C, K), dtype=np.float64)
        if M > 0:
            r = order[sel].detach().cpu().numpy()   # (M,K)，RPM 统计一次性完成
            cnt = np.zeros((C, K), dtype=np.float64)
            for j in range(K):
                cnt[:, j] = np.bincount(r[:, j], minlength=C)[:C]
            P = cnt / max(M, 1)
        else:
            P[c, 0] = 1.0
            P[:, 1:] = 1.0 / max(C, 1)
        cost = -P.copy()
        cost[:, 0] = 1e6                 # 强制 rank0 = c
        cost[c, 0] = -P[c, 0]
        if K > 1:
            cost[c, 1:] = 1e6           # c 不再出现在其它 rank
        rows, cols = linear_sum_assignment(cost)
        perm = np.full(K, -1, dtype=np.int64)
        for i, j in zip(rows, cols):
            perm[j] = i
        for j in range(K):              # 极端情况下补齐（rectangular 分配）
            if perm[j] < 0:
                used = set(perm.tolist())
                cand = max([i for i in range(C) if i not in used],
                           key=lambda i: P[i, j])
                perm[j] = cand
        canonical[c] = torch.as_tensor(perm, dtype=torch.long, device=device)
    return canonical


def compute_ref_profiles(logits: torch.Tensor, y: torch.Tensor,
                         canonical: torch.Tensor, C: int, K: int,
                         percentile: float) -> torch.Tensor:
    """
    论文 Sec.3.3：从「top1 正确且至少 N 个 rank 位置预测正确」的训练样本中，
    按 canonical 顺序取每个 rank 的 95 分位 logit 作为类相关参考阈值 Ref^c_i。
    N 从 K 递减，取保证每类都有样本的最小 N（不引入任何 OOD 数据）。
    """
    device = logits.device
    target = canonical[y]                                    # (N,K)
    pred_order = torch.argsort(logits, dim=1, descending=True)[:, :K]
    n_ok = (pred_order == target).sum(1)
    top1_ok = (logits.argmax(1) == y)
    qualified = None
    for N in range(K, 0, -1):
        q = top1_ok & (n_ok >= N)
        cnt = np.bincount(y[q].detach().cpu().numpy(), minlength=C)[:C]
        if bool((cnt > 0).all()):
            qualified = q
            break
    if qualified is None:
        qualified = top1_ok
    ref = torch.zeros((C, K), dtype=torch.float32, device=device)
    for c in range(C):
        sel = qualified & (y == c)
        if not bool(sel.any()):
            sel = top1_ok & (y == c)
        if not bool(sel.any()):
            sel = (y == c)
        L = logits[sel].gather(1, canonical[c].unsqueeze(0).expand(int(sel.sum()), -1))
        ref[c] = torch.quantile(L.float(), percentile / 100.0, dim=0)
    return ref


def rankood_id_score(logits: torch.Tensor, canonical: torch.Tensor,
                     ref: torch.Tensor, gamma: float,
                     weights: torch.Tensor) -> torch.Tensor:
    """
    论文 Sec.3.3 的 RankOOD-S（全向量化 GPU 实现）：
      delta_i = gamma^{sum_{j>=i} 1[pi_j != bar_pi_j]}
      u_i     = x_{pi_i} / delta_i - Ref_i^{chat}
      S       = sum_i w_i * log softmax(u)_i
    S 越大越像 ID；返回 S 作为 id_score，ood_score = -S。

    注：原论文的 w_i 由「含 OOD 的验证集」线性回归学习；本任务约束 OOD 只能
    出现在测试集，因此改用固定权重（默认均匀，可用 --rank-weights 指定），
    阈值仍仅由纯 ID 验证集标定。
    """
    K = canonical.shape[1]
    pred = logits.argmax(1)                                     # chat
    perm = canonical[pred]                                      # (N,K) 期望排列
    pred_order = torch.argsort(logits, dim=1, descending=True)[:, :K]
    mismatch = (pred_order != perm).float()                     # (N,K)
    r = torch.flip(torch.cumsum(torch.flip(mismatch, [1]), 1), [1])  # 后缀违规数
    delta = torch.pow(torch.tensor(float(gamma), device=logits.device), r)
    x = logits.gather(1, perm)
    u = x / delta - ref[pred]
    logp = F.log_softmax(u.float(), dim=1)
    return (logp * weights.view(1, K)).sum(1)


# -----------------------------------------------------------------------------
# 训练 / 推理
# -----------------------------------------------------------------------------

def train_model(model: nn.Module, take: Callable[[torch.Tensor], torch.Tensor],
                y_dev: torch.Tensor, n: int, epochs: int, batch_size: int,
                lr: float, device: torch.device, amp: bool, channels_last: bool,
                gen: torch.Generator, alpha: float = 0.0,
                canonical: Optional[torch.Tensor] = None) -> None:
    """alpha>0 时使用论文 Eq.4 的 CE + alpha*ListMLE（RankOOD-T）。"""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = make_grad_scaler(amp, device)
    steps = max(1, epochs * math.ceil(n / batch_size))
    step = 0
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / steps))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            xb = take(idx)
            if channels_last and xb.ndim == 4:
                xb = xb.contiguous(memory_format=torch.channels_last)
            yb = y_dev[idx.to(device)]
            opt.zero_grad(set_to_none=True)
            with amp_autocast(amp, device):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                if alpha > 0.0 and canonical is not None:
                    loss = loss + alpha * listmle_loss(logits.float(), canonical[yb])
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            step += 1


@torch.no_grad()
def collect_logits(model: nn.Module, take: Callable[[torch.Tensor], torch.Tensor],
                   n: int, num_classes: int, batch_size: int, device: torch.device,
                   amp: bool, channels_last: bool, start: int = 0) -> torch.Tensor:
    """start 为该集合在全局 patch 缓存中的起始下标。"""
    out = torch.empty((n, num_classes), dtype=torch.float32, device=device)
    model.eval()
    for s in range(0, n, batch_size):
        idx = torch.arange(start + s, start + min(s + batch_size, n), dtype=torch.long)
        xb = take(idx)
        if channels_last and xb.ndim == 4:
            xb = xb.contiguous(memory_format=torch.channels_last)
        with amp_autocast(amp, device):
            logits = model(xb)
        out[s:s + len(idx)] = logits.float()
    return out


def safe_kappa(y_true: np.ndarray, y_pred: np.ndarray, labels: List[int]) -> float:
    """
    Cohen's Kappa 的稳健封装：极端阈值下（如全判 ID / 全判 OOD）某些 sklearn 版本
    会因共同标签不足发出 UndefinedMetricWarning 并返回 nan，进而污染 5-seed 的
    mean/std。这里统一把 nan / inf / ValueError 记为 0.0。
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            v = float(cohen_kappa_score(y_true, y_pred, labels=labels))
        except ValueError:
            return 0.0
    return v if np.isfinite(v) else 0.0


def open_set_metrics(test_y: np.ndarray, test_is_ood: np.ndarray,
                     y_pred_cls: np.ndarray, accept: np.ndarray,
                     ood_score: np.ndarray, C: int) -> Dict:
    """
    C+1 类开放集评测（本脚本主口径）。

    把所有 OOD 原始类别【合并为一个 unknown 类】，标签编号 C；ID 类仍是 0..C-1。
    于是混淆矩阵是 (C+1)x(C+1)，覆盖【全部测试像素】：

        真实标签 y_true:
            ID 像素  -> 0..C-1
            OOD 像素 -> C                （7/8/9 三合一，不区分来自哪个 OOD 类）
        预测标签 y_pred:
            accept=True  -> argmax(logits)   （判为某个 ID 类）
            accept=False -> C                （拒绝，判为 unknown）

    因为 y_pred 直接由 accept 决定，而 accept = (id_score >= thr)，
    所以 OA / AA / Kappa 都随阈值 thr 变化 —— 这正是 C+1 口径与「闭集 C 类」口径
    的根本区别。同时保留闭集口径（oa_closed / aa_closed / kappa_closed）作为参考。
    """
    is_ood = test_is_ood.astype(bool)
    id_mask, ood_mask = ~is_ood, is_ood
    N = len(accept)

    # ---- C+1 混淆矩阵（主口径）----
    y_true_full = test_y.copy().astype(np.int64)
    y_true_full[ood_mask] = C
    y_pred_full = np.where(accept, y_pred_cls, C).astype(np.int64)
    labels_full = list(range(C + 1))
    cm_full = confusion_matrix(y_true_full, y_pred_full, labels=labels_full)
    oa = float(cm_full.diagonal().sum() / max(cm_full.sum(), 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        recall_full = np.nan_to_num(
            cm_full.diagonal() / cm_full.sum(axis=1), nan=0.0, posinf=0.0)
    aa = float(recall_full.mean())                 # C+1 个类召回率的宏平均（含 unknown）
    kappa = safe_kappa(y_true_full, y_pred_full, labels_full)

    # ---- 闭集 C 类混淆矩阵（参考口径，仅 ID 像素，与 thr 无关）----
    y_true_id, y_pred_id = test_y[id_mask], y_pred_cls[id_mask]
    cm_closed = confusion_matrix(y_true_id, y_pred_id, labels=list(range(C)))
    oa_closed = float(cm_closed.diagonal().sum() / max(cm_closed.sum(), 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        recall_closed = np.nan_to_num(
            cm_closed.diagonal() / cm_closed.sum(axis=1), nan=0.0, posinf=0.0)
    aa_closed = float(recall_closed.mean())
    kappa_closed = safe_kappa(y_true_id, y_pred_id, list(range(C)))

    # ---- C+1 类「分别」的准确率 ----
    # 中文「准确率」有歧义，两种口径都给，避免猜错：
    #   PA / Producer's Accuracy = 每类召回 = cm[c,c] / 行和_c（该类真实样本里判对多少）
    #   UA / User's Accuracy     = 每类精确 = cm[c,c] / 列和_c（被判成该类里真有多少）
    # 用户定义的「ood 正确率」正是 UA 视角，因此主口径 per_class_accuracy 取 UA。
    row_sum = cm_full.sum(axis=1).astype(np.float64)     # C+1 个类各自的真实样本数
    col_sum = cm_full.sum(axis=0).astype(np.float64)     # C+1 个类各自的预测样本数
    diag = cm_full.diagonal().astype(np.float64)
    per_recall = recall_full                             # 复用上面已算好的 PA
    with np.errstate(divide="ignore", invalid="ignore"):
        per_prec = np.nan_to_num(diag / col_sum, nan=0.0, posinf=0.0)
        per_f1 = np.nan_to_num(2 * per_recall * per_prec /
                               (per_recall + per_prec), nan=0.0, posinf=0.0)
    aa_precision = float(per_prec.mean())                # C+1 类精确率宏平均（参考）

    # ---- OOD 正确率（按用户定义：被判为 OOD 的样本里真的是 OOD 的比例）----
    # 判为 OOD == accept=False == 预测为 unknown 类 C。
    #   TP = 真 OOD 且被拒绝；FP = 真 ID 却被误拒
    #   ood_acc = TP / (TP + FP) = cm_full[C,C] / 列和_C = per_prec[C]
    # 即：ood_acc 就是 unknown 类的 UA，与「C+1 类分别算准确率」完全自洽。
    pred_ood = ~accept
    TP = int((pred_ood & ood_mask).sum())
    FP = int((pred_ood & id_mask).sum())
    n_pred_ood = TP + FP
    # 约定：没有任何样本被判为 OOD 时 precision 未定义，记 0.0（不产生 nan，
    # 否则会污染 5-seed 的 mean/std）；可用 n_pred_ood==0 识别这种退化情况。
    ood_acc = float(TP / n_pred_ood) if n_pred_ood > 0 else 0.0
    assert abs(ood_acc - per_prec[C]) < 1e-12, \
        "ood_acc 必须等于 unknown 类的 UA（per_class_precision[C]）"

    # ---- 其余 OOD 二分类指标 ----
    id_recall = float(accept[id_mask].mean()) if id_mask.any() else 0.0
    ood_recall = float(pred_ood[ood_mask].mean()) if ood_mask.any() else 0.0
    fpr95 = float(accept[ood_mask].mean()) if ood_mask.any() else 0.0
    # 旧口径（ID/OOD 二分类 accuracy）保留为参考列，方便与历史结果对账
    ood_binary_acc = float((accept[id_mask].sum() + pred_ood[ood_mask].sum()) / N)
    try:
        auroc = float(roc_auc_score(is_ood.astype(int), ood_score))
    except ValueError:
        auroc = float("nan")

    return {
        "oa": oa, "aa": aa, "kappa": kappa,                       # C+1 主口径（AA 用 PA 宏平均）
        "aa_precision": aa_precision,                             # C+1 类 UA 宏平均（参考）
        "oa_closed": oa_closed, "aa_closed": aa_closed,
        "kappa_closed": kappa_closed,                             # 闭集参考
        "ood_acc": ood_acc,                                       # OOD precision（用户定义）
        "ood_binary_acc": ood_binary_acc,                         # 旧：二分类 accuracy（参考）
        "auroc": auroc, "fpr95": fpr95,
        "id_recall": id_recall, "ood_recall": ood_recall,
        "n_pred_ood": n_pred_ood,                                 # ood_acc 的分母
        "n_true_ood_and_rejected": TP,                            # ood_acc 的分子
        # ---- C+1 个类分别的准确率（长度均为 C+1，最后一项是 unknown 类）----
        "per_class_accuracy": per_prec.tolist(),                  # 主：UA / precision
        "per_class_precision": per_prec.tolist(),                 # 同上，语义更明确的别名
        "per_class_recall": per_recall.tolist(),                  # 补：PA / recall
        "per_class_f1": per_f1.tolist(),
        "per_class_support": row_sum.astype(int).tolist(),        # 每类真实样本数
        "per_class_pred_count": col_sum.astype(int).tolist(),     # 每类被预测为该类数
        "confusion_matrix": cm_full.tolist(),                     # (C+1)x(C+1)，便于自行验算
        "n_test_id": int(id_mask.sum()), "n_test_ood": int(ood_mask.sum()),
        "n_test": N,
    }


def evaluate(model: nn.Module, take: Callable, val_y: np.ndarray,
             test_y: np.ndarray, test_is_ood: np.ndarray,
             slices: Dict[str, Tuple[int, int]], C: int,
             canonical: torch.Tensor, ref: torch.Tensor,
             gamma: float, weights: torch.Tensor, batch_size: int,
             device: torch.device, amp: bool, channels_last: bool) -> Dict[str, float]:
    vs, ve = slices["val"]
    ts, te = slices["test"]
    val_logits = collect_logits(model, take, ve - vs, C, batch_size, device, amp,
                                channels_last, start=vs)
    test_logits = collect_logits(model, take, te - ts, C, batch_size, device, amp,
                                 channels_last, start=ts)

    val_score = rankood_id_score(val_logits, canonical, ref, gamma, weights)
    test_score = rankood_id_score(test_logits, canonical, ref, gamma, weights)
    # 阈值：纯 ID 验证集 5% 分位 => ID TPR=95%（OpenOOD/FPR95 口径），无 OOD 参与
    thr = float(torch.quantile(val_score, 0.05).item())

    accept = (test_score >= thr).cpu().numpy()                 # True = 判为 ID
    y_pred_cls = test_logits.argmax(1).cpu().numpy()
    ood_score = -test_score.cpu().numpy()                     # 越大越像 OOD
    metrics = open_set_metrics(test_y, test_is_ood, y_pred_cls,
                               accept, ood_score, C)
    metrics["threshold"] = thr
    return metrics


# -----------------------------------------------------------------------------
# 单 seed 完整流程
# -----------------------------------------------------------------------------

def run_seed(seed: int, args: argparse.Namespace, img: np.ndarray, gt: np.ndarray,
             device: torch.device) -> Dict[str, float]:
    t0 = time.time()
    seed_all(seed, deterministic=not args.cudnn_benchmark)

    # ---- 1) 划分：train/val 按每类个数，test = 全部非背景剩余样本；OOD 只在 test ----
    train, val, test, C, counts = build_splits(
        gt, args.ood_classes, seed, args.train_per_class, args.val_per_class)
    K = args.rank_k if args.rank_k > 0 else C
    K = min(K, C)
    tr_c, tr_y, tr_o = train
    va_c, va_y, _ = val
    te_c, te_y, te_o = test
    all_coords = np.concatenate([tr_c, va_c, te_c], axis=0)
    slices = {
        "train": (0, len(tr_c)),
        "val": (len(tr_c), len(tr_c) + len(va_c)),
        "test": (len(tr_c) + len(va_c), len(all_coords)),
    }
    n_labeled = int((gt > 0).sum())
    print("[seed %d] C=%d K=%d | 标注像素=%d(背景=%d) | train=%d val=%d "
          "test=%d(ID=%d OOD=%d) | 校验 %d+%d+%d=%d"
          % (seed, C, K, n_labeled, int(gt.size - n_labeled),
             len(tr_c), len(va_c), len(te_c),
             int((te_o == 0).sum()), int((te_o == 1).sum()),
             len(tr_c), len(va_c), len(te_c), n_labeled))
    for c in sorted(counts):
        ntr, nva, nte = counts[c]
        tag = "OOD" if c in args.ood_classes else "ID "
        print("         %s class %d: train=%d val=%d test=%d" % (tag, c, ntr, nva, nte))

    # ---- 2) PCA(64) + 标准化：拟合只用 ID 训练像素 ----
    img_pca, _ = pca_preprocess(img, tr_c, args.pca_dim)
    C_in = img_pca.shape[2]

    # ---- 3) 13x13 patch 源（全量测试自动选择 GPU 缓存 / GPU 即时生成） ----
    take, patch_mode, cache_bytes = build_patch_source(
        img_pca, all_coords, args.patch_size, args.patch_mode,
        args.patch_device, device, args.patch_chunk_rows)
    print("[seed %d] patch 模式=%s 占用=%.2f MB"
          % (seed, patch_mode, cache_bytes / 2**20))

    y_dev = torch.as_tensor(
        np.concatenate([tr_y, va_y, te_y], axis=0), dtype=torch.long, device=device)
    gen = torch.Generator().manual_seed(seed + 10000)
    channels_last = bool(args.channels_last and device.type == "cuda")
    # 注意：kw 里不要放 take。下面的 collect_logits / evaluate 都用位置参数传 take，
    # 若 kw 再含 take 会触发 "got multiple values for argument 'take'"。
    kw = dict(batch_size=args.batch_size, device=device,
              amp=bool(args.amp and device.type == "cuda"),
              channels_last=channels_last)

    # ---- 4) 初始 CE 分类器（仅 ID） ----
    model = HSINet(C_in, C, args.width).to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    train_model(model, take, y_dev=y_dev, n=len(tr_c), epochs=args.epochs_ce,
                lr=args.lr, gen=gen, **kw)

    # ---- 5) RPM -> ILP/Hungarian canonical ranking（固定排列） ----
    with torch.no_grad():
        tr_logits = collect_logits(model, take, len(tr_c), C, **kw)
    canonical = compute_canonical(tr_logits, y_dev[:len(tr_c)], C, K)

    # ---- 6) RankOOD-T：CE + alpha*ListMLE 再训练 ----
    train_model(model, take, y_dev=y_dev, n=len(tr_c), epochs=args.epochs_rank,
                lr=args.lr * args.rank_lr_scale, gen=gen,
                alpha=args.alpha, canonical=canonical, **kw)

    # ---- 7) Ref profile（仅 ID 训练样本） ----
    with torch.no_grad():
        tr_logits2 = collect_logits(model, take, len(tr_c), C, **kw)
    ref = compute_ref_profiles(tr_logits2, y_dev[:len(tr_c)], canonical, C, K,
                               args.ref_percentile)

    # ---- 8) 固定权重 w（无验证 OOD，禁用原论文的线性回归） ----
    if args.rank_weights:
        w = np.asarray(args.rank_weights, dtype=np.float64)[:K]
        if len(w) < K:
            w = np.pad(w, (0, K - len(w)), mode="edge")
    else:
        w = np.ones(K, dtype=np.float64)
    weights = torch.as_tensor(w / w.sum(), dtype=torch.float32, device=device)

    # ---- 9) 评估 ----
    metrics = evaluate(model, take, va_y, te_y, te_o, slices, C,
                       canonical, ref, args.gamma, weights, **kw)
    metrics.update({"seed": seed, "C": C, "K": K, "patch_mode": patch_mode,
                    "pca_dim": C_in, "patch": args.patch_size,
                    "device": str(device), "time_sec": round(time.time() - t0, 2)})
    print("[seed %d] C+1类 OA=%.4f AA=%.4f Kappa=%.4f (闭集OA=%.4f) | "
          "OOD_Acc(P)=%.4f [%d/%d] OOD_Recall=%.4f AUROC=%.4f | thr=%.4f | %.1fs"
          % (seed, metrics["oa"], metrics["aa"], metrics["kappa"],
             metrics["oa_closed"], metrics["ood_acc"],
             metrics["n_true_ood_and_rejected"], metrics["n_pred_ood"],
             metrics["ood_recall"], metrics["auroc"],
             metrics["threshold"], metrics["time_sec"]))
    if not getattr(args, "no_print_cm", False):
        names = display_names(C, getattr(args, "class_names", None))
        print("\n---- [seed %d] 混淆矩阵与逐类精度 ----" % seed)
        print(format_cm(metrics["confusion_matrix"], names))
        print()
        print(format_per_class_table(metrics, names))
        print("---- [seed %d] 结束 ----\n" % seed)

    del model, take, canonical, ref, weights, y_dev
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


# -----------------------------------------------------------------------------
# 逐类精度 / 混淆矩阵：显示与落盘
# -----------------------------------------------------------------------------

def display_names(C: int, class_names: Optional[Sequence[str]]) -> List[str]:
    """仅用于打印与 CSV 表头，不参与任何计算。长度必须为 C+1，最后一项是 unknown。"""
    if class_names and len(class_names) == C + 1:
        return [str(x) for x in class_names]
    return ["ID_%d" % (i + 1) for i in range(C)] + ["UNKNOWN"]


def per_class_field_names(C: int) -> List[str]:
    """把逐类数组展开成 CSV 标量列名，让 5-seed 汇总自动算出 mean/std/min/max/range。"""
    return ["%s_c%d" % (p, i) for p in ("pa", "ua", "f1")
            for i in range(C + 1)]


def expand_per_class_fields(rows: List[Dict], C: int) -> List[str]:
    for r in rows:
        pa = r["per_class_recall"]
        ua = r["per_class_accuracy"]
        f1 = r["per_class_f1"]
        assert len(pa) == len(ua) == len(f1) == C + 1, \
            "逐类数组长度必须等于 C+1=%d" % (C + 1)
        for i in range(C + 1):
            r["pa_c%d" % i] = float(pa[i])
            r["ua_c%d" % i] = float(ua[i])
            r["f1_c%d" % i] = float(f1[i])
    return per_class_field_names(C)


def format_cm(cm, names: List[str]) -> str:
    """带行列名的 (C+1)x(C+1) 混淆矩阵，附行和/列和（即 PA/UA 的分母）。"""
    a = np.asarray(cm, dtype=np.int64)
    row_sum, col_sum = a.sum(1), a.sum(0)
    head = "%-14s" % "true\\pred" + "".join("%11s" % n[:11] for n in names) \
           + "%12s" % "row_sum(PA)"
    sep = "-" * len(head)
    lines = ["混淆矩阵 (C+1=%d，行=真实，列=预测)" % len(names), head, sep]
    for i, n in enumerate(names):
        lines.append("%-14s%s%12d" % (n[:14],
                     "".join("%11d" % int(v) for v in a[i]), row_sum[i]))
    lines.append(sep)
    lines.append("%-14s%s%12d" % ("col_sum(UA)",
                 "".join("%11d" % int(v) for v in col_sum), int(a.sum())))
    return "\n".join(lines)


def format_per_class_table(m: Dict, names: List[str]) -> str:
    """C+1 个类分别的精度：PA(召回) / UA(精确) / F1 / 两类分母。"""
    lines = [
        "%-14s %12s %12s %12s %12s %12s"
        % ("class", "PA/recall", "UA/precision", "F1", "support", "pred_count"),
        "-" * 78,
    ]
    for i, n in enumerate(names):
        lines.append("%-14s %12.4f %12.4f %12.4f %12d %12d"
                     % (n[:14], m["per_class_recall"][i],
                        m["per_class_accuracy"][i], m["per_class_f1"][i],
                        m["per_class_support"][i], m["per_class_pred_count"][i]))
    lines.append("-" * 78)
    lines.append("%-14s %12.4f %12.4f %12.4f"
                 % ("AA(macro)", m["aa"], m["aa_precision"],
                    float(np.mean(m["per_class_f1"]))))
    return "\n".join(lines)


def write_cm_csv(path: Path, cm, names: List[str], title: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([title])
        w.writerow(["true\\pred"] + names + ["row_sum"])
        a = np.asarray(cm, dtype=np.int64)
        for i, n in enumerate(names):
            w.writerow([n] + [int(v) for v in a[i]] + [int(a[i].sum())])
        w.writerow(["col_sum"] + [int(v) for v in a.sum(0)] + [int(a.sum())])


def write_per_class_csv(path: Path, rows: List[Dict], stats: Dict,
                        names: List[str]) -> None:
    """长表：每 seed × 每类一行；末尾附 5-seed 的 mean/std/min/max/range。"""
    fields = ["seed", "class_id", "class_name", "pa_recall",
              "ua_precision", "f1", "support", "pred_count"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            for i, n in enumerate(names):
                w.writerow({
                    "seed": r["seed"], "class_id": i, "class_name": n,
                    "pa_recall": round(float(r["per_class_recall"][i]), 6),
                    "ua_precision": round(float(r["per_class_accuracy"][i]), 6),
                    "f1": round(float(r["per_class_f1"][i]), 6),
                    "support": int(r["per_class_support"][i]),
                    "pred_count": int(r["per_class_pred_count"][i]),
                })
        for tag in ("mean", "std", "min", "max", "range"):
            for i, n in enumerate(names):
                w.writerow({
                    "seed": tag, "class_id": i, "class_name": n,
                    "pa_recall": round(stats["pa_c%d" % i][tag], 6),
                    "ua_precision": round(stats["ua_c%d" % i][tag], 6),
                    "f1": round(stats["f1_c%d" % i][tag], 6),
                    "support": "", "pred_count": "",
                })


# -----------------------------------------------------------------------------
# 汇总 / 落盘
# -----------------------------------------------------------------------------

# oa/aa/kappa = C+1 类开放集主口径（含 unknown 类，随阈值变化）
# ood_acc     = OOD precision = 被判为 OOD 的样本中真 OOD 的比例（用户定义）
# ood_binary_acc = 旧 ID/OOD 二分类 accuracy（参考，便于与历史结果对账）
# oa_closed/aa_closed/kappa_closed = 闭集 C 类参考口径（与阈值无关）
NUMERIC_KEYS = ["oa", "aa", "kappa", "aa_precision",
                "oa_closed", "aa_closed", "kappa_closed",
                "ood_acc", "ood_binary_acc", "auroc", "fpr95",
                "id_recall", "ood_recall", "threshold", "time_sec"]


def summarize(rows: List[Dict],
              keys: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, float]]:
    out = {}
    for k in (keys if keys is not None else NUMERIC_KEYS):
        v = np.asarray([r[k] for r in rows], dtype=np.float64)
        out[k] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()),
            "max": float(v.max()),
            "range": float(v.max() - v.min()),
        }
    return out


def save_results(rows: List[Dict], stats: Dict, out_dir: str,
                 args: argparse.Namespace, extra_keys: Sequence[str],
                 names: List[str]):
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    # ---- 1) 主结果 CSV：标量 + 展开后的逐类精度列（含 5-seed 汇总行）----
    csv_path = root / "rankood_hsi_results.csv"
    stat_keys = list(NUMERIC_KEYS) + list(extra_keys)
    fields = ["seed"] + stat_keys + [
        "n_pred_ood", "n_true_ood_and_rejected",
        "n_test_id", "n_test_ood", "n_test",
        "C", "K", "pca_dim", "patch", "patch_mode", "device"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
        for tag, pick in [("mean", "mean"), ("std", "std"), ("min", "min"),
                          ("max", "max"), ("range", "range")]:
            line = {"seed": tag}
            for k in stat_keys:
                line[k] = round(stats[k][pick], 6)
            writer.writerow(line)

    # ---- 2) 逐类精度长表：每 seed × 每类一行 + 5-seed mean/std ----
    per_class_path = root / "rankood_hsi_per_class.csv"
    write_per_class_csv(per_class_path, rows, stats, names)

    # ---- 3) 混淆矩阵：每 seed 一个带行列名的 CSV + 5-seed 平均矩阵 ----
    cm_dir = root / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    cms = []
    for r in rows:
        cm = np.asarray(r["confusion_matrix"], dtype=np.float64)
        cms.append(cm)
        write_cm_csv(cm_dir / ("cm_seed%s.csv" % r["seed"]),
                     cm.astype(np.int64), names,
                     "seed=%s thr=%.6f" % (r["seed"], r["threshold"]))
    cm_mean = np.mean(np.stack(cms, axis=0), axis=0)
    write_cm_csv(cm_dir / "cm_mean.csv", np.rint(cm_mean).astype(np.int64),
                 names, "5-seed 平均混淆矩阵（四舍五入到整数）")

    # ---- 4) JSON 全量（含每个 seed 的完整矩阵与逐类数组）----
    json_path = root / "rankood_hsi_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"config": {k: v for k, v in vars(args).items()
                              if isinstance(v, (int, float, str, bool, list, tuple))},
                   "class_names": names,
                   "per_seed": rows, "summary": stats,
                   "cm_mean": cm_mean.tolist()}, f,
                  ensure_ascii=False, indent=2, default=str)
    return csv_path, per_class_path, cm_dir, json_path


def print_summary_table(stats: Dict, n: int, names: List[str]) -> None:
    print("\n================ %d 个随机种子汇总 ================" % n)
    print("%-14s %10s %10s %10s %10s" % ("metric", "mean", "std", "min", "max-min"))
    print("-" * 58)
    for k in NUMERIC_KEYS:
        s = stats[k]
        print("%-14s %10.4f %10.4f %10.4f %10.4f"
              % (k, s["mean"], s["std"], s["min"], s["range"]))
    print("=" * 58)

    # 逐类精度：5-seed mean ± std（按 pa/ua/f1 三组各一张紧凑表）
    if "pa_c0" not in stats:
        print("\n（未提供逐类汇总列；主流程会自动展开）")
        return
    print("\n---- C+1 类逐类精度（%d 个 seed 的 mean ± std）----" % n)
    print("%-14s %18s %18s %18s"
          % ("class", "PA/recall", "UA/precision", "F1"))
    print("-" * 72)
    for i, name in enumerate(names):
        vals = []
        for p in ("pa", "ua", "f1"):
            s = stats["%s_c%d" % (p, i)]
            vals.append("%.4f ± %.4f" % (s["mean"], s["std"]))
        print("%-14s %18s %18s %18s" % (name[:14], vals[0], vals[1], vals[2]))
    print("-" * 72)
    print("逐列明细见 rankood_hsi_per_class.csv / rankood_hsi_results.csv")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="RankOOD-HSI：WHU-Hi-LongKou 高光谱 OOD 分类（Python 3.9 / CUDA）")
    # p.add_argument("--data-dir", default="/data/why/project/imgs/WHU-Hi-LongKou")
    # p.add_argument("--img-name", default="WHU_Hi_LongKou.mat")
    # p.add_argument("--gt-name", default="WHU_Hi_LongKou_gt.mat")
    # p.add_argument("--smoke-test", action="store_true")
    # p.add_argument("--ood-classes", type=int, nargs="+", default=[3, 5, 8, 9])
    p.add_argument("--data-dir", default="/data/why/project/imgs/WHU_Hi_HanChuan")
    p.add_argument("--img-name", default="WHU_Hi_HanChuan.mat")
    p.add_argument("--gt-name", default="WHU_Hi_HanChuan_gt.mat")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--ood-classes", type=int, nargs="+", default=[10, 11, 12, 14, 15])
    p.add_argument("--train-per-class", type=int, default=50,
                   help="每个 ID 类的训练像素个数（按个数指定）")
    p.add_argument("--val-per-class", type=int, default=50,
                   help="每个 ID 类的验证像素个数（按个数指定）")
    # 测试集固定为「全部非背景像素 - train - val」，不做任何截断/采样
    p.add_argument("--pca-dim", type=int, default=64)
    p.add_argument("--patch-size", type=int, default=13)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs-ce", type=int, default=200, help="初始 CE 分类器轮数")
    p.add_argument("--epochs-rank", type=int, default=100, help="RankOOD-T 轮数")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--rank-lr-scale", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=0.8, help="论文 Eq.4 的 ListMLE 权重")
    p.add_argument("--rank-k", type=int, default=0, help="0=使用全部 C 个 rank")
    p.add_argument("--gamma", type=float, default=1.5, help="论文 Eq.5 的 margin penalty 底数")
    p.add_argument("--ref-percentile", type=float, default=95.0)
    p.add_argument("--rank-weights", type=float, nargs="+", default=None,
                   help="RankOOD-S 的固定权重（默认均匀）；因无验证 OOD，不用论文线性回归")
    p.add_argument("--class-names", type=str, nargs="+", default=None,
                   help="C+1 个类的显示名（仅用于打印/CSV 表头，不参与计算），"
                        "最后一项为 unknown；例：玉米 棉花 芝麻 水稻 西瓜 大豆 unknown")
    p.add_argument("--no-print-cm", action="store_true",
                   help="关闭每个 seed 的混淆矩阵与逐类精度打印（文件仍会输出）")
    p.add_argument("--width", type=int, default=64, help="CNN 基础通道数")
    p.add_argument("--patch-mode", choices=["auto", "cache", "onthefly"], default="auto",
                   help="auto=按显存在『全量 GPU 缓存』与『整图常驻 + 逐批 GPU 即时生成』间自动选择；"
                        "全量测试集约 20 万 patch，缓存需 ~8.6 GB，通常自动选 onthefly")
    p.add_argument("--patch-device", choices=["auto", "gpu", "cpu"], default="auto",
                   help="仅 cache 模式生效：patch 缓存放 GPU 还是 CPU pinned")
    p.add_argument("--patch-chunk-rows", type=int, default=32,
                   help="仅 cache 模式生效：GPU F.unfold 分块行数")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--channels-last", action="store_true", default=True)
    p.add_argument("--no-channels-last", dest="channels_last", action="store_false")
    p.add_argument("--cudnn-benchmark", action="store_true",
                   help="关闭确定性以换速度（会引入额外随机性）")
    p.add_argument("--out-dir", default="./rankood_hsi_out")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke_test:
        # 合成数据 + 极短训练，保证在 CPU 上也能快速验证全流程
        img, gt = make_synthetic()
        if args.seeds == [0, 1, 2, 3, 4]:
            args.seeds = [0, 1]
        args.epochs_ce = 2
        args.epochs_rank = 2
        args.train_per_class = 20
        args.val_per_class = 10
        args.batch_size = 64
        args.patch_chunk_rows = 16
        args.patch_device = "cpu"
        args.patch_mode = "onthefly"
        print("[smoke-test] 合成数据 64x64x270，2 个 seed，2+2 epoch，"
              "test = 全部非背景剩余像素")
    else:
        img, gt = load_longkou(args.data_dir, args.img_name, args.gt_name)

    if args.device == "cuda":
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA 但 torch.cuda.is_available()=False")
    print("[info] python=%s torch=%s device=%s amp=%s seeds=%s"
          % (sys.version.split()[0], torch.__version__, device, args.amp, args.seeds))
    print("[info] 划分口径：train/val 每 ID 类 %d/%d 个；"
          "test = 全部非背景像素(gt>0) - train - val（OOD 类全部像素进 test，不采样、不截断）"
          % (args.train_per_class, args.val_per_class))

    rows = []
    for seed in args.seeds:
        rows.append(run_seed(seed, args, img, gt, device))

    C = int(rows[0]["C"])
    supplied = getattr(args, "class_names", None)
    if supplied and len(supplied) != C + 1:
        raise ValueError("--class-names 需要 %d 个名字（%d 个 ID + 1 个 unknown），"
                         "实际给了 %d 个" % (C + 1, C, len(supplied)))
    names = display_names(C, supplied)
    # 把逐类数组展开成标量列，5-seed 的 mean/std/min/max/range 自动覆盖到每一类
    extra_keys = expand_per_class_fields(rows, C)
    stats = summarize(rows, list(NUMERIC_KEYS) + extra_keys)
    print_summary_table(stats, len(rows), names)
    csv_path, per_class_path, cm_dir, json_path = save_results(
        rows, stats, args.out_dir, args, extra_keys, names)
    print("\n[done] 结果已保存：")
    print("  %s                 主结果（含逐类精度列 + 5-seed 汇总行）" % csv_path)
    print("  %s          逐类精度长表（每 seed × 每类 + mean/std）" % per_class_path)
    print("  %s/          每 seed 混淆矩阵 CSV + cm_mean.csv" % cm_dir)
    print("  %s             全量 JSON（含完整矩阵与逐类数组）" % json_path)
    print("[info] 类名：%s" % " / ".join(names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
