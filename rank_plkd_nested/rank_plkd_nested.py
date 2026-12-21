#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PL-KD-HSI：教师-学生 PL 蒸馏 + 中间层嵌套 PL-KD + 类原型 OOD 打分。

【相对 rankood_hsi.py 改了什么】
  训练（第 4/5/6 步）：
    - 冻结「没被改过的 CE 模型」当教师
    - 教师对每个训练样本单独输出一行「非目标类 softmax 概率」(真类置 0 后重归一化)
    - 学生 = 同 backbone + 逐层投影头；CE(保 top-1) + α·soft-PL 蒸馏
    - soft-PL：按教师概率降序取 K 个非目标类作实例级列表骨架，
      温度平滑后的 suffix 链式 CE（ListMLE 的软化 + 实例化版本）
    - 浅/中/深层各自维护类平衡 EMA 原型，复用同一教师条件 PL 分布蒸馏尾部排序
  打分（第 7/8/9 步）：
    - 不再算 canonical ranking / Ref / δ / γ / 固定权重 w
    - 可用学生自身 logits，或多层 ID 原型余弦相似度 / 校准后的余弦+LogitGap
    - 阈值只由纯 ID 验证集标定（默认保留 95% ID）
    - `--score-type rankood` 作为对照：基于学生 logits 现场算 canonical/ref

硬约束（沿用）：
  1. 只有测试集可以出现 OOD 样本：训练 / 验证 / PCA / 标准化 / 阈值标定
     全部只使用 ID 类别像素，OOD 类别像素仅在构造测试集时被采样。
  2. 充分利用 CUDA：整幅 PCA 图像常驻显存，13x13 patch 用 F.unfold 在 GPU 上
     分块并行提取；教师答案 (n_train,C) 常驻 GPU，训练用 index_select 零拷贝取批；
     AMP 混合精度 + channels_last + cuDNN 并行。
  3. Python 3.9 兼容语法。
  4. 默认 5 个随机种子一次命令批量跑完，输出每个 seed、均值、标准差、极差。
  5. 指标：ID 分类 OA / AA / Kappa；OOD 检测 ood_acc / AUROC / FPR95 / 召回率。
  6. 默认读取 WHU-Hi-LongKou（550x400x270，9 类）。
  7. PCA 降到 64 维，patch 大小 13x13。

用法：
  python rank_plkd_nested/rank_plkd_nested.py --data-dir ./datasets/WHU-Hi-LongKou
  python rank_plkd_nested/rank_plkd_nested.py --smoke-test
  python rank_plkd_nested/rank_plkd_nested.py --score-type feature_logitgap
  python rank_plkd_nested/rank_plkd_nested.py --score-type rankood
  python rank_plkd_nested/rank_plkd_nested.py --epochs-ce 200 --epochs-rank 100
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def amp_autocast(enabled: bool, device: torch.device):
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


# -----------------------------------------------------------------------------
# 数据加载与划分（与 rankood_hsi.py 完全一致）
# -----------------------------------------------------------------------------

def _mat_pick(mat: Dict, ndim: int, prefer: Sequence[str]) -> np.ndarray:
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
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((h, w))
    blocks = (yy // 8) * 8 + (xx // 8)
    gt = (blocks % num_classes + 1).astype(np.int64)
    centers = rng.normal(0.0, 1.0, (num_classes + 1, bands)).astype(np.float32)
    img = centers[gt] + 0.25 * rng.standard_normal((h, w, bands)).astype(np.float32)
    return np.ascontiguousarray(img, dtype=np.float32), gt


def build_splits(gt: np.ndarray, ood_classes: Sequence[int], seed: int,
                 train_per_class: int, val_per_class: int):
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
        rng.shuffle(coords)
        te_c.append(coords)
        te_y += [-1] * len(coords)
        te_o += [1] * len(coords)
        counts[c] = (0, 0, len(coords))

    def pack(cl, yl, ol):
        return (np.concatenate(cl, axis=0).astype(np.int64),
                np.asarray(yl, dtype=np.int64),
                np.asarray(ol, dtype=np.int64))

    train, val, test = pack(tr_c, tr_y, tr_o), pack(va_c, va_y, va_o), pack(te_c, te_y, te_o)

    n_labeled = int((gt > 0).sum())
    n_expected_test = n_labeled - len(train[0]) - len(val[0])
    assert len(test[0]) == n_expected_test, \
        "测试集未覆盖全部剩余样本：%d != %d" % (len(test[0]), n_expected_test)
    assert np.all(train[2] == 0) and np.all(val[2] == 0), "训练/验证集绝不能含 OOD 样本"
    assert int(test[2].sum()) > 0, "测试集必须含 OOD 样本"
    n_ood_pixels = int(np.isin(gt, list(ood_set)).sum())
    assert int(test[2].sum()) == n_ood_pixels, "OOD 像素必须全部且仅出现在测试集"
    width = gt.shape[1]
    enc = lambda a: a[0][:, 0].astype(np.int64) * width + a[0][:, 1]
    e_tr, e_va, e_te = enc(train), enc(val), enc(test)
    assert len(np.intersect1d(e_tr, e_va)) == 0 and \
           len(np.intersect1d(e_tr, e_te)) == 0 and \
           len(np.intersect1d(e_va, e_te)) == 0, "train / val / test 出现重叠像素"
    return train, val, test, C, counts


def pca_preprocess(img: np.ndarray, train_coords: np.ndarray, pca_dim: int):
    ty, tx = train_coords[:, 0], train_coords[:, 1]
    tr = img[ty, tx].astype(np.float32)
    mean = tr.mean(axis=0)
    std = tr.std(axis=0) + 1e-6
    flat = np.ascontiguousarray((img.reshape(-1, img.shape[-1]) - mean) / std)
    pca = PCA(n_components=min(pca_dim, img.shape[-1]), svd_solver="full")
    pca.fit((tr - mean) / std)
    out = pca.transform(flat).astype(np.float32)
    out = out.reshape(img.shape[0], img.shape[1], -1)
    return np.ascontiguousarray(out), pca


# -----------------------------------------------------------------------------
# Patch 提取（与 rankood_hsi.py 完全一致）
# -----------------------------------------------------------------------------

def extract_patches_gpu(img_chw: torch.Tensor, coords: np.ndarray, patch: int,
                        chunk_rows: int) -> torch.Tensor:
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
        cols = F.unfold(sub, kernel_size=patch)
        flat = ((ys[idx] - rs) * W + xs[idx]).long()
        pf = cols[0, :, flat].transpose(0, 1).contiguous()
        out[idx] = pf.reshape(-1, C, patch, patch)
    return out


def extract_patches_cpu(img_chw: np.ndarray, coords: np.ndarray, patch: int) -> np.ndarray:
    p = patch // 2
    padded = np.pad(img_chw, ((0, 0), (p, p), (p, p)), mode="reflect")
    sw = np.lib.stride_tricks.sliding_window_view(padded, (patch, patch), axis=(1, 2))
    patches = sw[:, coords[:, 0], coords[:, 1], :, :]
    return np.ascontiguousarray(np.transpose(patches, (1, 0, 2, 3)))


def build_patch_cache(img_pca, all_coords, patch, patch_device, device, chunk_rows):
    H, W, C = img_pca.shape
    N = len(all_coords)
    bytes_needed = N * C * patch * patch * 4
    use_gpu = False
    if device.type == "cuda":
        if patch_device == "gpu":
            use_gpu = True
        elif patch_device == "cpu":
            use_gpu = False
        else:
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
        def take(idx_cpu):
            return cache.index_select(0, idx_cpu.to(device, non_blocking=True))
        return take, "gpu", bytes_needed

    cache_cpu = torch.from_numpy(extract_patches_cpu(
        np.transpose(img_pca, (2, 0, 1)).copy(), all_coords, patch))
    if device.type == "cuda":
        cache_cpu = cache_cpu.pin_memory()
    def take(idx_cpu):
        return cache_cpu[idx_cpu].to(device, non_blocking=True)
    return take, "cpu_pinned", 0


class OnTheFlyPatches:
    def __init__(self, img_chw, all_coords, patch, device):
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

    def take(self, idx_cpu):
        P = self.patch
        if self.cuda:
            idx = idx_cpu.to(self.device, non_blocking=True)
            ys, xs = self.coords[idx, 0], self.coords[idx, 1]
            B = int(ys.numel())
            gy = (ys[:, None, None] + self.off[None, :, None]).expand(B, P, P)
            gx = (xs[:, None, None] + self.off[None, None, :]).expand(B, P, P)
            C = self.padded.shape[0]
            flat = self.padded[:, gy.reshape(-1), gx.reshape(-1)]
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


def build_patch_source(img_pca, all_coords, patch, patch_mode, patch_device,
                       device, chunk_rows):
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
            mode = "onthefly"
        elif (bytes_full + chunk_bytes) < 0.5 * free:
            mode = "cache"
        else:
            mode = "onthefly"
    else:
        mode = patch_mode

    if mode == "onthefly":
        src = OnTheFlyPatches(img_chw, all_coords, patch, device)
        bytes_used = (C * (H + patch - 1) * (W + patch - 1) * 4 + N * 2 * 8)
        print("[info] 全量测试集 N=%d，全量缓存需 %.2f GB；采用 %s 即时生成，"
              "整图常驻显存 %.2f MB"
              % (N, bytes_full / 2**30,
                 "GPU" if device.type == "cuda" else "CPU", bytes_used / 2**20))
        return src.take, ("onthefly_gpu" if device.type == "cuda" else "onthefly_cpu"), bytes_used

    take, loc, b = build_patch_cache(img_pca, all_coords, patch, patch_device,
                                    device, chunk_rows)
    return take, "cache_" + loc, b


# -----------------------------------------------------------------------------
# 模型
# -----------------------------------------------------------------------------

class SafeBatchNorm1d(nn.BatchNorm1d):
    """Keep projected features usable when the final training batch has size one."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.shape[0] == 1:
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias,
                False, self.momentum, self.eps)
        return super().forward(x)


class HSINet(nn.Module):
    FEATURE_CHANNELS = ("shallow", "middle", "deep")

    def __init__(self, in_ch: int = 64, num_classes: int = 6, width: int = 64,
                 feature_layers: Sequence[str] = (), feature_dim: int = 128):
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
        channels = {"shallow": width, "middle": width * 2, "deep": width * 2}
        unknown = set(feature_layers) - set(channels)
        if unknown:
            raise ValueError("未知 feature layer: %s" % sorted(unknown))
        self.feature_layers = tuple(
            name for name in self.FEATURE_CHANNELS if name in feature_layers)
        self.feature_heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(channels[name] * 2, feature_dim),
                SafeBatchNorm1d(feature_dim),
            )
            for name in self.feature_layers
        })

    @staticmethod
    def _pool_feature(x: torch.Tensor) -> torch.Tensor:
        center = x[:, :, x.shape[2] // 2, x.shape[3] // 2]
        average = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return torch.cat((center, average), dim=1)

    def forward_with_features(self, x: torch.Tensor):
        shallow = self.features[:3](x)
        middle = self.features[3:6](shallow)
        deep = self.features[6:9](middle)
        logits = self.fc(self.features[9](deep).flatten(1))
        projected = {}
        for name, activation in (
            ("shallow", shallow), ("middle", middle), ("deep", deep)
        ):
            if name in self.feature_heads:
                z = self.feature_heads[name](self._pool_feature(activation))
                projected[name] = F.normalize(z.float(), p=2, dim=1)
        return logits, projected

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class EMAPrototypeBank(nn.Module):
    """Non-trainable, class-balanced EMA prototypes, one bank per feature layer."""

    def __init__(self, layers: Sequence[str], num_classes: int, feature_dim: int,
                 momentum: float):
        super().__init__()
        self.layers = tuple(layers)
        self.momentum = float(momentum)
        self.register_buffer(
            "prototypes", torch.zeros(len(self.layers), num_classes, feature_dim))
        self.register_buffer(
            "initialized", torch.zeros(len(self.layers), num_classes, dtype=torch.bool))

    @torch.no_grad()
    def update(self, features: Dict[str, torch.Tensor], labels: torch.Tensor) -> None:
        for layer_idx, name in enumerate(self.layers):
            z = features[name].detach().float()
            for class_id in labels.unique():
                class_id_int = int(class_id.item())
                mean = F.normalize(z[labels == class_id].mean(0), p=2, dim=0)
                if self.initialized[layer_idx, class_id_int]:
                    updated = (self.momentum * self.prototypes[layer_idx, class_id_int]
                               + (1.0 - self.momentum) * mean)
                    self.prototypes[layer_idx, class_id_int] = F.normalize(
                        updated, p=2, dim=0)
                else:
                    self.prototypes[layer_idx, class_id_int] = mean
                    self.initialized[layer_idx, class_id_int] = True


# -----------------------------------------------------------------------------
# PL-KD：实例级软序（教师逐样本回答 + 学生软 PL 蒸馏）
# -----------------------------------------------------------------------------

@torch.no_grad()
def build_teacher_targets(teacher: nn.Module, take: Callable,
                          y_train: torch.Tensor, n_train: int, C: int,
                          batch_size: int, device: torch.device, amp: bool,
                          channels_last: bool) -> torch.Tensor:
    """
    教师逐样本回答一次，答案常驻 device，训练时按 index_select 取批。
    返回 teacher_prob (n_train, C)：softmax 把真类置 0 后重归一化到 1，
    即「这个具体样本，除了真类还觉得有点像谁」。
    只在 ID 训练像素上问教师：val/test（含 OOD）不再需要教师答案。
    """
    teacher.eval()
    prob = torch.empty((n_train, C), dtype=torch.float32, device=device)
    for st in range(0, n_train, batch_size):
        idx = torch.arange(st, min(st + batch_size, n_train), dtype=torch.long)
        xb = take(idx)
        if channels_last and xb.ndim == 4:
            xb = xb.contiguous(memory_format=torch.channels_last)
        with amp_autocast(amp, device):
            lg = teacher(xb).float()
        p = F.softmax(lg, dim=1)
        yb = y_train[idx.to(device)]
        assert bool((yb >= 0).all()), "教师答案只在 ID 训练像素上生成"
        p = p.scatter(1, yb[:, None], 0.0)
        p = p / (p.sum(1, keepdim=True) + 1e-8)
        prob[st:st + len(idx)] = p
    return prob


def plkd_loss(student_logits: torch.Tensor, teacher_prob: torch.Tensor,
              kd_temp: float, K: int, eps: float = 1e-8) -> torch.Tensor:
    """
    实例级软 Plackett-Luce 蒸馏。

    teacher_prob 每行是该样本自己的非目标类概率。按它降序取 K 个非目标类作
    列表骨架，然后做 PL 链式分解（第 k 步只看 suffix 里剩下的类）：
        q_k = softmax( log(teacher_p + eps) / T )
        p_k = softmax( student_logits / T )
        L   = (1/K) * Σ_k CE(q_k, p_k) * T^2
    "软"：带数值的 q_k，不是 one-hot；T 越大越只保相对次序。
    "实例级"：列表骨架每行不同，不共用类级 πᶜ。
    "列表式"：suffix 链式 PL 似然（ListMLE 的软化版本）。
    """
    C = student_logits.shape[1]
    K = min(int(K), C - 1)
    if K < 2:
        return student_logits.new_zeros(())
    perm, q_suffix = conditional_pl_targets(teacher_prob, kd_temp, K, eps)
    return conditional_pl_kd_loss(student_logits, perm, q_suffix, kd_temp)


def conditional_pl_targets(teacher_prob: torch.Tensor, kd_temp: float, K: int,
                           eps: float = 1e-8):
    """Return one teacher ranking and its normalized remaining-class targets."""
    C = teacher_prob.shape[1]
    K = min(int(K), C - 1)
    if K < 1:
        return torch.empty((len(teacher_prob), 0), dtype=torch.long,
                           device=teacher_prob.device), []
    tp = teacher_prob.float().clamp_min(0.0)
    perm = tp.argsort(dim=1, descending=True)[:, :K]
    sorted_prob = tp.gather(1, perm)
    log_prob = torch.log(sorted_prob + eps)
    q_suffix = [
        F.softmax(log_prob[:, k:] / float(kd_temp), dim=1).detach()
        for k in range(K)
    ]
    return perm, q_suffix


def conditional_pl_kd_loss(student_logits: torch.Tensor, perm: torch.Tensor,
                           q_suffix: Sequence[torch.Tensor],
                           temperature: float) -> torch.Tensor:
    """Apply the shared conditional teacher targets to student class logits."""
    if not q_suffix:
        return student_logits.new_zeros(())
    ordered_logits = student_logits.float().gather(1, perm)
    losses = []
    for k, q in enumerate(q_suffix):
        logp = F.log_softmax(ordered_logits[:, k:] / float(temperature), dim=1)
        losses.append(-(q * logp).sum(1).mean())
    return torch.stack(losses).mean() * float(temperature) ** 2


def nested_feature_kd_loss(features: Dict[str, torch.Tensor],
                           prototype_bank: "EMAPrototypeBank",
                           perm: torch.Tensor,
                           q_suffix: Sequence[torch.Tensor],
                           feature_temp: float,
                           layer_weights: Dict[str, float]) -> torch.Tensor:
    """Distill the same conditional PL tail into each initialized feature layer."""
    layer_losses = []
    for layer_idx, name in enumerate(prototype_bank.layers):
        if not bool(prototype_bank.initialized[layer_idx].all()):
            continue
        weight = float(layer_weights.get(name, 0.0))
        if weight <= 0.0:
            continue
        z = features[name].float()
        prototypes = prototype_bank.prototypes[layer_idx].detach()
        feature_logits = z @ prototypes.t() / float(feature_temp)
        rank_losses, rank_weights = [], []
        for rank in range(1, len(q_suffix)):
            remaining_classes = perm[:, rank:]
            logp = F.log_softmax(
                feature_logits.gather(1, remaining_classes), dim=1)
            q = q_suffix[rank]
            rank_losses.append(-(q * logp).sum(1).mean())
            rank_weights.append(float(rank + 1))
        if rank_losses:
            weights = feature_logits.new_tensor(rank_weights)
            layer_loss = (torch.stack(rank_losses) * weights).sum() / weights.sum()
            layer_losses.append(weight * layer_loss)
    if not layer_losses:
        return next(iter(features.values())).new_zeros(())
    return torch.stack(layer_losses).sum()


def score_from_logits(logits: torch.Tensor, score_type: str) -> torch.Tensor:
    """
    返回 ood_score（越大越像 OOD），即 -id_score。

    各 score_type 的 id_score（越大越像 ID）：
      - msp        : softmax(logits).max()                     ∈ (0, 1)
      - energy     : logsumexp(logits)                         无界
      - max_logit  : logits.max()                              无界
      - logitgap   : logits.top1 - logits.top2（LogitGap）      无界（越大越确信）
    """
    lg = logits.float()
    if score_type == "msp":
        id_score = F.softmax(lg, dim=1).max(1).values
    elif score_type == "energy":
        id_score = torch.logsumexp(lg, dim=1)
    elif score_type == "max_logit":
        id_score = lg.max(1).values
    elif score_type == "logitgap":
        # top1 - top2：预测越确信 gap 越大，越像 ID
        top2 = lg.topk(2, dim=1).values
        id_score = top2[:, 0] - top2[:, 1]
    else:
        raise ValueError("未知 score_type: %s" % score_type)
    return -id_score


# -----------------------------------------------------------------------------
# RankOOD-S 参考实现（保留以便 --score-type rankood 对照）
# -----------------------------------------------------------------------------

def compute_canonical(logits, y, C, K):
    device = logits.device
    pred = logits.argmax(1)
    order = torch.argsort(logits, dim=1, descending=True)[:, :K]
    canonical = torch.zeros((C, K), dtype=torch.long, device=device)
    for c in range(C):
        sel = (y == c) & (pred == c)
        M = int(sel.sum())
        P = np.zeros((C, K), dtype=np.float64)
        if M > 0:
            r = order[sel].detach().cpu().numpy()
            cnt = np.zeros((C, K), dtype=np.float64)
            for j in range(K):
                cnt[:, j] = np.bincount(r[:, j], minlength=C)[:C]
            P = cnt / max(M, 1)
        else:
            P[c, 0] = 1.0
            P[:, 1:] = 1.0 / max(C, 1)
        cost = -P.copy()
        cost[:, 0] = 1e6
        cost[c, 0] = -P[c, 0]
        if K > 1:
            cost[c, 1:] = 1e6
        rows, cols = linear_sum_assignment(cost)
        perm = np.full(K, -1, dtype=np.int64)
        for i, j in zip(rows, cols):
            perm[j] = i
        for j in range(K):
            if perm[j] < 0:
                used = set(perm.tolist())
                cand = max([i for i in range(C) if i not in used],
                           key=lambda i: P[i, j])
                perm[j] = cand
        canonical[c] = torch.as_tensor(perm, dtype=torch.long, device=device)
    return canonical


def compute_ref_profiles(logits, y, canonical, C, K, percentile):
    device = logits.device
    target = canonical[y]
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


def rankood_id_score(logits, canonical, ref, gamma, weights):
    K = canonical.shape[1]
    pred = logits.argmax(1)
    perm = canonical[pred]
    pred_order = torch.argsort(logits, dim=1, descending=True)[:, :K]
    mismatch = (pred_order != perm).float()
    r = torch.flip(torch.cumsum(torch.flip(mismatch, [1]), 1), [1])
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
                teacher_prob: Optional[torch.Tensor] = None,
                kd_temp: float = 2.0, K: int = 0,
                prototype_bank: Optional[EMAPrototypeBank] = None,
                feature_lambda: float = 0.0,
                feature_temp: float = 0.1,
                feature_warmup_epochs: int = 2,
                feature_layer_weights: Optional[Dict[str, float]] = None) -> None:
    """
    CE 始终保 top-1。按样本下标取教师概率，复用其条件 PL 目标监督 logits
    和选定中间层；各层 EMA 原型只由 detach 后的学生特征更新。
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = make_grad_scaler(amp, device)
    steps = max(1, epochs * math.ceil(n / batch_size))
    step = 0
    model.train()
    for ep in range(epochs):
        sample_order = torch.randperm(n, generator=gen)
        for s in range(0, n, batch_size):
            idx = sample_order[s:s + batch_size]
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / steps))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            xb = take(idx)
            if channels_last and xb.ndim == 4:
                xb = xb.contiguous(memory_format=torch.channels_last)
            idx_dev = idx.to(device)
            yb = y_dev[idx_dev]
            opt.zero_grad(set_to_none=True)
            with amp_autocast(amp, device):
                if prototype_bank is not None:
                    logits, feature_vectors = model.forward_with_features(xb)
                else:
                    logits = model(xb)
                    feature_vectors = None
                loss = F.cross_entropy(logits, yb)
                use_teacher_targets = (
                    teacher_prob is not None
                    and (alpha > 0.0 or (
                        prototype_bank is not None and feature_lambda > 0.0
                        and ep >= feature_warmup_epochs
                    ))
                )
                if use_teacher_targets:
                    tpb = teacher_prob.index_select(0, idx_dev)
                    rank_perm, q_suffix = conditional_pl_targets(tpb, kd_temp, K)
                    if alpha > 0.0:
                        loss = loss + alpha * conditional_pl_kd_loss(
                            logits.float(), rank_perm, q_suffix, kd_temp)
                    if (prototype_bank is not None and feature_vectors is not None
                            and feature_lambda > 0.0
                            and ep >= feature_warmup_epochs):
                        layer_weights = feature_layer_weights or {}
                        feature_loss = nested_feature_kd_loss(
                            feature_vectors, prototype_bank, rank_perm, q_suffix,
                            feature_temp, layer_weights)
                        loss = loss + feature_lambda * feature_loss
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            if prototype_bank is not None and feature_vectors is not None:
                prototype_bank.update(feature_vectors, yb)
            step += 1


@torch.no_grad()
def collect_logits(model, take, n, num_classes, batch_size, device, amp,
                   channels_last, start=0):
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


@torch.no_grad()
def collect_outputs(model, take, n, num_classes, batch_size, device, amp,
                    channels_last, start=0):
    logits_out = torch.empty((n, num_classes), dtype=torch.float32, device=device)
    feature_out = {name: torch.empty((n, model.feature_heads[name][0].out_features),
                                     dtype=torch.float32, device=device)
                   for name in model.feature_layers}
    model.eval()
    for s in range(0, n, batch_size):
        idx = torch.arange(start + s, start + min(s + batch_size, n),
                           dtype=torch.long)
        xb = take(idx)
        if channels_last and xb.ndim == 4:
            xb = xb.contiguous(memory_format=torch.channels_last)
        with amp_autocast(amp, device):
            logits, features = model.forward_with_features(xb)
        logits_out[s:s + len(idx)] = logits.float()
        for name in feature_out:
            feature_out[name][s:s + len(idx)] = features[name].float()
    return logits_out, feature_out


def feature_prototype_id_score(
    features: Dict[str, torch.Tensor], prototype_bank: EMAPrototypeBank
) -> torch.Tensor:
    """Mean over layers of each sample's best cosine similarity to an ID prototype."""
    layer_scores = []
    for layer_idx, name in enumerate(prototype_bank.layers):
        if not bool(prototype_bank.initialized[layer_idx].all()):
            raise ValueError("原型未完整初始化，无法计算 feature OOD score")
        similarity = features[name].float() @ prototype_bank.prototypes[layer_idx].t()
        layer_scores.append(similarity.max(dim=1).values)
    if not layer_scores:
        raise ValueError("feature OOD score 需要至少一个已启用的特征层")
    return torch.stack(layer_scores, dim=0).mean(dim=0)


def empirical_percentile(reference: torch.Tensor,
                         values: torch.Tensor) -> torch.Tensor:
    """Map scores to [0,1] using only the sorted known-ID validation scores."""
    sorted_reference = reference.float().sort().values
    return torch.searchsorted(sorted_reference, values.float(), right=True).float() \
        / max(len(sorted_reference), 1)


def safe_kappa(y_true, y_pred, labels):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            v = float(cohen_kappa_score(y_true, y_pred, labels=labels))
        except ValueError:
            return 0.0
    return v if np.isfinite(v) else 0.0


def open_set_metrics(test_y, test_is_ood, y_pred_cls, accept, ood_score, C):
    is_ood = test_is_ood.astype(bool)
    id_mask, ood_mask = ~is_ood, is_ood
    N = len(accept)

    y_true_full = test_y.copy().astype(np.int64)
    y_true_full[ood_mask] = C
    y_pred_full = np.where(accept, y_pred_cls, C).astype(np.int64)
    labels_full = list(range(C + 1))
    cm_full = confusion_matrix(y_true_full, y_pred_full, labels=labels_full)
    oa = float(cm_full.diagonal().sum() / max(cm_full.sum(), 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        recall_full = np.nan_to_num(
            cm_full.diagonal() / cm_full.sum(axis=1), nan=0.0, posinf=0.0)
    aa = float(recall_full.mean())
    kappa = safe_kappa(y_true_full, y_pred_full, labels_full)

    y_true_id, y_pred_id = test_y[id_mask], y_pred_cls[id_mask]
    cm_closed = confusion_matrix(y_true_id, y_pred_id, labels=list(range(C)))
    oa_closed = float(cm_closed.diagonal().sum() / max(cm_closed.sum(), 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        recall_closed = np.nan_to_num(
            cm_closed.diagonal() / cm_closed.sum(axis=1), nan=0.0, posinf=0.0)
    aa_closed = float(recall_closed.mean())
    kappa_closed = safe_kappa(y_true_id, y_pred_id, list(range(C)))

    row_sum = cm_full.sum(axis=1).astype(np.float64)
    col_sum = cm_full.sum(axis=0).astype(np.float64)
    diag = cm_full.diagonal().astype(np.float64)
    per_recall = recall_full
    with np.errstate(divide="ignore", invalid="ignore"):
        per_prec = np.nan_to_num(diag / col_sum, nan=0.0, posinf=0.0)
        per_f1 = np.nan_to_num(2 * per_recall * per_prec /
                               (per_recall + per_prec), nan=0.0, posinf=0.0)
    aa_precision = float(per_prec.mean())

    pred_ood = ~accept
    TP = int((pred_ood & ood_mask).sum())
    FP = int((pred_ood & id_mask).sum())
    n_pred_ood = TP + FP
    ood_acc = float(TP / n_pred_ood) if n_pred_ood > 0 else 0.0

    id_recall = float(accept[id_mask].mean()) if id_mask.any() else 0.0
    ood_recall = float(pred_ood[ood_mask].mean()) if ood_mask.any() else 0.0
    fpr95 = float(accept[ood_mask].mean()) if ood_mask.any() else 0.0
    ood_binary_acc = float((accept[id_mask].sum() + pred_ood[ood_mask].sum()) / N)
    try:
        auroc = float(roc_auc_score(is_ood.astype(int), ood_score))
    except ValueError:
        auroc = float("nan")

    return {
        "oa": oa, "aa": aa, "kappa": kappa, "aa_precision": aa_precision,
        "oa_closed": oa_closed, "aa_closed": aa_closed,
        "kappa_closed": kappa_closed,
        "ood_acc": ood_acc, "ood_binary_acc": ood_binary_acc,
        "auroc": auroc, "fpr95": fpr95,
        "id_recall": id_recall, "ood_recall": ood_recall,
        "n_pred_ood": n_pred_ood, "n_true_ood_and_rejected": TP,
        "per_class_accuracy": per_prec.tolist(),
        "per_class_precision": per_prec.tolist(),
        "per_class_recall": per_recall.tolist(),
        "per_class_f1": per_f1.tolist(),
        "per_class_support": row_sum.astype(int).tolist(),
        "per_class_pred_count": col_sum.astype(int).tolist(),
        "confusion_matrix": cm_full.tolist(),
        "n_test_id": int(id_mask.sum()), "n_test_ood": int(ood_mask.sum()),
        "n_test": N,
    }


def evaluate(model: nn.Module, take: Callable,
             val_y: np.ndarray, test_y: np.ndarray, test_is_ood: np.ndarray,
             slices: Dict[str, Tuple[int, int]], C: int,
             batch_size: int, device: torch.device, amp: bool,
             channels_last: bool,
             score_type: str = "msp",
             canonical: Optional[torch.Tensor] = None,
             ref: Optional[torch.Tensor] = None,
             gamma: float = 1.5,
             weights: Optional[torch.Tensor] = None,
             prototype_bank: Optional[EMAPrototypeBank] = None,
             score_percentile: float = 5.0,
             feature_logitgap_weight: float = 0.5) -> Dict[str, float]:
    """
    score_type:
      "msp" / "energy" / "max_logit"：学生自身 logits 的置信度（默认）。
      "rankood"：RankOOD-S 对照，需要 canonical / ref / weights。
      "feature"：各选定层到最近 ID 类原型的余弦相似度均值。
      "feature_logitgap"：验证集分位数校准后的原型相似度与 LogitGap 融合。
    阈值只由纯 ID 验证集标定，OOD 完全不参与。
    """
    vs, ve = slices["val"]
    ts, te = slices["test"]
    if score_type in ("feature", "feature_logitgap"):
        if prototype_bank is None:
            raise ValueError("feature score 需要 prototype_bank")
        val_logits, val_features = collect_outputs(
            model, take, ve - vs, C, batch_size, device, amp, channels_last, start=vs)
        test_logits, test_features = collect_outputs(
            model, take, te - ts, C, batch_size, device, amp, channels_last, start=ts)
        val_feature_score = feature_prototype_id_score(val_features, prototype_bank)
        test_feature_score = feature_prototype_id_score(test_features, prototype_bank)
    else:
        val_logits = collect_logits(model, take, ve - vs, C, batch_size, device, amp,
                                    channels_last, start=vs)
        test_logits = collect_logits(model, take, te - ts, C, batch_size, device, amp,
                                     channels_last, start=ts)

    if score_type == "rankood":
        if canonical is None or ref is None or weights is None:
            raise ValueError("score_type='rankood' 需要 canonical / ref / weights")
        val_score = rankood_id_score(val_logits, canonical, ref, gamma, weights)
        test_score = rankood_id_score(test_logits, canonical, ref, gamma, weights)
    elif score_type == "feature":
        val_score, test_score = val_feature_score, test_feature_score
    elif score_type == "feature_logitgap":
        if not 0.0 <= feature_logitgap_weight <= 1.0:
            raise ValueError("feature_logitgap_weight 必须在 [0,1]")
        val_gap = -score_from_logits(val_logits, "logitgap")
        test_gap = -score_from_logits(test_logits, "logitgap")
        val_score = (
            (1.0 - feature_logitgap_weight)
            * empirical_percentile(val_feature_score, val_feature_score)
            + feature_logitgap_weight
            * empirical_percentile(val_gap, val_gap)
        )
        test_score = (
            (1.0 - feature_logitgap_weight)
            * empirical_percentile(val_feature_score, test_feature_score)
            + feature_logitgap_weight
            * empirical_percentile(val_gap, test_gap)
        )
    else:
        val_score = -score_from_logits(val_logits, score_type)
        test_score = -score_from_logits(test_logits, score_type)

    thr = float(torch.quantile(val_score, score_percentile / 100.0).item())
    accept = (test_score >= thr).cpu().numpy()
    y_pred_cls = test_logits.argmax(1).cpu().numpy()
    ood_score = -test_score.cpu().numpy()
    metrics = open_set_metrics(test_y, test_is_ood, y_pred_cls, accept, ood_score, C)
    metrics["threshold"] = thr
    metrics["score_type"] = score_type
    return metrics


# -----------------------------------------------------------------------------
# 单 seed 完整流程
# -----------------------------------------------------------------------------

def run_seed(seed: int, args: argparse.Namespace, img: np.ndarray, gt: np.ndarray,
             device: torch.device) -> Dict[str, float]:
    t0 = time.time()
    seed_all(seed, deterministic=not args.cudnn_benchmark)

    # ---- 1) 划分 ----
    train, val, test, C, counts = build_splits(
        gt, args.ood_classes, seed, args.train_per_class, args.val_per_class)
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
    print("[seed %d] C=%d | 标注像素=%d(背景=%d) | train=%d val=%d "
          "test=%d(ID=%d OOD=%d) | 校验 %d+%d+%d=%d"
          % (seed, C, n_labeled, int(gt.size - n_labeled),
             len(tr_c), len(va_c), len(te_c),
             int((te_o == 0).sum()), int((te_o == 1).sum()),
             len(tr_c), len(va_c), len(te_c), n_labeled))
    for c in sorted(counts):
        ntr, nva, nte = counts[c]
        tag = "OOD" if c in args.ood_classes else "ID "
        print("         %s class %d: train=%d val=%d test=%d" % (tag, c, ntr, nva, nte))

    # ---- 2) PCA + 标准化（只拟合 ID 训练像素）----
    img_pca, _ = pca_preprocess(img, tr_c, args.pca_dim)
    C_in = img_pca.shape[2]

    # ---- 3) patch 源 ----
    take, patch_mode, cache_bytes = build_patch_source(
        img_pca, all_coords, args.patch_size, args.patch_mode,
        args.patch_device, device, args.patch_chunk_rows)
    print("[seed %d] patch 模式=%s 占用=%.2f MB"
          % (seed, patch_mode, cache_bytes / 2**20))

    y_dev = torch.as_tensor(
        np.concatenate([tr_y, va_y, te_y], axis=0), dtype=torch.long, device=device)
    gen = torch.Generator().manual_seed(seed + 10000)
    channels_last = bool(args.channels_last and device.type == "cuda")
    kw = dict(batch_size=args.batch_size, device=device,
              amp=bool(args.amp and device.type == "cuda"),
              channels_last=channels_last)

    # ---- 4) CE 预训练教师（仅 ID，未被改动的纯 CE 模型）----
    teacher = HSINet(C_in, C, args.width).to(device)
    if channels_last:
        teacher.to(memory_format=torch.channels_last)
    train_model(teacher, take, y_dev=y_dev, n=len(tr_c), epochs=args.epochs_ce,
                lr=args.lr, gen=gen, **kw)

    # ---- 5) 冻结教师 + 构造学生 ----
    teacher.eval()
    teacher.requires_grad_(False)
    feature_layers = tuple(args.feature_layers)
    student = HSINet(C_in, C, args.width, feature_layers,
                     args.feature_dim).to(device)
    if args.student_init == "copy":
        missing, unexpected = student.load_state_dict(
            teacher.state_dict(), strict=False)
        if unexpected or any(not key.startswith("feature_heads.")
                            for key in missing):
            raise RuntimeError(
                "无法将教师权重复制到学生：missing=%s unexpected=%s"
                % (missing, unexpected))
    if channels_last:
        student.to(memory_format=torch.channels_last)
    prototype_bank = EMAPrototypeBank(
        feature_layers, C, args.feature_dim, args.prototype_momentum).to(device)

    # 教师只在 ID 训练像素上逐样本回答一次
    teacher_prob = build_teacher_targets(
        teacher, take, y_dev[:len(tr_c)], len(tr_c), C, **kw)

    # ---- 6) PL-KD 训练学生 ----
    K_plkd = args.rank_k if args.rank_k > 0 else C - 1
    K_plkd = min(K_plkd, C - 1)
    print("[seed %d] PL-KD: teacher_prob=(%d,%d) K_plkd=%d α=%.3f T=%.2f 学生init=%s"
          % (seed, teacher_prob.shape[0], teacher_prob.shape[1],
             K_plkd, args.alpha, args.kd_temp, args.student_init))
    feature_layer_weights = {
        "shallow": args.feature_shallow_weight,
        "middle": args.feature_middle_weight,
        "deep": args.feature_deep_weight,
    }
    print("[seed %d] nested feature KD: layers=%s λ=%.4f warmup=%d τf=%.3f "
          "prototype_m=%.3f"
          % (seed, ",".join(feature_layers), args.feature_lambda,
             args.feature_warmup_epochs, args.feature_temp,
             args.prototype_momentum))
    train_model(student, take, y_dev=y_dev, n=len(tr_c), epochs=args.epochs_rank,
                lr=args.lr * args.rank_lr_scale, gen=gen,
                alpha=args.alpha, teacher_prob=teacher_prob,
                kd_temp=args.kd_temp, K=K_plkd,
                prototype_bank=prototype_bank,
                feature_lambda=args.feature_lambda,
                feature_temp=args.feature_temp,
                feature_warmup_epochs=args.feature_warmup_epochs,
                feature_layer_weights=feature_layer_weights, **kw)

    # ---- 7) 可选：rankood 对照下，基于学生 logits 现场算 canonical/ref ----
    if args.score_type == "rankood":
        with torch.no_grad():
            stu_tr_logits = collect_logits(student, take, len(tr_c), C, **kw)
        K_full = min(args.rank_k if args.rank_k > 0 else C, C)
        canonical = compute_canonical(stu_tr_logits, y_dev[:len(tr_c)], C, K_full)
        ref = compute_ref_profiles(stu_tr_logits, y_dev[:len(tr_c)],
                                   canonical, C, K_full, args.ref_percentile)
        if args.rank_weights:
            w = np.asarray(args.rank_weights, dtype=np.float64)[:K_full]
            if len(w) < K_full:
                w = np.pad(w, (0, K_full - len(w)), mode="edge")
        else:
            w = np.ones(K_full, dtype=np.float64)
        weights = torch.as_tensor(w / w.sum(), dtype=torch.float32, device=device)
        print("[seed %d] 对照：rankood 打分（基于学生 logits 现场算 canonical/ref）" % seed)
    else:
        canonical = ref = weights = None

    # ---- 8) 评估 ----
    print("[seed %d] OOD 打分方式 = %s" % (seed, args.score_type))
    metrics = evaluate(student, take, va_y, te_y, te_o, slices, C,
                       score_type=args.score_type,
                       canonical=canonical, ref=ref, gamma=args.gamma, weights=weights,
                       prototype_bank=prototype_bank,
                       score_percentile=args.score_percentile,
                       feature_logitgap_weight=args.feature_logitgap_weight,
                       **kw)
    metrics.update({"seed": seed, "C": C, "K": K_plkd, "patch_mode": patch_mode,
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

    del teacher, student, take, teacher_prob, y_dev
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


# -----------------------------------------------------------------------------
# 逐类精度 / 混淆矩阵：显示与落盘（与 rankood_hsi.py 一致）
# -----------------------------------------------------------------------------

def display_names(C, class_names):
    if class_names and len(class_names) == C + 1:
        return [str(x) for x in class_names]
    return ["ID_%d" % (i + 1) for i in range(C)] + ["UNKNOWN"]


def per_class_field_names(C):
    return ["%s_c%d" % (p, i) for p in ("pa", "ua", "f1") for i in range(C + 1)]


def expand_per_class_fields(rows, C):
    for r in rows:
        pa = r["per_class_recall"]
        ua = r["per_class_accuracy"]
        f1 = r["per_class_f1"]
        assert len(pa) == len(ua) == len(f1) == C + 1
        for i in range(C + 1):
            r["pa_c%d" % i] = float(pa[i])
            r["ua_c%d" % i] = float(ua[i])
            r["f1_c%d" % i] = float(f1[i])
    return per_class_field_names(C)


def format_cm(cm, names):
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


def format_per_class_table(m, names):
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


def write_cm_csv(path, cm, names, title):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([title])
        w.writerow(["true\\pred"] + names + ["row_sum"])
        a = np.asarray(cm, dtype=np.int64)
        for i, n in enumerate(names):
            w.writerow([n] + [int(v) for v in a[i]] + [int(a[i].sum())])
        w.writerow(["col_sum"] + [int(v) for v in a.sum(0)] + [int(a.sum())])


def write_per_class_csv(path, rows, stats, names):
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

NUMERIC_KEYS = ["oa", "aa", "kappa", "aa_precision",
                "oa_closed", "aa_closed", "kappa_closed",
                "ood_acc", "ood_binary_acc", "auroc", "fpr95",
                "id_recall", "ood_recall", "threshold", "time_sec"]


def summarize(rows, keys=None):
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


def save_results(rows, stats, out_dir, args, extra_keys, names):
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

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

    per_class_path = root / "rankood_hsi_per_class.csv"
    write_per_class_csv(per_class_path, rows, stats, names)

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

    json_path = root / "rankood_hsi_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"config": {k: v for k, v in vars(args).items()
                              if isinstance(v, (int, float, str, bool, list, tuple))},
                   "class_names": names,
                   "per_seed": rows, "summary": stats,
                   "cm_mean": cm_mean.tolist()}, f,
                  ensure_ascii=False, indent=2, default=str)
    return csv_path, per_class_path, cm_dir, json_path


def print_summary_table(stats, n, names):
    print("\n================ %d 个随机种子汇总 ================" % n)
    print("%-14s %10s %10s %10s %10s" % ("metric", "mean", "std", "min", "max-min"))
    print("-" * 58)
    for k in NUMERIC_KEYS:
        s = stats[k]
        print("%-14s %10.4f %10.4f %10.4f %10.4f"
              % (k, s["mean"], s["std"], s["min"], s["range"]))
    print("=" * 58)

    if "pa_c0" not in stats:
        return
    print("\n---- C+1 类逐类精度（%d 个 seed 的 mean ± std）----" % n)
    print("%-14s %18s %18s %18s" % ("class", "PA/recall", "UA/precision", "F1"))
    print("-" * 72)
    for i, name in enumerate(names):
        vals = []
        for p in ("pa", "ua", "f1"):
            s = stats["%s_c%d" % (p, i)]
            vals.append("%.4f ± %.4f" % (s["mean"], s["std"]))
        print("%-14s %18s %18s %18s" % (name[:14], vals[0], vals[1], vals[2]))
    print("-" * 72)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PL-KD-HSI：教师-学生 PL 蒸馏 + 学生自身置信度打分（Python 3.9 / CUDA）")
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
    p.add_argument("--train-per-class", type=int, default=50)
    p.add_argument("--val-per-class", type=int, default=50)
    p.add_argument("--pca-dim", type=int, default=64)
    p.add_argument("--patch-size", type=int, default=13)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs-ce", type=int, default=200,
                   help="教师 CE 预训练轮数（v2 实验配置可用 200）")
    p.add_argument("--epochs-rank", type=int, default=100,
                   help="学生 PL-KD 训练轮数（v2 实验配置可用 100）")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--rank-lr-scale", type=float, default=0.5,
                   help="学生训练相对教师 CE 预训练的学习率缩放")
    p.add_argument("--alpha", type=float, default=0.8,
                   help="PL-KD 蒸馏损失权重（0 则退化为纯 CE 学生，便于消融）")
    p.add_argument("--kd-temp", type=float, default=2.0,
                   help="PL-KD 蒸馏温度 T，越大越只保相对次序")
    p.add_argument("--rank-k", type=int, default=0,
                   help="PL-KD: 取前 K 个非目标类作列表骨架（0=C-1 全取）；"
                        "rankood 对照: 取前 K 个类作 canonical 排列（0=C）")
    p.add_argument("--student-init", choices=["copy", "scratch"], default="copy",
                   help="学生初始化：copy=从教师权重起步；scratch=随机初始化")
    p.add_argument("--feature-layers", nargs="+",
                   choices=["shallow", "middle", "deep"],
                   default=["shallow", "middle", "deep"],
                   help="学生中间层特征嵌套 KD / 原型 OOD 分数所用层")
    p.add_argument("--feature-dim", type=int, default=128,
                   help="每层投影头输出维度")
    p.add_argument("--feature-lambda", type=float, default=0.1,
                   help="中间层嵌套 PL-KD 总权重；默认层权重对应 0.01/0.05/0.1")
    p.add_argument("--feature-temp", type=float, default=0.1,
                   help="余弦特征 logits 的温度 τ_f")
    p.add_argument("--feature-warmup-epochs", type=int, default=2,
                   help="前 N 个学生 epoch 只更新原型，不施加特征蒸馏")
    p.add_argument("--prototype-momentum", type=float, default=0.99,
                   help="类别特征原型 EMA 动量")
    p.add_argument("--feature-shallow-weight", type=float, default=0.1)
    p.add_argument("--feature-middle-weight", type=float, default=0.5)
    p.add_argument("--feature-deep-weight", type=float, default=1.0)
    p.add_argument("--feature-logitgap-weight", type=float, default=0.5,
                   help="feature_logitgap 中经 ID 验证分位数校准后的 LogitGap 权重")
    p.add_argument("--score-type",
                   choices=["msp", "energy", "max_logit", "logitgap", "rankood",
                            "feature", "feature_logitgap"],
                   default="logitgap",
                   help="OOD 打分：传统 logit 分数、rankood、层原型余弦 feature，"
                        "或 ID 验证分位数校准后的 feature+LogitGap 融合")
    p.add_argument("--score-percentile", type=float, default=5.0,
                   help="纯 ID 验证集 ID-score 下尾分位点（默认 5%，约等价 ID TPR=95%）")
    p.add_argument("--gamma", type=float, default=1.5,
                   help="仅 score-type=rankood 使用")
    p.add_argument("--ref-percentile", type=float, default=95.0,
                   help="仅 score-type=rankood 使用")
    p.add_argument("--rank-weights", type=float, nargs="+", default=None,
                   help="仅 score-type=rankood 使用")
    p.add_argument("--class-names", type=str, nargs="+", default=None)
    p.add_argument("--no-print-cm", action="store_true")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--patch-mode", choices=["auto", "cache", "onthefly"], default="auto")
    p.add_argument("--patch-device", choices=["auto", "gpu", "cpu"], default="auto")
    p.add_argument("--patch-chunk-rows", type=int, default=32)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--channels-last", action="store_true", default=True)
    p.add_argument("--no-channels-last", dest="channels_last", action="store_false")
    p.add_argument("--cudnn-benchmark", action="store_true")
    p.add_argument("--out-dir", default="./rankood_hsi_out")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.feature_dim < 1:
        raise ValueError("--feature-dim must be positive")
    if args.feature_lambda < 0 or args.feature_temp <= 0:
        raise ValueError("--feature-lambda must be non-negative and --feature-temp positive")
    if min(args.feature_shallow_weight, args.feature_middle_weight,
           args.feature_deep_weight) < 0:
        raise ValueError("feature layer weights must be non-negative")
    configured_layer_weights = {
        "shallow": args.feature_shallow_weight,
        "middle": args.feature_middle_weight,
        "deep": args.feature_deep_weight,
    }
    if args.feature_lambda > 0 and not any(
        configured_layer_weights[name] > 0 for name in args.feature_layers
    ):
        raise ValueError("at least one feature layer weight must be positive")
    if args.feature_warmup_epochs < 0:
        raise ValueError("--feature-warmup-epochs must be non-negative")
    if not 0.0 <= args.prototype_momentum < 1.0:
        raise ValueError("--prototype-momentum must be in [0,1)")
    if not 0.0 <= args.feature_logitgap_weight <= 1.0:
        raise ValueError("--feature-logitgap-weight must be in [0,1]")
    if not 0.0 < args.score_percentile < 100.0:
        raise ValueError("--score-percentile must be between 0 and 100")
    if len(set(args.feature_layers)) != len(args.feature_layers):
        raise ValueError("--feature-layers must not contain duplicates")
    if args.smoke_test:
        img, gt = make_synthetic()
        if not all(1 <= c <= 9 for c in args.ood_classes):
            args.ood_classes = [3, 5, 8, 9]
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
        print("[smoke-test] 合成数据 64x64x270，2 个 seed，2+2 epoch")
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
    print("[info] 划分：train/val 每 ID 类 %d/%d 个；"
          "test = 全部非背景像素(gt>0) - train - val（OOD 全部像素进 test，不采样、不截断）"
          % (args.train_per_class, args.val_per_class))
    print("[info] PL-KD 配置：epochs_ce=%d epochs_rank=%d α=%.3f T=%.2f "
          "student_init=%s score_type=%s"
          % (args.epochs_ce, args.epochs_rank, args.alpha, args.kd_temp,
             args.student_init, args.score_type))

    rows = []
    for seed in args.seeds:
        rows.append(run_seed(seed, args, img, gt, device))

    C = int(rows[0]["C"])
    supplied = getattr(args, "class_names", None)
    if supplied and len(supplied) != C + 1:
        raise ValueError("--class-names 需要 %d 个名字（%d 个 ID + 1 个 unknown），"
                         "实际给了 %d 个" % (C + 1, C, len(supplied)))
    names = display_names(C, supplied)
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