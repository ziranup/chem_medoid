# minhash_lsh.py
# -*- coding: utf-8 -*-
"""
MinHash + LSH 封装模块（用于十亿级化学品聚类）
功能：
  - 使用 Circulant MinHash (CMH) 生成确定性签名cid
  - 基于签名构建 Multi-probe LSH 索引
  - 输出分桶结果（每个桶含分子索引列表）

输入:
  - fingerprints: np.ndarray, shape=(N, D), 二值 ECFP4 指纹
  - cid_list: list of str, 长度 N，对应 CID 号
  - k_mh: int, MinHash 签名长度（建议 512）
  - n_bands: int, LSH band 数量
  - rows_per_band: int, 每 band 行数
  - multi_probe: bool, 是否启用 Multi-probe 扩展
  - seed: int or None, 全局随机种子（用于 CMH 哈希）

输出:
  - buckets: dict, key=桶ID (str), value=list of indices (int)
  - mh_signatures: np.ndarray, shape=(N, k_mh), uint32

依赖:
  - numpy
  - mmh3 (MurmurHash3, 非加密快速哈希)

注意:
  - 本模块不依赖 scipy / sklearn，确保轻量
  - 所有随机性由 seed 控制，保证可复现性
"""

import numpy as np
import mmh3
from collections import defaultdict



def _ecfp_to_bitarray(fingerprint):
    """将单个 ECFP4 指纹（np.array）转为非零位索引列表"""
    return np.where(fingerprint == 1)[0].astype(np.uint32)


def circulant_minhash(fingerprints, k_mh=512, seed=42):
    """
    使用 Circulant MinHash 生成确定性签名。
    
    参数:
        fingerprints (np.ndarray): 二值指纹矩阵 (N x D)
        k_mh (int): 签名长度（必须为 2 的幂次以支持高效循环移位）
        seed (int or None): 基础哈希种子。若为 None，则使用 42 作为默认种子。
        
    返回:
        signatures (np.ndarray): (N, k_mh) uint32
    """
    if seed is None:
        seed = 42  # mmh3 不接受 None，必须为 int,若未指定,则使用默认种子42.
    
    N, D = fingerprints.shape
    signatures = np.full((N, k_mh), np.iinfo(np.uint32).max, dtype=np.uint32)
    
    # 预计算所有可能哈希值（0 到 D-1）
    base_hashes = np.array([
        mmh3.hash(str(i), seed=seed) % (2**32) for i in range(D)
    ], dtype=np.uint32)
    
    for i in range(N):
        on_bits = _ecfp_to_bitarray(fingerprints[i])
        if len(on_bits) == 0:
            continue  # 全零指纹，保留初始最大值
        h_vals = base_hashes[on_bits]  # 映射到 [0, 2^32)
                
        # 构建 circulant matrix via rolling
        for r in range(k_mh):
                    # 循环移位 r 位后取最小值
            shifted = np.roll(h_vals, r)
            signatures[i, r] = np.min(shifted)
    
    return signatures


# 在 minhash_lsh.py 中，替换原 multi_probe_hash 函数

def _generate_probe_sequences(rows_per_band, num_probes=5, seed=42):
    """
    生成标准 Multi-probe LSH 的扰动序列（基于哈希表预计算）。
    参考: Lv et al., VLDB 2007, Algorithm 2.
    
    返回:
        list of tuples: 每个 tuple 长度 = rows_per_band，表示对 band 的扰动偏移
    """
    if seed is None:
        seed = 42  # 保持与 mmh3 一致,即使这里可以为None，但是Minhash-LSH达成统一，遇到None则改用42.
    rng = np.random.default_rng(seed)  # 使用新式 Generator，更安全
    probes = set()
    # 初始探针：无扰动
    probes.add((0,) * rows_per_band)
    
    # 生成额外探针：每次随机选择一个已有探针，在一个位置 ±1
    while len(probes) < num_probes:
        # 将 probes 转为 list 以便索引
        probes_list = list(probes)
        # 随机选一个已有探针（通过索引）
        idx = rng.integers(0, len(probes_list))
        base = list(probes_list[idx])
        # 随机选一个位置
        pos = rng.integers(0, rows_per_band)
        # 随机选 ±1
        delta = rng.choice([-1, 1])
        # 应用扰动
        base[pos] = (base[pos] + delta) % (2**32)
        probes.add(tuple(base))
    
    return list(probes)[:num_probes]


def multi_probe_hash(band, probe_sequences=None, seed=42):
    """
    使用预计算的 probe 序列生成 Multi-probe 哈希。
    """
    if probe_sequences is None:
        # 默认生成 5 个探针（含原始）
        probe_sequences = [(0,) * len(band)]
    hashes = []
    for seq in probe_sequences:
        perturbed = tuple((x + dx) % (2**32) for x, dx in zip(band, seq))
        # 使用 mmh3 确定性哈希
        h = mmh3.hash(perturbed.tobytes() if hasattr(perturbed, 'tobytes') else str(perturbed).encode('utf-8'), seed=seed)
        hashes.append(h)
    return hashes


def build_lsh_index(mh_signatures, n_bands=64, rows_per_band=8, multi_probe=False, seed=42):
    """
    基于 MinHash 签名构建 LSH 分桶索引。
    
    参数:
        mh_signatures (np.ndarray): (N, k_mh)
        n_bands (int): band 数量 b
        rows_per_band (int): 每 band 行数 r (k_mh = b * r)
        multi_probe (bool): 是否启用 Multi-probe
        seed (int): 用于哈希扰动（若 multi_probe=True）
    
    返回:
        buckets (dict): {bucket_id: [indices]}
    """    
    N, k_mh = mh_signatures.shape
    assert k_mh == n_bands * rows_per_band, f"k_mh ({k_mh}) must equal n_bands*rows_per_band ({n_bands}*{rows_per_band})"    

    probe_sequences = None
    if multi_probe:
        probe_sequences = _generate_probe_sequences(rows_per_band, num_probes=5, seed=seed)
    
    buckets = defaultdict(list)
    
    for idx in range(N):
        sig = mh_signatures[idx]
        bands = sig.reshape(n_bands, rows_per_band)
        
        for band_id, band in enumerate(bands):
            if multi_probe:
                probe_hashes = multi_probe_hash(band, probe_sequences=probe_sequences, seed=seed)
                for h in probe_hashes:
                    bucket_key = f"band{band_id}_hash{h}"
                    buckets[bucket_key].append(idx)
            else:
                bucket_key = f"band{band_id}_hash{hash(tuple(band))}"
                buckets[bucket_key].append(idx)
    
    return dict(buckets)


def minhash_lsh_pipeline(fingerprints, cid_list, k_mh=512, n_bands=64, rows_per_band=8,
                        multi_probe=True, seed=42):
    """
    完整 MinHash + LSH 流程。
    
    返回:
        buckets (dict): 分桶结果
        mh_signatures (np.ndarray): MinHash 签名
    """
    print("🚀 开始 Circulant MinHash 签名生成...")
    mh_signatures = circulant_minhash(fingerprints, k_mh=k_mh, seed=seed)
    print(f"  → 生成 {k_mh}-维 CMH 签名，种子={seed}")
    
    print("🔍 构建 Multi-probe LSH 索引...")
    buckets = build_lsh_index(
        mh_signatures,
        n_bands=n_bands,
        rows_per_band=rows_per_band,
        multi_probe=multi_probe,
        seed=seed
    )
    print(f"  → 共 {len(buckets)} 个桶，Multi-probe={'启用' if multi_probe else '禁用'}")
    
    return buckets, mh_signatures