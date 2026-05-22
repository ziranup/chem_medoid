# umap_visualization.py
# -*- coding: utf-8 -*-
"""
UMAP 降维可视化封装模块（用于化学品聚类结果展示）
功能：
  - 对大规模 Morgan 指纹数据进行 Jaccard 距离采样
  - 使用 precomputed metric 进行 UMAP 降维
  - 保存嵌入坐标与对应 CID 编号

输入:
  - fingerprints: np.ndarray, shape=(N, D), 二值 ECFP4 指纹
  - cid_list: list of str, 长度 N，对应 CID 号
  - sample_size: int, 采样点数（默认 100,000）
  - n_neighbors: int, UMAP 局部邻域大小
  - min_dist: float, 控制簇紧致度
  - spread: float, 控制簇间距
  - random_state: int or None, 随机种子

输出目录:
  - umap_dir: str, 输出目录路径

依赖:
  - numpy
  - pandas
  - scipy
  - umap-learn

注意:
  - 所有随机性由 random_state 控制，保证可复现性
  - 自动处理内存限制（采样 ≤100k 点）
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform


def run_umap_visualization(
    fingerprints=None,          # ← 改为默认 None
    distance_matrix=None,       # ← 新增参数（位置不重要，用关键字传）
    cid_list=None,
    umap_dir=None,
    sample_size=100_000,
    n_neighbors=30,
    min_dist=0.5,
    spread=3.0,
    random_state=42
):
    """
    执行 UMAP 降维并保存结果。
    
    参数:
        fingerprints (np.ndarray): 二值指纹矩阵 (N x D) —— 若提供，则计算 Jaccard 距离
        distance_matrix (np.ndarray): 预计算的距离矩阵 (N x N) —— 优先级高于 fingerprints
        cid_list (list): CID 编号列表，长度 N
        umap_dir (str): 输出目录路径
        sample_size (int): 最大采样点数
        n_neighbors (int): UMAP 邻域参数
        min_dist (float): UMAP 最小距离参数
        spread (float): UMAP 分布参数
        random_state (int or None): 随机种子
        
    返回:
        np.ndarray: shape (M, 2)，M = min(N, sample_size)，UMAP 嵌入坐标
    """
    if cid_list is None or umap_dir is None:
        raise ValueError("cid_list and umap_dir are required")

    N = len(cid_list)
    SAMPLE_SIZE = min(sample_size, N)
    
    if random_state is not None:
        np.random.seed(random_state)
    else:
        np.random.seed(42)
    
    print("✅ UMAP 可视化（采样 {} 点）...".format(SAMPLE_SIZE))
    
    # 选择数据源：优先使用 distance_matrix，否则用 fingerprints
    if distance_matrix is not None:
        # 使用预计算距离矩阵（B 模式）
        full_matrix = distance_matrix
    elif fingerprints is not None:
        # 从指纹计算距离（A/C 模式）
        dist_vec = pdist(fingerprints, metric='jaccard')
        full_matrix = squareform(dist_vec)
    else:
        raise ValueError("Either fingerprints or distance_matrix must be provided")

    # 采样（若需要）
    if SAMPLE_SIZE == N:
        indices_used = np.arange(N)
        matrix_for_umap = full_matrix
    else:
        sample_indices = np.random.choice(N, size=SAMPLE_SIZE, replace=False)
        indices_used = sample_indices
        matrix_for_umap = full_matrix[np.ix_(sample_indices, sample_indices)]
    
    # UMAP 降维
    from umap import UMAP
    umap_model = UMAP(
        n_components=2,
        metric="precomputed",
        n_neighbors=min(n_neighbors, matrix_for_umap.shape[0] - 1),
        min_dist=min_dist,
        spread=spread,
        random_state=random_state
    )
    umap_embedding = umap_model.fit_transform(matrix_for_umap)
    
    # 保存结果
    os.makedirs(umap_dir, exist_ok=True)
    np.save(os.path.join(umap_dir, "umap_embedding.npy"), umap_embedding)
    sample_cid = [cid_list[i] for i in indices_used]
    pd.DataFrame({
        "CID": sample_cid,
        "UMAP1": umap_embedding[:, 0],
        "UMAP2": umap_embedding[:, 1]
    }).to_csv(os.path.join(umap_dir, "umap_sample.tsv"), sep="\t", index=False)
    
    print(f"  → UMAP 结果已保存至: {umap_dir}")

    # ✅ 关键：返回 embedding
    return umap_embedding