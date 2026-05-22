# -*- coding: utf-8 -*-
"""
使用方法：
# 自动选择模式（推荐）
python chem_clustering.py
# 手动指定模式
python chem_clustering.py --mode A  # 或 a
python chem_clustering.py --mode B  # 或 b  
python chem_clustering.py --mode C  # 或 c

程序介绍：
统一化学品聚类流程：根据数据规模自动选择最优算法
支持三种模式：
  - A模式 (PAM): 适用于小型数据集 (N <= 1000)
  - B模式 (CLARANS): 适用于中型数据集 (1000 < N <= 100000)
  - C模式 (MinHash+LSH+CLARANS): 适用于大型数据集 (N > 100000)

输入:
  - ./2_morganfingerprint/cheminfo_mfp.tsv （CID + Morgan fingerprint）
  - 可选: ./4_distance/Jaccard.tsv （仅A模式需要）

输出目录结构根据所选模式自动创建:
  - ./5A_PAM/ (A模式)
  - ./5B_CLARANS/ (B模式)  
  - ./5C_CLARANS_bigdata/ (C模式)
"""

import os
import argparse
import pandas as pd
import numpy as np

# ======================
# 参数解析
# ======================
def parse_args():
    parser = argparse.ArgumentParser(description='化学品聚类统一流程')
    parser.add_argument('--mode', type=str, default=None,
                        help='指定运行模式: "a"/"A" for PAM, "b"/"B" for CLARANS, "c"/"C" for MinHash+LSH+CLARANS')
    return parser.parse_args()

# ======================
# 全局参数设定（所有模式共享）
# ======================
K_CLUSTERS = 10          # 聚类簇数 k=10（按项目要求指定）
RANDOM_SEED = 42       # 共用随机种子

# UMAP 参数（所有模式复用）,仅决定图像表达质量,不影响聚类结果质量
UMAP_N_NEIGHBORS = 30    # UMAP 局部结构敏感度（默认值15）
UMAP_MIN_DIST = 0.5      # 控制簇紧致度（0.1默认; 常取0.0~0.5; 0.1适合聚类分离）
UMAP_SPREAD = 3.0        # 控制簇间距（1.0 默认）
UMAP_SAMPLE_SIZE = 100000  # UMAP 采样点数上限

# 数据规模阈值（分为小于SMALL，SMALL-LARGE，大于LARGE三个区间，对应到默认的A、B、C模式）
SMALL_DATASET_THRESHOLD = 1000
LARGE_DATASET_THRESHOLD = 100000

# ======================
# C模式：单桶 CLARANS 聚类函数（由于调用并行，必须定义在主函数之前）
# ======================
def _process_single_bucket_clarans(args):
    """
    处理单个 LSH 桶的 CLARANS 聚类（独立进程安全）。
    
    参数:
        args (tuple): (bucket_id, indices, fp_path, K_CLUSTERS, RANDOM_SEED)
    
    返回:
        dict: {
            "clusters": list of list[int],
            "medoids": list[int],
            "bucket_id": str,
            "n": int
        }
    """
    import os
    import numpy as np
    import pickle
    from scipy.spatial.distance import pdist, squareform
    from clarans_chem import clarans_chem

    bucket_id, indices, fp_path, K_CLUSTERS, RANDOM_SEED = args

    if not os.path.exists(fp_path):
        raise FileNotFoundError(f"指纹文件不存在: {fp_path}")

    n_sub = len(indices)

    if n_sub < K_CLUSTERS:
        return {
            "clusters": [indices],
            "medoids": [indices[0]],
            "bucket_id": bucket_id,
            "n": n_sub
        }

    fingerprints = np.load(fp_path, mmap_mode='r')
    sub_fps = fingerprints[indices]
    sub_dist_vec = pdist(sub_fps, metric='jaccard')
    sub_dist_mat = squareform(sub_dist_vec)
    np.fill_diagonal(sub_dist_mat, 0.0)
    sub_dist_mat = np.clip(sub_dist_mat, 0.0, 1.0)

    NUMLOCAL = min(50, max(10, int(np.log(n_sub)) * 5))
    MAXNEIGHBOR = int(K_CLUSTERS * (n_sub - K_CLUSTERS) * 0.05)
    MAXNEIGHBOR = max(MAXNEIGHBOR, 10)
    MAXNEIGHBOR = min(1000, MAXNEIGHBOR)

    i_upper = np.triu_indices_from(sub_dist_mat, k=1)
    distances_flat = sub_dist_mat[i_upper]
    q3 = np.quantile(distances_flat, 0.75)
    median = np.median(distances_flat)

    alpha0_base = (1.0 / q3) - 1.0
    if q3 >= 0.90:
        SSS_ALPHA0 = min(0.15, max(0.05, alpha0_base * 0.8))
    elif q3 >= 0.80:
        SSS_ALPHA0 = min(0.25, max(0.10, alpha0_base))
    else:
        SSS_ALPHA0 = min(0.30, max(0.15, alpha0_base * 1.2))
    
    SSS_TAU = max(0.01, SSS_ALPHA0 * 0.25)
    SSS_LAMBDA = (SSS_ALPHA0 - SSS_TAU) / 3.0

    clarans_inst = clarans_chem(
        data=sub_dist_mat,
        number_clusters=min(K_CLUSTERS, n_sub),
        numlocal=NUMLOCAL,
        maxneighbor=MAXNEIGHBOR,
        is_distance_matrix=True,
        random_state=RANDOM_SEED,
        use_sss=True,
        sss_alpha0=SSS_ALPHA0,
        sss_tau=SSS_TAU,
        sss_lambda=SSS_LAMBDA
    )
    clarans_inst.process()
    sub_clusters = clarans_inst.get_clusters()
    sub_medoids = clarans_inst.get_medoids()

    global_clusters = [[indices[i] for i in cluster] for cluster in sub_clusters]
    global_medoids = [indices[m] for m in sub_medoids]

    bucket_output_dir = "./5C_CLARANS_bigdata/3_CLARANS/buckets"
    os.makedirs(bucket_output_dir, exist_ok=True)
    bucket_file = os.path.join(bucket_output_dir, f"bucket_{bucket_id}.pkl")
    with open(bucket_file, "wb") as f:
        pickle.dump({
            "clusters": global_clusters,
            "medoids": global_medoids,
            "bucket_id": bucket_id,
            "n": n_sub
        }, f)

    return {
        "clusters": global_clusters,
        "medoids": global_medoids,
        "bucket_id": bucket_id,
        "n": n_sub
    }

# ======================
# 主函数
# ======================
def main():
    args = parse_args()
    
    # 读取指纹文件以确定数据规模
    fingerprint_file = "./2_morganfingerprint/cheminfo_mfp.tsv"
    print("✅ 正在读取 Morgan 分子指纹以确定数据规模...")
    df_fp = pd.read_csv(fingerprint_file, sep="\t", index_col=0)
    cid_list = df_fp.index.astype(str).tolist()   # CID是一串数字，需要转换为字符串，否则会被认为是数值而非字符串，导致报错。
    N = len(cid_list)
    print(f"  共 {N} 个化合物")
    
    # 确定运行模式
    mode = args.mode
    if mode is None:
        # 自动选择模式
        if N <= SMALL_DATASET_THRESHOLD:
            mode = 'A'
            print(f"  自动选择模式: A (PAM) - 数据规模 {N} <= {SMALL_DATASET_THRESHOLD}")
        elif N <= LARGE_DATASET_THRESHOLD:
            mode = 'B'
            print(f"  自动选择模式: B (CLARANS) - 数据规模 {SMALL_DATASET_THRESHOLD} < {N} <= {LARGE_DATASET_THRESHOLD}")
        else:
            mode = 'C'
            print(f"  自动选择模式: C (MinHash+LSH+CLARANS) - 数据规模 {N} > {LARGE_DATASET_THRESHOLD}")
    else:
        mode = mode.upper()
        if mode not in ['A', 'B', 'C']:
            raise ValueError(f"无效的模式: {mode}. 请使用 'A', 'B' 或 'C'")
        print(f"  手动指定模式: {mode}")
    
    # 根据模式执行相应流程
    if mode == 'A':
        run_pam_pipeline(df_fp, cid_list, N)
    elif mode == 'B':
        run_clarans_pipeline(df_fp, cid_list, N)
    elif mode == 'C':
        run_minhash_lsh_pipeline(df_fp, cid_list, N)

# ======================
# A模式：PAM流程（完全保留5A原始代码）
# ======================
def run_pam_pipeline(df_fp, cid_list, N):
    """
    步骤 5A：小型数据集 k-medoids 聚类（PAM） + UMAP 可视化
    输入:
      - ./2_morganfingerprint/cheminfo_mfp.tsv （Morgan 指纹，用于 UMAP 可视化）
      - ./4_distance/Jaccard.tsv （Jaccard 距离方阵，用于 PAM 聚类）
    输出目录结构:
      ./5A_PAM/
        ├── tmp_cluster/        # PAM 中间结果
        ├── tmp_umap/           # UMAP 中间结果
        └── result/             # 最终结果与图像
    """
    import matplotlib.pyplot as plt
    from sklearn_extra.cluster import KMedoids
    from umap_visualization import run_umap_visualization  # 调用统一UMAP封装函数

    # 创建目录
    base_dir = "./5A_PAM"
    tmp_cluster_dir = os.path.join(base_dir, "tmp_cluster")
    tmp_umap_dir = os.path.join(base_dir, "tmp_umap")
    result_dir = os.path.join(base_dir, "result")
    os.makedirs(tmp_cluster_dir, exist_ok=True)
    os.makedirs(tmp_umap_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    # ======================
    # (1) 读取 Jaccard 距离矩阵（用于 PAM 聚类）
    # ======================
    dist_matrix_file = "./4_distance/Jaccard.tsv"
    print("✅ 正在读取 Jaccard 距离矩阵 (用于 PAM)...")
    df_dist = pd.read_csv(dist_matrix_file, sep="\t", index_col=0)
    distance_matrix = df_dist.values.astype(np.float64)
    print(f"  共 {N} 个化合物")

    # ======================
    # (2) PAM 聚类（k-medoids）
    # ======================
    print("\n✅ 开始 PAM 聚类 (k-medoids)...")
    kmedoids = KMedoids(
        n_clusters=K_CLUSTERS,
        metric="precomputed",
        method="pam",
        init="heuristic",      # 经典 PAM 初始化（BUILD 阶段）
        max_iter=10000,      # 迭代次数
        random_state=RANDOM_SEED
    )

    cluster_labels = kmedoids.fit_predict(distance_matrix)
    medoid_indices = kmedoids.medoid_indices_
    medoid_cid = [cid_list[i] for i in medoid_indices]

    # ======================
    # (3) 保存 PAM 中间文件（方便复现与调试）
    # ======================
    # 聚类标签
    df_labels = pd.DataFrame({"CID": cid_list, "cluster": cluster_labels})
    df_labels.to_csv(os.path.join(tmp_cluster_dir, "cluster_labels.tsv"), sep="\t", index=False)

    # Medoid 索引与 CID
    df_medoids = pd.DataFrame({
        "cluster_id": range(K_CLUSTERS),
        "medoid_index": medoid_indices,
        "medoid_CID": medoid_cid
    })
    df_medoids.to_csv(os.path.join(tmp_cluster_dir, "medoids.tsv"), sep="\t", index=False)

    # 保存完整模型状态（可选，但 .npy 更便携）
    np.save(os.path.join(tmp_cluster_dir, "distance_matrix.npy"), distance_matrix)
    np.save(os.path.join(tmp_cluster_dir, "cluster_labels.npy"), cluster_labels)
    np.save(os.path.join(tmp_cluster_dir, "medoid_indices.npy"), medoid_indices)

    # ======================
    # (4) UMAP 降维（调用封装函数，使用 Morgan 指纹）
    # ======================
    # 注意：UMAP 使用原始 Morgan 指纹重新计算 Jaccard 距离，以保留高维结构信息
    # 这比直接使用预存距离矩阵更合适（避免精度损失），且与 5B/5C 流程统一
    print("\n✅ 调用 UMAP 可视化模块（使用 Morgan 指纹）...")

    # 读取 Morgan 指纹（与 cid_list 顺序一致）
    fingerprints = df_fp.values.astype(np.uint8)

    # 调用统一 UMAP 封装函数
    umap_embedding = run_umap_visualization(
        fingerprints=fingerprints,
        cid_list=cid_list,
        umap_dir=tmp_umap_dir,
        sample_size=UMAP_SAMPLE_SIZE,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        spread=UMAP_SPREAD,
        random_state=RANDOM_SEED
    )

    # ======================
    # (5) 保存最终结果（含 CID 标识）
    # ======================
    # 主结果：CID + cluster + UMAP 坐标
    df_result = pd.DataFrame({
        "CID": cid_list,
        "cluster": cluster_labels,
        "UMAP1": umap_embedding[:, 0],
        "UMAP2": umap_embedding[:, 1]
    })
    df_result.to_csv(os.path.join(result_dir, "pam_clustering_result.tsv"), sep="\t", index=False)

    # Medoid 结果（含 UMAP 坐标）
    medoid_umap = umap_embedding[medoid_indices]
    df_medoid_result = pd.DataFrame({
        "cluster_id": range(K_CLUSTERS),
        "medoid_CID": medoid_cid,
        "UMAP1": medoid_umap[:, 0],
        "UMAP2": medoid_umap[:, 1]
    })
    df_medoid_result.to_csv(os.path.join(result_dir, "pam_medoids_with_umap.tsv"), sep="\t", index=False)

    # 保存 UMAP 坐标单独文件（如需后续使用）
    df_umap = pd.DataFrame(umap_embedding, columns=["UMAP1", "UMAP2"])
    df_umap.index = cid_list
    df_umap.index.name = "CID"
    df_umap.to_csv(os.path.join(result_dir, "umap_coordinates.tsv"), sep="\t")

    # ======================
    # (6-8) UMAP 可视化（4:3 图幅，1:1 坐标系，高 DPI）
    # ======================
    print("\n✅ 生成 UMAP 可视化图...")

    # 设置图幅：4:3（宽:高 = 8:6 英寸）
    fig, ax = plt.subplots(figsize=(8, 6), dpi=1200)

    # 自动选择 colormap 以支持任意 k
    if K_CLUSTERS <= 10:
        cmap_name = "tab10"
    elif K_CLUSTERS <= 20:
        cmap_name = "tab20"
    else:
        cmap_name = "hsv"

    # 绘制所有点
    scatter = ax.scatter(
        umap_embedding[:, 0],
        umap_embedding[:, 1],
        c=cluster_labels,
        cmap=cmap_name,
        s=30,
        alpha=0.8,
        edgecolors="none"
    )

    # 标出 medoids（大圆圈 + 黑边），并为每个 medoid 添加独立图例项
    from matplotlib.lines import Line2D

    # 先绘制 medoid 点（用于颜色一致性）
    medoid_colors = [cluster_labels[i] for i in medoid_indices]
    ax.scatter(
        medoid_umap[:, 0],
        medoid_umap[:, 1],
        c=medoid_colors,
        cmap=cmap_name,
        s=200,
        edgecolors="black",
        linewidth=1.5,
        marker="o"
    )

    # 为每个 medoid 创建图例项（带 CID 号）
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label=cid,
               markerfacecolor=plt.colormaps[cmap_name](cluster_labels[medoid_indices[i]]),
               markeredgecolor='black',
               markersize=10,
               markeredgewidth=1.5)
        for i, cid in enumerate(medoid_cid)
    ]


    # 添加图例，标题为 "Medoids"，置于最佳位置
    ax.legend(
        handles=legend_elements,
        title="Medoids",
        loc="upper left",
        bbox_to_anchor=(1.05, 1),
        borderaxespad=0
    )

    # 强制坐标系为 1:1
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel("UMAP1", fontsize=12)
    ax.set_ylabel("UMAP2", fontsize=12)
    ax.set_title("PAM Clustering (k={}) + UMAP".format(K_CLUSTERS), fontsize=14)

    # 保存 PNG (600 DPI)
    png_path = os.path.join(result_dir, "umap_pam.png")
    plt.savefig(png_path, dpi=1200, bbox_inches='tight')

    # 保存 SVG
    svg_path = os.path.join(result_dir, "umap_pam.svg")
    plt.savefig(svg_path, bbox_inches='tight')

    plt.close()
    print(f"  PNG 图 (1200 DPI) 保存至: {png_path}")
    print(f"  SVG 图保存至: {svg_path}")

    # ======================
    # (9) 打印摘要
    # ======================
    print(f"\n✅ 步骤 5A 完成！")
    print(f"  聚类数 k = {K_CLUSTERS}")
    print(f"  随机种子 = {RANDOM_SEED}")
    print(f"  结果目录: {result_dir}")
    print(f"  Medoids (代表点 CID):")
    for idx, cid in enumerate(medoid_cid):
        print(f"    Cluster {idx+1}: {cid}")

# ======================
# B模式：CLARANS流程
# ======================
def run_clarans_pipeline(df_fp, cid_list, N):
    """
    步骤 5B：大型数据集 k-medoids 聚类（CLARANS） + UMAP 可视化
    注意：确保clarans_chem.py在工作目录下。
    输入:
      - ./2_morganfingerprint/cheminfo_mfp.tsv （CID + Morgan fingerprint）
      - ./4_distance/Jaccard.tsv （预计算的 Jaccard 距离矩阵）
    输出目录结构:
      ./5B_CLARANS/
        ├── tmp_cluster/        # CLARANS 中间结果
        ├── tmp_umap/           # UMAP 中间结果
        ├── tmp_distance/       # CLARANS 使用的 Jaccard 距离矩阵副本
        └── result/             # 最终结果与图像
    """
    import matplotlib.pyplot as plt
    from scipy.spatial.distance import pdist, squareform
    # 自建聚类模块
    from clarans_chem import clarans_chem
    # 调用统一UMAP封装函数
    from umap_visualization import run_umap_visualization

    # 用于删除缓存目录
    import shutil

    # 设置 numpy 随机种子（CLARANS 依赖 numpy 随机）
    if RANDOM_SEED is not None:
        np.random.seed(RANDOM_SEED)

    # 创建目录
    base_dir = "./5B_CLARANS"
    tmp_cluster_dir = os.path.join(base_dir, "tmp_cluster")
    tmp_umap_dir = os.path.join(base_dir, "tmp_umap")
    tmp_distance_dir = os.path.join(base_dir, "tmp_distance")
    result_dir = os.path.join(base_dir, "result")
    os.makedirs(tmp_cluster_dir, exist_ok=True)
    os.makedirs(tmp_umap_dir, exist_ok=True)
    os.makedirs(tmp_distance_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    # ======================
    # (1) 读取 Morgan 指纹
    # ======================
    fingerprints = df_fp.values.astype(np.uint8)  # ← 改为 uint8 以兼容 pdist
    print(f"  共 {N} 个化合物")
    print(f"  指纹维度: {fingerprints.shape[1]}")

    # ======================
    # (2) 读取预计算的 Jaccard 距离矩阵（用于 CLARANS 和 UMAP）
    # ======================
    print("\n✅ 读取预计算的 Jaccard 距离矩阵...")
    try:
        dist_matrix_file = "./4_distance/Jaccard.tsv"
        df_jaccard = pd.read_csv(dist_matrix_file, sep="\t", index_col=0)
        df_jaccard.index = df_jaccard.index.astype(str)
        df_jaccard.columns = df_jaccard.columns.astype(str)

        # 验证矩阵维度是否正确
        if df_jaccard.shape[0] != N or df_jaccard.shape[1] != N:
            raise ValueError(f"预计算的 Jaccard 矩阵维度 {df_jaccard.shape} 与化合物数量 {N} 不匹配")
        
        # 验证是否包含所有必需的CID
        jaccard_cid_set = set(df_jaccard.index)
        input_cid_set = set(cid_list)
        if jaccard_cid_set != input_cid_set:
            missing_in_jaccard = input_cid_set - jaccard_cid_set
            extra_in_jaccard = jaccard_cid_set - input_cid_set
            error_msg = f"CID集合不匹配。"
            if missing_in_jaccard:
                error_msg += f" 缺失: {sorted(missing_in_jaccard)[:5]}..."
            if extra_in_jaccard:
                error_msg += f" 多余: {sorted(extra_in_jaccard)[:5]}..."
            raise ValueError(error_msg)
        
        
        # 确保行和列都按照 cid_list 的顺序排列
        jaccard_matrix = df_jaccard.loc[cid_list, cid_list].values.astype(np.float64)
        
        # === 添加 NaN 检查和清理 ===
        if np.any(np.isnan(jaccard_matrix)):
            print("⚠️  距离矩阵中检测到 NaN 值，正在处理...")
            nan_count = np.sum(np.isnan(jaccard_matrix))
            jaccard_matrix = np.nan_to_num(jaccard_matrix, nan=1.0)
            print(f"  已将 {nan_count} 个NaN值替换为1.0")
        
        # 数值稳定性处理
        jaccard_matrix = np.clip(jaccard_matrix, 0.0, 1.0)
        np.fill_diagonal(jaccard_matrix, 0.0)
        
    except Exception as e:
        raise RuntimeError(f"❌ 读取预计算的 Jaccard 距离矩阵失败: {e}")

    # 保存 Jaccard 矩阵副本（保持不变）
    df_jaccard.to_csv(os.path.join(tmp_distance_dir, "Jaccard_CLARANS.tsv"), sep="\t", float_format="%.10f")


    # ======================
    # (3.1) 自适应设置 CLARANS 参数（基于 N）
    # ======================
    NUMLOCAL = min(50, max(10, int(np.log(N)) * 5))   # 增加独立搜索次数
    # 根据 Ng & Han (1994) 建议：maxneighbor ≈ 1–2% of total possible swaps = k*(N-k)
    # 一般选0.0125-0.015之间。为了贴近PAM，选0.05
    MAXNEIGHBOR = int(K_CLUSTERS * (N - K_CLUSTERS) * 0.05)
    # 确保至少为 10，避免 N 很小时参数过小
    MAXNEIGHBOR = max(MAXNEIGHBOR, 10)
    # 限制 maxneighbor 为 2000，避免内存溢出
    MAXNEIGHBOR = min(2000, MAXNEIGHBOR)

    print(f"  CLARANS 参数: numlocal={NUMLOCAL}, maxneighbor={MAXNEIGHBOR}")

    # ======================
    # (3.2) 自适应 SSS 参数设置（基于 Jaccard 距离分布）
    # ======================
    print("\n✅ 计算自适应 SSS 参数...")
    i_upper = np.triu_indices_from(jaccard_matrix, k=1)
    distances_flat = jaccard_matrix[i_upper]

    q3 = np.quantile(distances_flat, 0.75)
    median = np.median(distances_flat)

    # 自适应 α0：基于 Q3 设置安全上限
    alpha0_base = (1.0 / q3) - 1.0
    if q3 >= 0.90:
        SSS_ALPHA0 = min(0.15, max(0.05, alpha0_base * 0.8))
    elif q3 >= 0.80:
        SSS_ALPHA0 = min(0.25, max(0.10, alpha0_base))
    else:
        SSS_ALPHA0 = min(0.30, max(0.15, alpha0_base * 1.2))

    SSS_TAU = max(0.01, SSS_ALPHA0 * 0.25)
    SSS_LAMBDA = (SSS_ALPHA0 - SSS_TAU) / 3.0

    print(f"  Jaccard Q3={q3:.3f}, Median={median:.3f}")
    print(f"  → α₀={SSS_ALPHA0:.3f}, τ={SSS_TAU:.3f}, λ={SSS_LAMBDA:.3f}")

    # ======================
    # (4) CLARANS 聚类（使用预计算的距离矩阵）
    # ======================
    print("\n✅ 开始 CLARANS 聚类 (k-medoids, 使用预计算 Jaccard 矩阵)...")

    # 调用改进后的支持Jaccard距离的CLARANS算法
    clarans_instance = clarans_chem(
        data=jaccard_matrix,               # ← 传入距离矩阵
        number_clusters=K_CLUSTERS,
        numlocal=NUMLOCAL,
        maxneighbor=MAXNEIGHBOR,
        is_distance_matrix=True,            # ← 告知这是距离矩阵
        random_state=RANDOM_SEED,
        use_sss=True,                       # ← 启用 SSS
        sss_alpha0=SSS_ALPHA0,              # ← 自适应初值
        sss_tau=SSS_TAU,                    # ← 自适应阈值
        sss_lambda=SSS_LAMBDA               # ← 自适应步长
    )

    clarans_instance.process()  # 注意：不再需要 metric 参数
    clusters = clarans_instance.get_clusters()
    medoid_indices = clarans_instance.get_medoids()

    # 构建 cluster_labels 数组 
    cluster_labels = np.full(N, -1, dtype=int)
    for cluster_id, cluster in enumerate(clusters):
        for idx in cluster:
            cluster_labels[idx] = cluster_id

    medoid_cid = [cid_list[i] for i in medoid_indices]

    # ======================
    # (5) 保存 CLARANS 中间文件（方便复现与调试）
    # ======================
    # 聚类标签
    df_labels = pd.DataFrame({"CID": cid_list, "cluster": cluster_labels})
    df_labels.to_csv(os.path.join(tmp_cluster_dir, "cluster_labels.tsv"), sep="\t", index=False)

    # Medoid 索引与 CID
    df_medoids = pd.DataFrame({
        "cluster_id": range(K_CLUSTERS),
        "medoid_index": medoid_indices,
        "medoid_CID": medoid_cid
    })
    df_medoids.to_csv(os.path.join(tmp_cluster_dir, "medoids.tsv"), sep="\t", index=False)

    # 保存完整模型状态
    np.save(os.path.join(tmp_cluster_dir, "fingerprints.npy"), fingerprints)
    np.save(os.path.join(tmp_cluster_dir, "cluster_labels.npy"), cluster_labels)
    np.save(os.path.join(tmp_cluster_dir, "medoid_indices.npy"), np.array(medoid_indices))

    # ======================
    # (6) 调用 UMAP 可视化模块（复用已计算的 Jaccard 矩阵）
    # ======================
    print("\n✅ 调用 UMAP 可视化模块（使用已计算的 Jaccard 距离矩阵）...")

    # 调用统一 UMAP 封装函数
    umap_embedding = run_umap_visualization(
        distance_matrix=jaccard_matrix,  # ← 关键：传入距离矩阵而非指纹
        cid_list=cid_list,
        umap_dir=tmp_umap_dir,
        sample_size=UMAP_SAMPLE_SIZE,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        spread=UMAP_SPREAD,
        random_state=RANDOM_SEED
    )


    # ======================
    # (7) 保存最终结果（含 CID 标识）
    # ======================
    # 主结果：CID + cluster + UMAP 坐标
    df_result = pd.DataFrame({
        "CID": cid_list,
        "cluster": cluster_labels,
        "UMAP1": umap_embedding[:, 0],
        "UMAP2": umap_embedding[:, 1]
    })
    df_result.to_csv(os.path.join(result_dir, "clarans_clustering_result.tsv"), sep="\t", index=False)

    # Medoid 结果（含 UMAP 坐标）
    medoid_umap = umap_embedding[medoid_indices]
    df_medoid_result = pd.DataFrame({
        "cluster_id": range(K_CLUSTERS),
        "medoid_CID": medoid_cid,
        "UMAP1": medoid_umap[:, 0],
        "UMAP2": medoid_umap[:, 1]
    })
    df_medoid_result.to_csv(os.path.join(result_dir, "clarans_medoids_with_umap.tsv"), sep="\t", index=False)

    # 保存 UMAP 坐标单独文件（如需后续使用）
    df_umap = pd.DataFrame(umap_embedding, columns=["UMAP1", "UMAP2"])
    df_umap.index = cid_list
    df_umap.index.name = "CID"
    df_umap.to_csv(os.path.join(result_dir, "umap_coordinates.tsv"), sep="\t")

    # ======================
    # (8-10) UMAP 可视化（4:3 图幅，1:1 坐标系，高 DPI）
    # ======================
    print("\n✅ 生成 UMAP 可视化图...")

    # 设置图幅：4:3（宽:高 = 8:6 英寸）
    fig, ax = plt.subplots(figsize=(8, 6), dpi=1200)

    # 自动选择 colormap 以支持任意 k
    if K_CLUSTERS <= 10:
        cmap_name = "tab10"
    elif K_CLUSTERS <= 20:
        cmap_name = "tab20"
    else:
        cmap_name = "hsv"

    # 绘制所有点
    scatter = ax.scatter(
        umap_embedding[:, 0],
        umap_embedding[:, 1],
        c=cluster_labels,
        cmap=cmap_name,
        s=30,
        alpha=0.8,
        edgecolors="none"
    )

    # 标出 medoids（大圆圈 + 黑边），并为每个 medoid 添加独立图例项
    from matplotlib.lines import Line2D

    # 先绘制 medoid 点（用于颜色一致性）
    medoid_colors = [cluster_labels[i] for i in medoid_indices]
    ax.scatter(
        medoid_umap[:, 0],
        medoid_umap[:, 1],
        c=medoid_colors,
        cmap=cmap_name,
        s=200,
        edgecolors="black",
        linewidth=1.5,
        marker="o"
    )

    # 为每个 medoid 创建图例项（带 CID 号）
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label=cid,
               markerfacecolor=plt.colormaps[cmap_name](cluster_labels[medoid_indices[i]]),
               markeredgecolor='black',
               markersize=10,
               markeredgewidth=1.5)
        for i, cid in enumerate(medoid_cid)
    ]

    # 添加图例，标题为 "Medoids"，置于坐标系外右侧
    ax.legend(
        handles=legend_elements,
        title="Medoids",
        loc="upper right",
        bbox_to_anchor=(1.1, 1),
        borderaxespad=0
    )

    # 强制坐标系为 1:1
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel("UMAP1", fontsize=12)
    ax.set_ylabel("UMAP2", fontsize=12)
    ax.set_title("CLARANS Clustering (k={}) + UMAP".format(K_CLUSTERS), fontsize=14)

    # 保存 PNG (1200 DPI)
    png_path = os.path.join(result_dir, "umap_clarans.png")
    plt.savefig(png_path, dpi=1200, bbox_inches='tight')

    # 保存 SVG
    svg_path = os.path.join(result_dir, "umap_clarans.svg")
    plt.savefig(svg_path, bbox_inches='tight')

    plt.close()
    print(f"  PNG 图 (600 DPI) 保存至: {png_path}")
    print(f"  SVG 图保存至: {svg_path}")

    # ======================
    # (11) 打印摘要
    # ======================
    print(f"\n✅ 步骤 5B 完成！")
    print(f"  聚类数 k = {K_CLUSTERS}")
    print(f"  随机种子 = {RANDOM_SEED}")
    print(f"  CLARANS 参数: numlocal={NUMLOCAL}, maxneighbor={MAXNEIGHBOR}")
    print(f"  Jaccard 距离矩阵保存至: {os.path.join(tmp_distance_dir, 'Jaccard_CLARANS.tsv')}")
    print(f"  结果目录: {result_dir}")
    print(f"  Medoids (代表点 CID):")
    for idx, cid in enumerate(medoid_cid):
        print(f"    Cluster {idx+1}: {cid}")


    # 删除当前工作目录下的 __pycache__ 文件夹（如果存在）
    if os.path.exists("__pycache__"):
        shutil.rmtree("__pycache__")

# ======================
# C模式：MinHash+LSH+CLARANS流程（完全保留5C原始代码）
# ======================
def run_minhash_lsh_pipeline(df_fp, cid_list, N):
    """
    步骤 5C：特大数据集（10亿）化学品 k-medoids 聚类（MinHash+LSH + 改良 CLARANS + PAM 精炼+UMAP降维可视化）
    输入:
      - ./2_morganfingerprint/cheminfo_mfp.tsv
      - ./clarans_chem.py
      - ./minhash_lsh.py
      - ./umap_visualization.py
    输出目录:
      ./5C_CLARANS_bigdata/
    """
    import shutil
    from minhash_lsh import minhash_lsh_pipeline   # ← 自建模块
    from clarans_chem import clarans_chem          # ← 自建模块
    from umap_visualization import run_umap_visualization  # ← 自建UMAP模块
    from collections import defaultdict
    from tqdm import tqdm          # 进度条模块
    import pickle       # 用于修复文件保存错误,统一数据结构
    import random

    # ======================
    # 函数预定义区域（全部移到前面防止重复定义）
    # ======================

    # 动态设置 LSH 参数的函数
    def get_lsh_params(N, MH_K=512):
        """
        根据化合物总数 N 动态设置 LSH 参数。默认值设为512，如果前面的MH_K赋值没有生效的话。
        目标：小数据减少桶数（防冗余），大数据保证召回（保灵敏度）。
        
        设计依据：
        - N < 1e3: 极小数据，禁用 multi-probe，bands ≈ log2(N) → 桶数 ≈ N（实测 N=992 时 64 bands+probe→43k桶，过度碎片化）
        - 1e3 ≤ N < 1e4: 小数据，仍禁用 multi-probe，bands 略增至 ≤16 → 控制桶数 < 5N
        - 1e4 ≤ N < 1e5: 中等数据，启用 multi-probe，bands=32（折中 recall 与桶数）
        - N ≥ 1e5: 大数据，采用标准设置（bands=64, rows=8），multi-probe 开启 → 高 recall（Jaccard ≥ 0.7）
        
        注：所有设置满足 LSH_BANDS * LSH_ROWS == MH_K
        """
        if N <= 1:
            return 1, MH_K, False

        # 512 的所有正因数（升序）
        divisors = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

        if N < 1000:
            # 依据：N=992 时，64 bands + multi-probe → 43k 桶（内容重复率 >99%）
            # 实验表明：bands ≈ log2(N) 可将唯一桶数降至 ~N 量级
            # 禁用 multi-probe 避免 probe 倍增效应（64*5=320倍冗余）
            target = max(2, int(np.log2(N)))
            # 选 ≤ target 的最大因数
            candidates = [d for d in divisors if d <= target]
            LSH_BANDS = max(candidates) if candidates else 1
            USE_MULTI_PROBE = False

        elif N < 10000:
            # 依据：N=5000 时，log2(5000)≈12.3；略增至 16 以提升 recall，但仍禁用 probe
            #      因 N<1e4 时 probe 会导致桶数 > 10*N（调度开销 > 计算收益）
            target = min(16, max(4, int(1.5 * np.log2(N))))
            candidates = [d for d in divisors if d <= target]
            LSH_BANDS = max(candidates) if candidates else 16
            USE_MULTI_PROBE = False

        elif N < 100000:
            # 依据：N≥1e4 时需一定 recall，启用 multi-probe（默认5 probes）
            #      bands=32（rows=16）比标准设置更保守，避免桶数爆炸（预期桶数 ≈ 5*N）
            LSH_BANDS = 32
            USE_MULTI_PROBE = True

        else:
            # 依据：N≥1e5 时采用工业标准（如 datasketch、LSHForest）
            #      bands=64, rows=8 对 Jaccard ≥ 0.7 有高 recall（Indyk & Motwani, 1998）
            #      https://doi.org/10.1145/276698.276876
            # N >= 100,000场景
            LSH_BANDS = 64
            USE_MULTI_PROBE = True

        LSH_ROWS = MH_K // LSH_BANDS
        return LSH_BANDS, LSH_ROWS, USE_MULTI_PROBE


    # ALPHA_SD策略系数：基于尾部分布密度比的自适应计算
    def adaptive_alpha_from_tail_density(sim_vals, q3, std_sim, min_alpha=0.5, max_alpha=2.0):
        """
        根据相似性分布的上尾部密度自适应设定 alpha。
        
        策略：
          - 计算 [Q3, Q3 + std] 区间内的点数密度（尾部密度）
          - 计算 [median, Q3] 区间内的点数密度（主体密度）
          - 若 tail_density / body_density > 1 → 存在显著尾部 → 降低 alpha（易合并）
          - 否则 → 提高 alpha（严合并）
        """
        if len(sim_vals) < 10:
            return 1.0  # 数据太少，回退默认
        
        median_sim = np.median(sim_vals)
        
        # 定义区间（避免空区间）
        body_low = max(0.0, median_sim)
        body_high = q3
        tail_low = q3
        tail_high = min(1.0, q3 + std_sim)
        
        if body_high <= body_low or tail_high <= tail_low:
            return 1.0
        
        # 计算密度（点数 / 区间宽度）
        body_count = np.sum((sim_vals >= body_low) & (sim_vals < body_high))
        tail_count = np.sum((sim_vals >= tail_low) & (sim_vals <= tail_high))
        
        body_width = body_high - body_low
        tail_width = tail_high - tail_low
        
        body_density = body_count / body_width if body_width > 0 else 0
        tail_density = tail_count / tail_width if tail_width > 0 else 0
        
        if body_density == 0:
            ratio = float('inf')
        else:
            ratio = tail_density / body_density
        
        # 映射 ratio → alpha（反比关系）
        if ratio >= 2.0:
            alpha = min_alpha          # 尾部密集 → 易合并
        elif ratio >= 1.0:
            alpha = (min_alpha + 1.0) / 2
        elif ratio >= 0.5:
            alpha = 1.0
        else:
            alpha = max_alpha          # 尾部稀疏 → 严合并
        
        return alpha


    #　下面是执行部分，加上if __name__ == '__main__':保护并行模式下的子进程
    if __name__ == '__main__':
        # ======================
        # 参数设定（显式声明 + 注释理由）
        # ======================
        # 随机控制（同时控制random和numpy）：固定种子确保可复现性（若科研要求绝对稳定,则设置为42）
        RANDOM_SEED_LOCAL = 42


        # CLARANS 参数（沿用 5B 设置）
        NUMLOCAL_BASE = 10       # 每桶 CLARANS 搜索次数（因桶小，无需过多）
        MAXNEIGHBOR_FRAC = 0.05  # maxneighbor 占总交换空间比例

        # CLARANS 并行参数
        CLARANS_MAX_WORKERS = min(2048, os.cpu_count())  # 最大并行进程数（建议 ≤ CPU 核心数；设为1则禁用并行）,太多容易卡死


        # ======================
        # 随机数控制
        # ======================
        # 虽然模块中都用的是np.random,但是为了保险起见，把全局random也给固定住
        np.random.seed(RANDOM_SEED_LOCAL)
        random.seed(RANDOM_SEED_LOCAL)




        # ======================
        # 创建输出目录
        # ======================
        base_dir = "./5C_CLARANS_bigdata"
        dirs = {
            "lsh": os.path.join(base_dir, "2_LSH"),
            "clarans": os.path.join(base_dir, "3_CLARANS"),
            "adj": os.path.join(base_dir, "4_LSH_adj"),
            "pam": os.path.join(base_dir, "5_FinalPAM"),
            "umap": os.path.join(base_dir, "6_UMAP"),
            "result": os.path.join(base_dir, "result")
        }
        for d in dirs.values():
            os.makedirs(d, exist_ok=True)

        # 指纹文件路径（用于并行任务共享）
        FINGERPRINT_PATH = os.path.join(base_dir, "fingerprints.npy")

        # ======================
        # (1) 读取 Morgan 指纹
        # ======================
        print("✅ 读取 ECFP4 指纹...")
        fingerprints = df_fp.values.astype(np.uint8)
        print(f"  化合物数量: {N:,}")
        # 保存指纹到磁盘（供并行任务使用）
        np.save(FINGERPRINT_PATH, fingerprints)

        # ======================
        # (2) MinHash + LSH 分桶
        # ======================

        # ======================
        # Minhash+LSH参数设置
        # ======================
        # 1.MinHash参数设置 #
        # MH_K：签名长度：平衡精度与内存（k=512 时 MSE≈0.001，为准确性要求）
        MH_K = 512

        # LSH参数设置 #
        # LSH_BANDS：band 数量 b：高 recall 需要更多 band
        # LSH_ROWS：每 band 行数 r：b*r = 512
        # USE_MULTI_PROBE：启用 Multi-probe 提升 recall（计算开销 +1.5×，值得）
        # 动态 LSH 参数设置（根据 N 自适应调整，避免小数据桶爆炸）
        # get_lsh_params 函数已经移到前面


        # 调用自适应参数设置
        LSH_BANDS, LSH_ROWS, USE_MULTI_PROBE = get_lsh_params(N, MH_K=MH_K)

        # 打印参数
        print(f"🔧 Minhash参数: N={N:,} → Signature_Length={MH_K}")
        print(f"🔧 动态 LSH 参数: N={N:,} → bands={LSH_BANDS}, rows={LSH_ROWS}, multi_probe={USE_MULTI_PROBE}")


        # Minhash+LSH流程（调用自建模块）
        buckets, mh_signatures = minhash_lsh_pipeline(
            fingerprints=fingerprints,
            cid_list=cid_list,
            k_mh=MH_K,
            n_bands=LSH_BANDS,
            rows_per_band=LSH_ROWS,
            multi_probe=USE_MULTI_PROBE,
            seed=RANDOM_SEED_LOCAL
        )

        # 构建 molecule → buckets 映射（用于 LSH-guided FPS）
        molecule_to_buckets = defaultdict(list)
        for bucket_id, indices in buckets.items():
            for idx in indices:
                molecule_to_buckets[idx].append(bucket_id)
        molecule_to_buckets = dict(molecule_to_buckets)  # 转为普通 dict

        # 保存 LSH 结果
        np.save(os.path.join(dirs["lsh"], "mh_signatures.npy"), mh_signatures)
        bucket_info = {k: len(v) for k, v in buckets.items()}
        pd.DataFrame(list(bucket_info.items()), columns=["bucket_id", "size"]).to_csv(
            os.path.join(dirs["lsh"], "bucket_sizes.tsv"), sep="\t", index=False
        )


        # ======================
        # (3) 桶内 CLARANS 聚类（支持多进程并行）
        # ======================

        # 预先统计将运行 CLARANS 的桶数量(方便用户估计运行时间)
        total_buckets = len(buckets)
        non_empty_buckets = sum(1 for indices in buckets.values() if len(indices) > 0)
        clarans_eligible_buckets = sum(1 for indices in buckets.values() if len(indices) >= K_CLUSTERS)

        print(f"📊 LSH 桶统计: 总桶数={total_buckets}, 非空桶={non_empty_buckets}, 将运行 CLARANS 的桶数={clarans_eligible_buckets}")
        if clarans_eligible_buckets == 0:
            print("⚠️ 无桶满足 CLARANS 运行条件（所有桶大小 < K_CLUSTERS），将全部视为单簇。")


        # 准备并行任务列表
        tasks = [(bucket_id, indices, FINGERPRINT_PATH, K_CLUSTERS, RANDOM_SEED_LOCAL) 
                for bucket_id, indices in buckets.items()]

        all_clusters = []
        all_medoid_indices = []

        # 根据 CLARANS_MAX_WORKERS 决定是否并行
        if CLARANS_MAX_WORKERS <= 1:
            # 串行模式
            print("✅ 串行运行 CLARANS（CLARANS_MAX_WORKERS=1）...")
            pbar = tqdm(total=len(tasks), desc="Buckets processed", unit="bucket")
            for task in tasks:
                bucket_id = task[0]
                pbar.set_postfix({"Current": str(bucket_id)})  # 动态显示当前桶ID
                result = _process_single_bucket_clarans(task)
                all_clusters.extend(result["clusters"])
                all_medoid_indices.extend(result["medoids"])
                pbar.update(1)
            pbar.close()
        else:
            # 并行模式
            print("✅ 并行运行 CLARANS（CLARANS_MAX_WORKERS>1）...")
            from concurrent.futures import ProcessPoolExecutor, as_completed
            import multiprocessing
            
            actual_workers = min(CLARANS_MAX_WORKERS, len(tasks), multiprocessing.cpu_count())
            print(f"✅ 并行运行 CLARANS（使用 {actual_workers} 个 CPU 核心）...")
            
            with ProcessPoolExecutor(max_workers=actual_workers) as executor:
                futures = [executor.submit(_process_single_bucket_clarans, task) for task in tasks]
                # 使用 tqdm 包装 as_completed，显示完成数量
                for future in tqdm(as_completed(futures), total=len(futures), desc="Completed buckets (parallel)", unit="bucket"):
                    result = future.result()
                    all_clusters.extend(result["clusters"])
                    all_medoid_indices.extend(result["medoids"])



        print(f"  → 共生成 {len(all_clusters)} 个局部簇")

        # 保存中间结果
        with open(os.path.join(dirs["clarans"], "all_clusters.pkl"), "wb") as f:
            pickle.dump(all_clusters, f)
        np.save(os.path.join(dirs["clarans"], "all_medoid_indices.npy"), np.array(all_medoid_indices))



        # ======================
        # (4) 全局校正：超簇合并（动态阈值）
        # ======================
        print("✅ 超簇合并（基于 medoid 精确 Tanimoto 相似性，动态阈值）...")
        M = len(all_medoid_indices)

        # ALPHA_SD策略系数动态计算：基于尾部分布密度比的自适应计算：已经转移到预定义函数部分


        # 超簇合并流程
        if M <= 1:
            super_medoids = all_medoid_indices
            print("  → 仅1个或0个 medoid，跳过合并。")
        else:
            # 计算 medoid 间精确 Jaccard 距离矩阵
            medoid_fps = fingerprints[all_medoid_indices]
            from scipy.spatial.distance import pdist, squareform
            medoid_jac_vec = pdist(medoid_fps, metric='jaccard')
            medoid_jac_mat = squareform(medoid_jac_vec)
            np.fill_diagonal(medoid_jac_mat, 0.0)
            medoid_jac_mat = np.clip(medoid_jac_mat, 0.0, 1.0)
            
            # 转换为 Tanimoto 相似性矩阵（Tanimoto = 1 - Jaccard）
            medoid_sim_mat = 1.0 - medoid_jac_mat
            # 取矩阵数据进行统计学指标计算，只取上三角（避免重复和对角线）
            i_upper = np.triu_indices_from(medoid_sim_mat, k=1)
            sim_vals = medoid_sim_mat[i_upper]


            # === 动态阈值计算：基于 medoid 间相似性分布的 Q3 + α·SD ===
            # 计算相似性分布阈值所需的统计学参数
            if len(sim_vals) == 0:
                MERGE_THRESHOLD_DYNAMIC = 0.0
            else:
                q3 = np.quantile(sim_vals, 0.75)
                median_sim = np.median(sim_vals)
                std_sim = np.std(sim_vals, ddof=1)
            
            # 自适应计算 alpha（前面预定义ALPHA_SD策略判断的函数，这里直接调用取值）
            ALPHA_SD = adaptive_alpha_from_tail_density(sim_vals, q3, std_sim, min_alpha=0.625, max_alpha=1.6)  
            # 上面的ALPHA_SD这里采用保守的取值(以1乘以或除以0.625而不是0.5作为值域)人为指定更小的值域范围,避免过合并.
            MERGE_THRESHOLD_DYNAMIC = q3 + ALPHA_SD * std_sim
            MERGE_THRESHOLD_DYNAMIC = min(0.95, max(0.1, MERGE_THRESHOLD_DYNAMIC))

            print(f"  📊 Medoid 点间 Tanimoto相似性 分布: 中位数={median_sim:.4f}, Q3={q3:.4f}, SD={std_sim:.4f}")
            print(f"  🔧 自适应 α = {ALPHA_SD:.2f} → 阈值 = Q3 + α×SD = {MERGE_THRESHOLD_DYNAMIC:.4f}")

            # === 贪心合并：若 Tanimoto 相似性 ≥ 动态阈值，则合并 ===
            merged = np.full(M, -1, dtype=int)  # -1 表示未分配
            cluster_id = 0
            for i in range(M):
                if merged[i] != -1:
                    continue
                # 创建新超簇
                merged[i] = cluster_id
                # 查找所有与 i 相似性 ≥ 阈值的未合并 medoid
                for j in range(i + 1, M):
                    if merged[j] == -1 and medoid_sim_mat[i, j] >= MERGE_THRESHOLD_DYNAMIC:
                        merged[j] = cluster_id
                cluster_id += 1

            # 为每个超簇选择代表 medoid（选第一个出现的）
            super_medoids = []
            for cid in range(cluster_id):
                members = np.where(merged == cid)[0]
                rep_idx = members[0]  # 选择索引最小的作为代表
                super_medoids.append(all_medoid_indices[rep_idx])
            
            print(f"  → 合并前 medoid 数: {M}, 合并后超簇数: {len(super_medoids)}")

        # 保存超簇结果
        np.save(os.path.join(dirs["adj"], "super_medoids.npy"), np.array(super_medoids))


        # ======================
        # (5) PAM 精炼（得到最终 k 个簇）
        # ======================
        print("✅ PAM 精炼（输出 exactly k 个簇）...")

        super_medoids = np.array(super_medoids)
        M_final = len(super_medoids)

        # 情况 1: 超簇数 ≥ k → 在超簇 medoid 子集上运行 PAM
        if M_final >= K_CLUSTERS:
            # 提取超簇 medoid 对应的指纹
            super_fps = fingerprints[super_medoids]
            
            # 计算 Jaccard 距离矩阵（仅超簇 medoid 之间）
            from scipy.spatial.distance import pdist, squareform
            super_dist_vec = pdist(super_fps, metric='jaccard')
            super_dist_mat = squareform(super_dist_vec)
            np.fill_diagonal(super_dist_mat, 0.0)
            super_dist_mat = np.clip(super_dist_mat, 0.0, 1.0)
            
            # 使用 sklearn_extra 的 KMedoids (PAM 模式)
            from sklearn_extra.cluster import KMedoids
            pam_model = KMedoids(
                n_clusters=K_CLUSTERS,
                metric="precomputed",
                method="pam",              # ← 关键：启用原始 PAM 算法（非 fasterpam）
                init="heuristic",          # BUILD 阶段使用贪心初始化（经典 PAM）
                max_iter=10000,            # 允许充分 SWAP 迭代
                random_state=RANDOM_SEED_LOCAL
            )
            _ = pam_model.fit(super_dist_mat)  # fit 即可，无需 predict
            selected_super_indices = pam_model.medoid_indices_  # 在 [0, M_final) 中的索引
            final_medoid_indices = super_medoids[selected_super_indices]

        # 情况 2: 超簇数 < k → 必须从全集补充点以达到 k 个
        else:
            print(f"⚠️ 超簇数 ({M_final}) < 目标簇数 ({K_CLUSTERS})，正在使用 LSH-guided 近似多样性采样补充 {K_CLUSTERS - M_final} 个代表性点...")
            
            # === LSH-guided FPS 关键步骤 ===
            # Step 1: 找出被现有 medoid 覆盖的桶
            covered_buckets = set()
            for midx in super_medoids:
                if midx in molecule_to_buckets:
                    covered_buckets.update(molecule_to_buckets[midx])
            
            # Step 2: 构建候选池 = 未被覆盖的桶内所有分子
            candidate_pool = set()
            for bucket_id, indices in buckets.items():
                if bucket_id not in covered_buckets:
                    candidate_pool.update(indices)
            candidate_pool = np.array(list(candidate_pool))
            
            # Step 3: 若候选池过大，随机降采样（保障效率）
            MAX_CANDIDATE_SIZE = 50000
            if len(candidate_pool) > MAX_CANDIDATE_SIZE:
                np.random.seed(RANDOM_SEED_LOCAL)
                candidate_pool = np.random.choice(candidate_pool, size=MAX_CANDIDATE_SIZE, replace=False)
            
            # Step 4: 在候选池上运行精确 Max-Min（规模已可控）
            remaining = K_CLUSTERS - M_final
            final_medoid_list = super_medoids.tolist()
            current_candidates = candidate_pool.copy()
            
            for _ in range(remaining):
                if len(current_candidates) == 0:
                    # 极端情况：候选耗尽，回退到全集随机（应极罕见）
                    fallback = np.setdiff1d(np.arange(N), final_medoid_list)
                    if RANDOM_SEED_LOCAL is not None: # 保护性设置随机
                        np.random.seed(RANDOM_SEED_LOCAL)
                    else:
                        np.random.seed(42)
                    next_idx = np.random.choice(fallback, size=1)[0]
                    final_medoid_list.append(next_idx)
                    break
                    
                # 计算当前候选到已有 medoid 的最小 Jaccard 距离
                current_medoid_fps = fingerprints[final_medoid_list]
                candidate_fps = fingerprints[current_candidates]
                
                dists = np.zeros((len(current_candidates), len(final_medoid_list)))
                for j, midx in enumerate(final_medoid_list):
                    bit_diff = np.bitwise_xor(candidate_fps, fingerprints[midx])
                    bit_sum = np.bitwise_or(candidate_fps, fingerprints[midx])
                    jaccard = np.sum(bit_diff, axis=1) / np.sum(bit_sum, axis=1)
                    dists[:, j] = jaccard
                
                min_dists = np.min(dists, axis=1)
                next_idx = current_candidates[np.argmax(min_dists)]
                final_medoid_list.append(next_idx)
                current_candidates = current_candidates[current_candidates != next_idx]
            
            final_medoid_indices = np.array(final_medoid_list)

        # 保存最终 medoid
        np.save(os.path.join(dirs["pam"], "final_medoid_indices.npy"), final_medoid_indices)
        final_medoid_cid = [cid_list[i] for i in final_medoid_indices]
        pd.DataFrame({"medoid_CID": final_medoid_cid}).to_csv(
            os.path.join(dirs["pam"], "final_medoids.tsv"), sep="\t", index=False
        )

        # ======================
        # (6) UMAP 可视化（调用封装函数）
        # ======================
        print("✅ 调用 UMAP 可视化模块...")
        run_umap_visualization(
            fingerprints=fingerprints,
            cid_list=cid_list,
            umap_dir=dirs["umap"],
            sample_size=UMAP_SAMPLE_SIZE,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            spread=UMAP_SPREAD,
            random_state=RANDOM_SEED_LOCAL
        )

        # ======================
        # (7) 汇总结果
        # ======================
        shutil.copy(
            os.path.join(dirs["pam"], "final_medoids.tsv"),
            os.path.join(dirs["result"], "final_representative_chemicals.tsv")
        )
        shutil.copy(
            os.path.join(dirs["umap"], "umap_sample.tsv"),
            os.path.join(dirs["result"], "umap_visualization_sample.tsv")
        )

        print("\n✅ 步骤 5C 完成！")
        print(f"  最终代表化学品 (k={K_CLUSTERS}):")
        for idx, cid in final_medoid_cid:
            print(f"    - Cluster {idx+1}: {cid}")
        print(f"  结果目录: {dirs['result']}")

# ======================
# 程序入口
# ======================
if __name__ == "__main__":
    main()