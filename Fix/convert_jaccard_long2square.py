#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
临时脚本：将长格式Jaccard距离矩阵转换为方阵格式
用途：当chem_prepare.py生成的Jaccard距离矩阵文件N较大（大于内存保护阈值），导致方阵文件未生成时，可用此脚本补充方阵文件。
输入：./4_distance/Jaccard_longdata.tsv
输出：./4_distance/Jaccard.tsv（方阵格式）
"""

import pandas as pd
import numpy as np
import os

def convert_long_to_square_matrix():
    """
    将长格式距离矩阵转换为方阵格式
    """
    # 输入和输出文件路径
    input_file = "./4_distance/Jaccard_longdata.tsv"
    output_file = "./4_distance/Jaccard.tsv"
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"输入文件不存在: {input_file}")
    
    print("✅ 正在读取长格式Jaccard距离矩阵...")
    # 读取长格式数据
    df_long = pd.read_csv(input_file, sep="\t")
    
    # 获取所有唯一的chemical ID
    all_chemicals = sorted(set(df_long['chemicalA'].tolist() + df_long['chemicalB'].tolist()))
    n_chemicals = len(all_chemicals)
    print(f"  共找到 {n_chemicals} 个唯一化学物质")
    
    # 创建chemical到索引的映射
    chem_to_idx = {chem: idx for idx, chem in enumerate(all_chemicals)}
    
    # 初始化距离矩阵（对角线为0，其余为0，后续会被填充）
    distance_matrix = np.zeros((n_chemicals, n_chemicals), dtype=np.float64)
    
    print("✅ 正在构建方阵...")
    # 填充距离矩阵
    for _, row in df_long.iterrows():
        i = chem_to_idx[row['chemicalA']]
        j = chem_to_idx[row['chemicalB']]
        distance_matrix[i, j] = row['Jaccard']
        distance_matrix[j, i] = row['Jaccard']  # 确保对称性
    
    # 创建DataFrame并设置行列名
    df_square = pd.DataFrame(
        distance_matrix,
        index=all_chemicals,
        columns=all_chemicals
    )
    
    # 保存为TSV文件
    print(f"✅ 正在保存方阵到 {output_file}...")
    df_square.to_csv(output_file, sep="\t", float_format="%.10f")
    
    print("✅ 转换完成！")
    print(f"  方阵尺寸: {n_chemicals} x {n_chemicals}")
    print(f"  输出文件: {output_file}")

if __name__ == "__main__":
    convert_long_to_square_matrix()