# -*- coding: utf-8 -*-

"""
CID/CAS 化学品信息查询与分析全流程脚本
依赖环境: chem_cluster (Python 3.10 + RDKit + PubChemPy + pandas + scipy)
运行前请确保: conda activate chem_cluster
"""

import os
import pandas as pd
import pubchempy as pcp
import time
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.spatial.distance import pdist, squareform
import csv
import argparse  # 用于命令行参数解析（--start参数的读取模块）
import urllib.error  # 用于第一步捕获具体的网络错误



# ==================== 全局参数配置（用于多进程子函数）====================
# 摩根分子指纹参数 默认ECFP4的Radius=2，fpsize=2048，不建议修改。
RADIUS = 2
FPSIZE = 2048
# ==================== 全局常量 ====================
# 第一步工程参数
SLEEP_CHEMINFO = 1          # 所有 PubChem 查询后的基础 sleep 时间（秒）
FAIL_PER_LOG = 1            # 失败日志写入粒度（固定为1，每次失败立即写入）
MAX_RETRIES = 30            # 对每一条记录的最大尝试次数
# 第二步工程参数
BATCH_SIZE_MORGAN = 100      # 每个任务处理500个SMILES（可调）
MAX_WORKERS_MORGAN = 72       # 第二步最大并行进程数 (不能超过设备最大核数)
# 第三步工程参数
CHUNK_SIZE_TANIMOTO = 500   # 每个子任务处理的摩根分子指纹数量
MAX_WORKERS_TANIMOTO = 72   # 第三步最大并行进程数
# 第四步工程参数
CHUNK_SIZE_JACCARD = 1000   # 每个小文件处理的Tanimoto记录数量
MAX_WORKERS_JACCARD = 72    # 第四步最大并行进程数


# ==================== 多进程子函数配置（用于第2-4步加速） =====================
def process_smiles_batch(args):
    """
    处理一批 (cid, smiles) 对，并将结果直接写入临时文件。
    args: tuple of (task_id, rows, tmp_output_dir)
        - task_id: int, 任务的唯一ID
        - rows: list of (cid, smiles, original_row_dict)
        - tmp_output_dir: str, 临时文件输出目录
    返回: (task_id, path_to_temp_file, list_of_invalid_records)
    注意：此函数必须定义在全局作用域。
    """
    import os
    import pandas as pd
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    task_id, rows, tmp_output_dir = args
    morgan_gen = GetMorganGenerator(radius=RADIUS, fpSize=FPSIZE)
    invalid_records = []
    
    # 准备有效行的数据
    rows_with_fp = []
    
    for cid, smiles, original_row in rows:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                invalid_records.append((cid, smiles, "MolFromSmiles returned None"))
                continue

            fp = morgan_gen.GetFingerprint(mol)
            fp_array = np.array(fp.ToList(), dtype=np.int8)
            
            # 构建包含指纹的行
            row_dict = original_row.copy()
            for i in range(FPSIZE):
                row_dict[f"mfp_{i}"] = int(fp_array[i])
            rows_with_fp.append(row_dict)

        except Exception as e:
            invalid_records.append((cid, smiles, str(e)))
            continue

    # --- 每个任务写入自己的临时文件 ---
    temp_file = os.path.join(tmp_output_dir, f"temp_mfp_task_{task_id:06d}.tsv")
    if rows_with_fp:
        df_batch = pd.DataFrame(rows_with_fp)
        df_batch.to_csv(temp_file, sep='\t', index=False)
    else:
        temp_file = None
    
    return task_id, temp_file, invalid_records


def calculate_tanimoto_chunk(args):
    """
    计算一个Tanimoto相似性数据块。
    args: (task_id, start_i, end_i, cid_list, fingerprint_matrix, tmp_output_dir)
    返回: (task_id, path_to_temp_file)
    """
    import os
    import numpy as np
    import csv

    task_id, start_i, end_i, cid_list, fingerprint_matrix, tmp_output_dir = args
    N = len(cid_list)
    records = []

    for i in range(start_i, end_i):
        # 计算化合物 i 与 [i, N) 的相似性
        fp_i = fingerprint_matrix[i:i+1]
        fp_js = fingerprint_matrix[i:N]
        
        a = np.sum(fp_i)
        b = np.sum(fp_js, axis=1)
        c = np.dot(fp_i, fp_js.T).flatten()
        tanimoto_sim = c / (a + b - c + 1e-10)
        tanimoto_sim[0] = 1.0  # 对角线修正
        
        for idx, j in enumerate(range(i, N)):
            records.append([cid_list[i], cid_list[j], float(tanimoto_sim[idx])])
    
    # 写入临时文件
    if records:
        temp_file = os.path.join(tmp_output_dir, f"temp_tanimoto_task_{task_id:06d}.tsv")
        with open(temp_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter='\t')
            writer.writerows(records)
        return task_id, temp_file
    else:
        return task_id, None


def calculate_jaccard_chunk(args):
    """
    计算一个Jaccard距离数据块。
    args: (task_id, start_row, end_row, tanimoto_long_file, tmp_output_dir)
    返回: (task_id, path_to_temp_file)
    """
    import os
    import pandas as pd

    task_id, start_row, end_row, tanimoto_long_file, tmp_output_dir = args
    # 读取Tanimoto长数据的一个分块
    df_tanimoto_chunk = pd.read_csv(
        tanimoto_long_file,
        sep="\t",
        skiprows=range(1, start_row+1), # 跳过表头和前start_row行
        nrows=end_row - start_row,
        dtype={"chemicalA": str, "chemicalB": str}
    )
    
    # 执行核心计算：Jaccard = 1 - Tanimoto
    df_tanimoto_chunk["Jaccard"] = 1.0 - df_tanimoto_chunk["Tanimoto"]
    df_jaccard_long = df_tanimoto_chunk[["chemicalA", "chemicalB", "Jaccard"]]
    
    # 写入临时文件
    if not df_jaccard_long.empty:
        temp_file = os.path.join(tmp_output_dir, f"temp_jaccard_task_{task_id:06d}.tsv")
        df_jaccard_long.to_csv(temp_file, sep="\t", index=False, float_format="%.10f")
        return task_id, temp_file
    else:
        return task_id, None


# 步骤4用于处理预分割的小文件
def calculate_jaccard_from_chunk_file(args):
    """
    计算一个Jaccard距离数据块（从预分割的小文件读取）。
    args: (task_id, chunk_file_path, tmp_output_dir)
    返回: (task_id, path_to_temp_file)
    """
    import os
    import pandas as pd

    task_id, chunk_file_path, tmp_output_dir = args
    df = pd.read_csv(chunk_file_path, sep="\t", dtype={"chemicalA": str, "chemicalB": str})
    df["Jaccard"] = 1.0 - df["Tanimoto"]
    df_jaccard = df[["chemicalA", "chemicalB", "Jaccard"]]
    
    if not df_jaccard.empty:
        temp_file = os.path.join(tmp_output_dir, f"temp_jaccard_task_{task_id:06d}.tsv")
        df_jaccard.to_csv(temp_file, sep="\t", index=False, float_format="%.10f")
        return task_id, temp_file
    else:
        return task_id, None


# ==================== 第一步：基于CID查询化合物信息 ====================
def step_1_query_by_cid():
    """
    CID 化学品信息查询脚本（流式写入版，避免内存溢出）
    """
    output_dir = "./1_searchinfo"
    os.makedirs(output_dir, exist_ok=True)

    input_file = "CID_list.csv"
    df_input = pd.read_csv(input_file, header=0, dtype=str)
    cid_list = df_input.iloc[:, 0].fillna("").astype(str).tolist()

    full_output = os.path.join(output_dir, "cheminfo.tsv")
    valid_output = os.path.join(output_dir, "cheminfo_valid.tsv")
    failed_output = os.path.join(output_dir, "cheminfo_failed_cid.tsv")  # 新增失败记录文件

    header = ["CID", "return", "Synonym", "Name", "Formula", "SMILES"]

    # 初始化输出文件
    with open(full_output, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f, delimiter='\t').writerow(header)
    with open(valid_output, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f, delimiter='\t').writerow(header)
    with open(failed_output, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f, delimiter='\t').writerow(["CID", "Error_Code"])

    valid_count = 0
    current_cid = None  # 用于 Ctrl+C 中断时记录

    def log_failure(cid, error_code):
        """每次失败立即写入并关闭文件"""
        with open(failed_output, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f, delimiter='\t').writerow([cid, error_code])

    try:
        for cid_str in tqdm(cid_list, desc="Querying PubChem by CID"):
            current_cid = cid_str
            cid_clean = cid_str.strip()
            entry = [cid_str, "0", "", "", "", ""]

            if cid_clean == "" or cid_clean.lower() in ["0", "nan", "null"]:
                with open(full_output, 'a', newline='', encoding='utf-8') as f:
                    csv.writer(f, delimiter='\t').writerow(entry)
                log_failure(cid_str, "INVALID_INPUT_EmptyOrZero")  # 记录无效输入
                time.sleep(SLEEP_CHEMINFO)
                continue

            # 引入重试逻辑 ---
            max_retries = 30
            success = False

            for attempt in range(max_retries + 1):
                try:
                    cid_int = int(cid_clean)
                    c = pcp.Compound.from_cid(cid_int)

                    name = c.iupac_name if c.iupac_name else (c.synonyms[0] if c.synonyms else "")
                    formula = c.molecular_formula if c.molecular_formula else ""
                    smiles = c.connectivity_smiles if c.connectivity_smiles else ""

                    synonyms = ""
                    if hasattr(c, 'synonyms') and c.synonyms:
                        valid_synonyms = [str(x).strip() for x in c.synonyms if x]
                        synonyms = "; ".join(valid_synonyms)

                    return_flag = "1" if smiles else "0"
                    entry = [cid_str, return_flag, synonyms, name, formula, smiles]

                    with open(full_output, 'a', newline='', encoding='utf-8') as f:
                        csv.writer(f, delimiter='\t').writerow(entry)
                    if return_flag == "1":
                        with open(valid_output, 'a', newline='', encoding='utf-8') as f:
                            csv.writer(f, delimiter='\t').writerow(entry)
                        valid_count += 1
                    else:
                        log_failure(cid_str, "NO_SMILES_Returned")  # 记录无SMILES返回

                    success = True
                    time.sleep(SLEEP_CHEMINFO)
                    break

                except (urllib.error.HTTPError, urllib.error.URLError, pcp.PubChemHTTPError) as e:
                    error_code = "UNKNOWN_NETWORK_ERROR"
                    if hasattr(e, 'code'):
                        if e.code == 400:
                            error_code = "400_PUGREST.BadRequest"
                        elif e.code == 404:
                            error_code = "404_PUGREST.NotFound"
                        elif e.code == 405:
                            error_code = "405_PUGREST.NotAllowed"
                        elif e.code == 500:
                            error_code = "500_PUGREST.ServerError"
                        elif e.code == 501:
                            error_code = "501_PUGREST.Unimplemented"
                        elif e.code == 503:
                            error_code = "503_PUGREST.ServerBusy"
                        elif e.code == 504:
                            error_code = "504_PUGREST.Timeout"
                    
                    if attempt < max_retries:
                        # 修改重试等待时间：1, 5, 10, 15, 20, ... 秒
                        if attempt == 0:
                            retry_delay = SLEEP_CHEMINFO
                        else:
                            retry_delay = min(5 * attempt, 60)  # 最大不超过60秒
                        print(f"\n⚠️  CID {cid_clean} 请求失败 (尝试 {attempt+1}/{max_retries+1}): {e}. 等待 {retry_delay} 秒后重试...")
                        time.sleep(retry_delay)
                    else:
                        print(f"\n❌ CID {cid_clean} 请求失败，已达到最大重试次数。记录为失败。")
                        with open(full_output, 'a', newline='', encoding='utf-8') as f:
                            csv.writer(f, delimiter='\t').writerow(entry)
                        log_failure(cid_str, error_code)  # 记录最终失败原因
                        time.sleep(SLEEP_CHEMINFO)
                        break

                except ValueError as e:
                    # 处理无法转换为整数的CID
                    print(f"\n❌ CID {cid_clean} 无效（无法转换为整数）: {e}. 记录为失败。")
                    with open(full_output, 'a', newline='', encoding='utf-8') as f:
                        csv.writer(f, delimiter='\t').writerow(entry)
                    log_failure(cid_str, "INVALID_CID_NotInteger")
                    time.sleep(SLEEP_CHEMINFO)
                    break

                except Exception as e:
                    print(f"\n❌ CID {cid_clean} 发生未知错误: {e}. 记录为失败。")
                    with open(full_output, 'a', newline='', encoding='utf-8') as f:
                        csv.writer(f, delimiter='\t').writerow(entry)
                    log_failure(cid_str, f"UNKNOWN_ERROR_{str(e)[:50]}")  # 记录未知错误
                    time.sleep(SLEEP_CHEMINFO)
                    break

    except KeyboardInterrupt:
        print("\n⚠️  用户中断 (Ctrl+C)，正在保存当前 CID 失败记录...")
        if current_cid is not None:
            log_failure(current_cid, "INTERRUPTED_BY_USER")
        raise

    # 读取 valid 文件进行去重（数据量已大幅减少，安全）
    df_valid = pd.read_csv(valid_output, sep="\t", dtype=str)
    df_valid_unique = df_valid.drop_duplicates(subset=["CID"], keep="first").reset_index(drop=True)

    unique_output = os.path.join(output_dir, "cheminfo_valid_unique.tsv")
    df_valid_unique.to_csv(unique_output, sep="\t", index=False, na_rep="")

    print(f"  去重后有效记录数: {len(df_valid_unique)}")
    print(f"  唯一有效数据保存至: {unique_output}")
    print(f"  失败记录保存至: {failed_output}")
    print(f"\n✅ 查询完成！")
    print(f"  总输入 CID 数: {len(cid_list)}")
    print(f"  有效记录数 (return=1): {valid_count}")
    print(f"  完整结果保存至: {full_output}")
    print(f"  有效数据保存至: {valid_output}")

    return unique_output


# ==================== 第一步：基于CAS查询化合物信息 (以CID为唯一标识符) ====================
def step_1_query_by_cas():
    """
    CAS 化学品信息查询脚本（流式写入版，避免内存溢出）
    """
    output_dir = "./1_searchinfo"
    os.makedirs(output_dir, exist_ok=True)

    input_file = "CAS_list.csv"
    df_input = pd.read_csv(input_file, header=0, dtype=str)
    cas_col = df_input.columns[0]
    cas_list = df_input[cas_col].fillna("").astype(str).tolist()

    full_output = os.path.join(output_dir, "cheminfo.tsv")
    valid_output = os.path.join(output_dir, "cheminfo_valid.tsv")
    failed_output = os.path.join(output_dir, "cheminfo_failed_cas.tsv")  # 新增失败记录文件

    header = ["CID", "return", "Synonym", "Name", "Formula", "SMILES"]

    with open(full_output, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f, delimiter='\t').writerow(header)
    with open(valid_output, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f, delimiter='\t').writerow(header)
    with open(failed_output, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f, delimiter='\t').writerow(["CAS", "Error_Code"])

    valid_count = 0
    current_cas = None

    def log_failure(cas, error_code):
        with open(failed_output, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f, delimiter='\t').writerow([cas, error_code])

    try:
        for cas_str in tqdm(cas_list, desc="Querying PubChem"):
            current_cas = cas_str
            cas_clean = cas_str.strip()
            entry = ["", "0", "", "", "", ""]

            if cas_clean == "" or cas_clean.lower() in ["0", "nan", "null"]:
                with open(full_output, 'a', newline='', encoding='utf-8') as f:
                    csv.writer(f, delimiter='\t').writerow(entry)
                log_failure(cas_str, "INVALID_INPUT_EmptyOrZero")  # 记录无效输入
                time.sleep(SLEEP_CHEMINFO)
                continue

            # 引入重试逻辑 ---
            max_retries = 30
            success = False

            for attempt in range(max_retries + 1):
                try:
                    cids = pcp.get_cids(cas_clean, namespace='name')
                    if not cids:
                        with open(full_output, 'a', newline='', encoding='utf-8') as f:
                            csv.writer(f, delimiter='\t').writerow(entry)
                        log_failure(cas_str, "404_PUGREST.NotFound")  # 记录未找到
                        time.sleep(SLEEP_CHEMINFO)
                        success = True
                        break

                    cid_int = cids[0]
                    c = pcp.Compound.from_cid(cid_int)

                    name = c.iupac_name if c.iupac_name else (c.synonyms[0] if c.synonyms else "")
                    formula = c.molecular_formula if c.molecular_formula else ""
                    smiles = c.connectivity_smiles if c.connectivity_smiles else ""

                    synonyms = ""
                    if hasattr(c, 'synonyms') and c.synonyms:
                        valid_synonyms = [str(x).strip() for x in c.synonyms if x]
                        synonyms = "; ".join(valid_synonyms)

                    return_flag = "1" if smiles else "0"
                    entry = [str(cid_int), return_flag, synonyms, name, formula, smiles]

                    with open(full_output, 'a', newline='', encoding='utf-8') as f:
                        csv.writer(f, delimiter='\t').writerow(entry)
                    if return_flag == "1":
                        with open(valid_output, 'a', newline='', encoding='utf-8') as f:
                            csv.writer(f, delimiter='\t').writerow(entry)
                        valid_count += 1
                    else:
                        log_failure(cas_str, "NO_SMILES_Returned")  # 记录无SMILES返回

                    success = True
                    time.sleep(SLEEP_CHEMINFO)
                    break

                except (urllib.error.HTTPError, urllib.error.URLError, pcp.PubChemHTTPError) as e:
                    error_code = "UNKNOWN_NETWORK_ERROR"
                    if hasattr(e, 'code'):
                        if e.code == 400:
                            error_code = "400_PUGREST.BadRequest"
                        elif e.code == 404:
                            error_code = "404_PUGREST.NotFound"
                        elif e.code == 405:
                            error_code = "405_PUGREST.NotAllowed"
                        elif e.code == 500:
                            error_code = "500_PUGREST.ServerError"
                        elif e.code == 501:
                            error_code = "501_PUGREST.Unimplemented"
                        elif e.code == 503:
                            error_code = "503_PUGREST.ServerBusy"
                        elif e.code == 504:
                            error_code = "504_PUGREST.Timeout"
                    
                    if attempt < max_retries:
                        if attempt == 0:
                            retry_delay = SLEEP_CHEMINFO
                        else:
                            retry_delay = min(5 * attempt, 60)
                        print(f"\n⚠️  CAS {cas_clean} 请求失败 (尝试 {attempt+1}/{max_retries+1}): {e}. 等待 {retry_delay} 秒后重试...")
                        time.sleep(retry_delay)
                    else:
                        print(f"\n❌ CAS {cas_clean} 请求失败，已达到最大重试次数。记录为失败。")
                        with open(full_output, 'a', newline='', encoding='utf-8') as f:
                            csv.writer(f, delimiter='\t').writerow(entry)
                        log_failure(cas_str, error_code)  # 记录最终失败原因
                        time.sleep(SLEEP_CHEMINFO)
                        break

                except Exception as e:
                    print(f"\n❌ CAS {cas_clean} 发生未知错误: {e}. 记录为失败。")
                    with open(full_output, 'a', newline='', encoding='utf-8') as f:
                        csv.writer(f, delimiter='\t').writerow(entry)
                    log_failure(cas_str, f"UNKNOWN_ERROR_{str(e)[:50]}")  # 记录未知错误
                    time.sleep(SLEEP_CHEMINFO)
                    break

    except KeyboardInterrupt:
        print("\n⚠️  用户中断 (Ctrl+C)，正在保存当前 CAS 失败记录...")
        if current_cas is not None:
            log_failure(current_cas, "INTERRUPTED_BY_USER")
        raise

    # 读取 valid 文件进行去重
    df_valid = pd.read_csv(valid_output, sep="\t", dtype=str)
    df_valid_unique = df_valid.drop_duplicates(subset=["CID"], keep="first").reset_index(drop=True)

    unique_output = os.path.join(output_dir, "cheminfo_valid_unique.tsv")
    df_valid_unique.to_csv(unique_output, sep="\t", index=False, na_rep="")

    print(f"  去重后有效记录数: {len(df_valid_unique)}")
    print(f"  唯一有效数据保存至: {unique_output}")
    print(f"  失败记录保存至: {failed_output}")
    print(f"\n✅ 查询完成！")
    print(f"  总输入 CAS 数: {len(cas_list)}")
    print(f"  有效记录数 (return=1): {valid_count}")
    print(f"  完整结果保存至: {full_output}")
    print(f"  有效数据保存至: {valid_output}")

    return unique_output


# ==================== 第二步：批量计算摩根分子指纹 ====================
def step_2_calculate_morgan_fingerprints(input_file):
    """
    第二步：计算摩根分子指纹（ECFP4）—— 支持大规模数据（>1亿）
    输入: ./1_searchinfo/cheminfo_valid_unique.tsv
    输出:
      - ./2_morganfingerprint/cheminfo_mfp_full.tsv   # 原始列 + 2048 个指纹位
      - ./2_morganfingerprint/cheminfo_mfp.tsv       # 精简表 (CID + 指纹)
      - ./2_morganfingerprint/invalid_smiles.log     # 无效 SMILES 日志
    特点:
      - 每个子任务独立写入临时文件，避免I/O瓶颈
      - 使用 MAX_WORKERS_MORGAN 个进程并行计算
      - 内存恒定，不随总样本量增长
    """

    output_dir = "./2_morganfingerprint"
    tmp_output_dir = os.path.join(output_dir, "tmp")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(tmp_output_dir, exist_ok=True)  # 创建临时目录

    print("正在读取输入文件...")
    df = pd.read_csv(input_file, sep="\t", dtype=str)
    total_input_count = len(df)
    print(f"共读取 {total_input_count} 条记录")

    full_output = os.path.join(output_dir, "cheminfo_mfp_full.tsv")
    invalid_log = os.path.join(output_dir, "invalid_smiles.log")

    # 清空无效日志
    open(invalid_log, 'w').close()

    # 准备输入批次
    all_rows = []
    for _, row in df.iterrows():
        cid = row["CID"]
        smiles = row["SMILES"]
        all_rows.append((cid, smiles, row.to_dict()))

    tasks = [all_rows[i:i + BATCH_SIZE_MORGAN] for i in range(0, len(all_rows), BATCH_SIZE_MORGAN)]
    total_tasks = len(tasks)
    print(f"共拆分为 {total_tasks} 个计算任务，每个任务处理约 {BATCH_SIZE_MORGAN} 个分子。")

    total_invalid = 0
    temp_files = []

    print(f"启动 {MAX_WORKERS_MORGAN} 个进程进行并行计算...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_MORGAN) as executor:
        # 提交所有任务
        future_to_task_id = {
            executor.submit(process_smiles_batch, (task_id, task, tmp_output_dir)): task_id 
            for task_id, task in enumerate(tasks)
        }
        
        # 使用 tqdm 追踪已完成的任务数，精确反映进度
        with tqdm(total=total_tasks, desc="Processing Morgan Fingerprint Tasks") as pbar:
            for future in as_completed(future_to_task_id):
                task_id, temp_file, invalid_records = future.result()

                # 处理无效记录
                if invalid_records:
                    with open(invalid_log, 'a') as f:
                        for cid, smi, reason in invalid_records:
                            f.write(f"{cid}\t{smi}\t{reason}\n")
                    total_invalid += len(invalid_records)

                if temp_file is not None:
                    temp_files.append(temp_file)
                
                pbar.update(1)  # 更新进度条

    # === 合并所有临时文件 ===
    print("正在合并所有临时结果文件...")
    if temp_files:
        # 读取第一个文件以获取header
        header_df = pd.read_csv(temp_files[0], sep='\t', nrows=0)
        header = '\t'.join(header_df.columns) + '\n'
        
        with open(full_output, 'w') as outfile:
            outfile.write(header)
            # 逐个追加内容（跳过表头）
            for temp_file in temp_files:
                with open(temp_file, 'r') as infile:
                    next(infile)  # 跳过表头
                    outfile.write(infile.read())
        
        # 计算总有效行数 (即文件总行数 - 1)
        total_valid = sum(1 for _ in open(full_output)) - 1
        
        # 删除临时文件以释放磁盘空间
        print("正在清理临时文件...")
        for f in temp_files:
            os.remove(f)
        os.rmdir(tmp_output_dir)  # 删除空的临时目录
        
    else:
        total_valid = 0

    print(f"\n✅ 摩根指纹计算完成！")
    print(f"  输入记录数: {total_input_count}")
    print(f"  成功生成指纹数: {total_valid}")
    print(f"  无效/跳过记录数: {total_invalid}")
    print(f"  完整结果已保存至: {full_output}")

    # === 第二阶段：从完整表提取精简表 ===
    print("\n正在从完整表提取精简表 (CID + 指纹)...")
    try:
        usecols = ["CID"] + [f"mfp_{i}" for i in range(FPSIZE)]
        df_minimal = pd.read_csv(full_output, sep="\t", usecols=usecols)
        minimal_output = os.path.join(output_dir, "cheminfo_mfp.tsv")
        df_minimal.to_csv(minimal_output, sep="\t", index=False)
        print(f"  精简表已保存至: {minimal_output}")
    except Exception as e:
        print(f"⚠️ 提取精简表失败: {e}")

    return os.path.join(output_dir, "cheminfo_mfp.tsv")



# ==================== 第三步：计算谷本相似性 ====================
def step_3_calculate_tanimoto_similarity(input_file):
    """
    第三步：计算 Tanimoto（谷本）相似性系数（并行临时文件版）
    输入: ./2_morganfingerprint/cheminfo_mfp.tsv
    输出:
      - ./3_Tanimoto/similaritymatrix_Tanimoto_longdata.tsv # long 格式
    特点:
      - 每个子任务独立写入临时文件
      - 使用 MAX_WORKERS_TANIMOTO 个进程并行计算
      - 内存恒定（通过分块任务实现）
    """

    output_dir = "./3_Tanimoto"
    tmp_output_dir = os.path.join(output_dir, "tmp")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(tmp_output_dir, exist_ok=True)

    # 读取指纹数据
    df = pd.read_csv(input_file, sep="\t")
    cid_list = df["CID"].tolist()
    fingerprint_matrix = df.drop(columns=["CID"]).values.astype(np.uint8)
    N = len(cid_list)
    print(f"✅ 共 {N} 个唯一化合物，开始并行计算 Tanimoto 相似性...")

    # 内存保护阈值
    if N > 100000:
        raise ValueError(
            f"化合物数量 N={N} 过大！完整Tanimoto矩阵计算复杂度为 O(N^2)，"
            f"预计将产生 {(N*(N+1)//2)/1e9:.2f} 100亿条记录，这在工程上不可行。"
            f"请先对数据进行降维或采样。"
        )

    long_output = os.path.join(output_dir, "similaritymatrix_Tanimoto_longdata.tsv")
    open(long_output, 'w').close() # 清空

    # 创建任务：每个任务负责从 start_i 到 end_i 的所有行
    tasks = []
    for start_i in range(0, N, CHUNK_SIZE_TANIMOTO):
        end_i = min(start_i + CHUNK_SIZE_TANIMOTO, N)
        tasks.append((start_i, end_i))

    total_tasks = len(tasks)
    print(f"共拆分为 {total_tasks} 个计算任务。")

    temp_files = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_TANIMOTO) as executor:
        future_to_task_id = {
            executor.submit(
                calculate_tanimoto_chunk, 
                (task_id, start_i, end_i, cid_list, fingerprint_matrix, tmp_output_dir)
            ): task_id 
            for task_id, (start_i, end_i) in enumerate(tasks)
        }
        
        with tqdm(total=total_tasks, desc="Computing Tanimoto Tasks") as pbar:
            for future in as_completed(future_to_task_id):
                task_id, temp_file = future.result()
                if temp_file is not None:
                    temp_files.append(temp_file)
                pbar.update(1)

    # 合并临时文件
    print("正在合并所有临时结果文件...")
    if temp_files:
        with open(long_output, 'w') as outfile:
            # 写入表头
            outfile.write("chemicalA\tchemicalB\tTanimoto\n")
            # 合并内容
            for temp_file in temp_files:
                with open(temp_file, 'r') as infile:
                    outfile.write(infile.read())
        
        # 清理
        for f in temp_files:
            os.remove(f)
        os.rmdir(tmp_output_dir)
    else:
        print("⚠️ 未生成任何有效结果。")

    total_pairs = sum(1 for _ in open(long_output)) - 1 # -1 for header
    print(f"\n✅ Tanimoto 相似性计算完成！")
    print(f"  化合物数量 N = {N}")
    print(f"  总相似性对数: {total_pairs}")
    print(f"  Long 格式保存至: {long_output}")

    return None, long_output


# ==================== 第四步：计算Jaccard距离矩阵 ====================
def step_4_calculate_jaccard_distance(tanimoto_long_file):
    """
    第四步：计算 Jaccard 距离矩阵（基于Tanimoto长数据流式版）
    输入: ./3_Tanimoto/similaritymatrix_Tanimoto_longdata.tsv
    输出:
      - ./4_distance/Jaccard.tsv             # N×N Jaccard 距离方阵（TSV）
      - ./4_distance/Jaccard_longdata.tsv    # long 格式：chemicalA, chemicalB, Jaccard

    说明:
      - 直接利用 Tanimoto 长数据计算 Jaccard = 1 - Tanimoto
      - 通过稀疏矩阵重建方阵，避免内存溢出
      - 适用于大规模数据（N > 100000）
      - 内存保护阈值（N <= 100000）
    """

    # 创建输出目录
    output_dir = "./4_distance"
    tmp_output_dir = os.path.join(output_dir, "tmp")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(tmp_output_dir, exist_ok=True)

    # 获取总行数 (不包含表头)
    total_rows = sum(1 for _ in open(tanimoto_long_file)) - 1
    print(f"✅ 共 {total_rows} 条Tanimoto记录，开始预分割文件...")

    # === 预分割 Tanimoto 文件 ===
    chunk_dir = os.path.join(os.path.dirname(tanimoto_long_file), "chunks")
    os.makedirs(chunk_dir, exist_ok=True)

    # 读取表头
    with open(tanimoto_long_file, 'r') as f:
        header = f.readline()

    # 分割文件
    chunk_files = []
    with open(tanimoto_long_file, 'r') as f:
        f.readline()  # 跳过表头
        chunk_id = 1
        while True:
            chunk_file = os.path.join(chunk_dir, f"chunk_{chunk_id:06d}.tsv")
            lines_written = 0
            with open(chunk_file, 'w') as out_f:
                out_f.write(header)  # 写入表头
                while lines_written < CHUNK_SIZE_JACCARD:
                    line = f.readline()
                    if not line:
                        break
                    out_f.write(line)
                    lines_written += 1
            if lines_written == 0:
                os.remove(chunk_file)  # 删除空文件
                break
            chunk_files.append(chunk_file)
            chunk_id += 1

    total_tasks = len(chunk_files)
    print(f"✅ 文件已分割为 {total_tasks} 个小文件，开始并行计算Jaccard距离...")

    # === 并行计算与写入临时文件 ===
    jaccard_long_output = os.path.join(output_dir, "Jaccard_longdata.tsv")
    open(jaccard_long_output, 'w').close()  # 清空

    temp_files = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_JACCARD) as executor:
        future_to_task_id = {
            executor.submit(
                calculate_jaccard_from_chunk_file,
                (task_id, chunk_file, tmp_output_dir)
            ): task_id
            for task_id, chunk_file in enumerate(chunk_files)
        }

        with tqdm(total=total_tasks, desc="Computing Jaccard Tasks") as pbar:
            for future in as_completed(future_to_task_id):
                task_id, temp_file = future.result()
                if temp_file is not None:
                    temp_files.append(temp_file)
                pbar.update(1)

    # 合并临时文件
    print("正在合并所有临时结果文件...")
    if temp_files:
        with open(jaccard_long_output, 'w') as outfile:
            # 写入表头
            outfile.write("chemicalA\tchemicalB\tJaccard\n")
            # 合并内容（跳过每个临时文件的表头）
            for temp_file in temp_files:
                with open(temp_file, 'r') as infile:
                    next(infile)  # 跳过表头
                    outfile.write(infile.read())
        # 清理临时文件
        for f in temp_files:
            os.remove(f)
        os.rmdir(tmp_output_dir)
    else:
        print("⚠️ 未生成任何有效结果。")

    # 清理分割的 chunk 文件
    for f in chunk_files:
        os.remove(f)
    os.rmdir(chunk_dir)

    # === 重建Jaccard距离方阵（使用稀疏矩阵）===
    df_jaccard_long = pd.read_csv(jaccard_long_output, sep="\t", dtype={"chemicalA": str, "chemicalB": str})
    
    # 获取唯一CID列表（保持顺序）
    all_cids = pd.concat([df_jaccard_long["chemicalA"], df_jaccard_long["chemicalB"]]).unique()
    cid_to_idx = {cid: idx for idx, cid in enumerate(all_cids)}
    N = len(all_cids)
    print(f"✅ 共 {N} 个化合物，开始从Jaccard长数据重建距离方阵...")

    from scipy.sparse import coo_matrix
    
    # 准备稀疏矩阵坐标
    rows = df_jaccard_long["chemicalA"].map(cid_to_idx).astype(int)
    cols = df_jaccard_long["chemicalB"].map(cid_to_idx).astype(int)
    data = df_jaccard_long["Jaccard"].values
    
    # 构建对称稀疏矩阵（上三角+对角线 → 完整矩阵）
    # 添加下三角部分（转置上三角）
    rows_full = np.concatenate([rows, cols])
    cols_full = np.concatenate([cols, rows])
    data_full = np.concatenate([data, data])
    
    # 创建COO矩阵并转换为密集矩阵（仅当N较小时）
    if N <= 100000:  # 内存安全阈值（可调整）
        jaccard_matrix = coo_matrix((data_full, (rows_full, cols_full)), shape=(N, N)).toarray()
        np.fill_diagonal(jaccard_matrix, 0.0)  # 确保对角线为0
        
        # 保存方阵
        df_square = pd.DataFrame(jaccard_matrix, index=all_cids, columns=all_cids)
        matrix_output = os.path.join(output_dir, "Jaccard.tsv")
        df_square.to_csv(matrix_output, sep="\t", float_format="%.10f")
        print(f"  距离方阵保存至: {matrix_output}")
    else:
        # 超大矩阵仅保存长数据（避免内存溢出，若N很大没有输出，可用临时修复脚本补充方阵文件）
        matrix_output = None
        print("  ⚠️ 化合物数量过大（N > 10,000），跳过方阵生成以节省内存")
        print("     请直接使用长数据文件进行后续分析")

    print(f"\n✅ Jaccard 距离计算完成！")
    print(f"  化合物数量 N = {N}")
    print(f"  Long 格式保存至: {jaccard_long_output}")
    print(f"  注：Jaccard ∈ [0, 1]，值越大表示结构越不相似")

    return matrix_output, jaccard_long_output



# ==================== 主流程 ====================
if __name__ == "__main__":
    # ===== 命令行--start参数解析 =====
    parser = argparse.ArgumentParser(description="化学品信息查询与相似性分析流程")
    parser.add_argument("--start", type=int, choices=[1, 2, 3, 4], default=1,
                        help="从第几步开始执行 (1=CID/CAS查询, 2=摩根指纹, 3=Tanimoto, 4=Jaccard). 默认: 1")
    args = parser.parse_args()
    start_step = args.start

    print(f"🚀 启动化学品分析流程，从第 {start_step} 步开始...\n")

    # ===== 步骤1：查询化合物信息 =====
    if start_step <= 1:
        has_cid = os.path.isfile("CID_list.csv")
        has_cas = os.path.isfile("CAS_list.csv")
        
        if has_cid and has_cas:
            raise FileNotFoundError("错误：CID_list.csv 和 CAS_list.csv 不能同时存在。请只保留其中一个文件。")
        elif not has_cid and not has_cas:
            raise FileNotFoundError("错误：未找到 CID_list.csv 或 CAS_list.csv 文件。")
        elif has_cid:
            query_mode = "CID"
        else:
            query_mode = "CAS"
        
        print(f"【步骤 1/4】正在通过 {query_mode} 查询 PubChem 获取化合物信息...")
        if query_mode == "CID":
            unique_output = step_1_query_by_cid()
        else:
            unique_output = step_1_query_by_cas()
        print("\n" + "="*60 + "\n")
    else:
        # 若跳过步骤1，则必须已有 cheminfo_valid_unique.tsv
        unique_output = "./1_searchinfo/cheminfo_valid_unique.tsv"
        if not os.path.isfile(unique_output):
            raise FileNotFoundError(f"错误：跳过步骤1，但所需文件不存在: {unique_output}")

    # ===== 步骤2：计算摩根指纹 =====
    if start_step <= 2:
        print("【步骤 2/4】正在计算摩根分子指纹 (ECFP4)...")
        mfp_output = step_2_calculate_morgan_fingerprints(unique_output)
        print("\n" + "="*60 + "\n")
    else:
        # 若跳过步骤2，则必须已有 cheminfo_mfp.tsv
        mfp_output = "./2_morganfingerprint/cheminfo_mfp.tsv"
        if not os.path.isfile(mfp_output):
            raise FileNotFoundError(f"错误：跳过步骤2，但所需文件不存在: {mfp_output}")

    # ===== 步骤3：计算 Tanimoto 相似性 =====
    if start_step <= 3:
        print("【步骤 3/4】正在计算 Tanimoto (谷本) 相似性矩阵...")
        _, tanimoto_long_path = step_3_calculate_tanimoto_similarity(mfp_output)
        print("\n" + "="*60 + "\n")
    else:
        # 若跳过步骤3，则必须已有 similaritymatrix_Tanimoto_longdata.tsv
        tanimoto_long_path = "./3_Tanimoto/similaritymatrix_Tanimoto_longdata.tsv"
        if not os.path.isfile(tanimoto_long_path):
            raise FileNotFoundError(f"错误：跳过步骤3，但所需文件不存在: {tanimoto_long_path}")

    # ===== 步骤4：计算 Jaccard 距离 =====
    if start_step <= 4:
        print("【步骤 4/4】正在计算 Jaccard 距离矩阵...")
        jaccard_outputs = step_4_calculate_jaccard_distance(tanimoto_long_path)
        print("\n" + "="*60 + "\n")
    else:
        # start_step 不可能 >4，此处仅为逻辑完整
        pass

    print("🎉 流程执行完毕！所有结果已按步骤保存至相应目录。")
    print("🎉 注意：N>100000时，仅需计算完第2步摩根分子指纹得到./2_morganfingerprint/cheminfo_mfp.tsv，即可参与到chem_cluster.py的聚类分析中，无需预计算距离矩阵")