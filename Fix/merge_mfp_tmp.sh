#!/bin/bash

# 定义输出目录和文件路径
OUTPUT_DIR="./2_morganfingerprint"
TMP_DIR="$OUTPUT_DIR/tmp"
FULL_OUTPUT="$OUTPUT_DIR/cheminfo_mfp_full.tsv"

# 检查临时目录是否存在
if [ ! -d "$TMP_DIR" ]; then
    echo "错误: 临时目录 $TMP_DIR 不存在。"
    exit 1
fi

# 检查临时目录是否为空
if [ -z "$(ls -A $TMP_DIR)" ]; then
    echo "警告: 临时目录 $TMP_DIR 为空。"
    exit 0
fi

echo "开始合并临时文件..."

# 获取第一个临时文件以提取表头
FIRST_FILE=$(find "$TMP_DIR" -name "temp_mfp_task_*.tsv" | head -n 1)
if [ -z "$FIRST_FILE" ]; then
    echo "错误: 在 $TMP_DIR 中未找到任何 temp_mfp_task_*.tsv 文件。"
    exit 1
fi

# 提取表头并写入最终输出文件
head -n 1 "$FIRST_FILE" > "$FULL_OUTPUT"

# 合并所有临时文件的内容（跳过每个文件的表头）
find "$TMP_DIR" -name "temp_mfp_task_*.tsv" -print0 | sort -zV | while IFS= read -r -d '' file; do
    tail -n +2 "$file" >> "$FULL_OUTPUT"
done

echo "合并完成！结果已保存至: $FULL_OUTPUT"

# 计算并报告总行数（包括表头）
TOTAL_LINES=$(wc -l < "$FULL_OUTPUT")
echo "合并后的总行数 (含表头): $TOTAL_LINES"

# 清理临时文件和目录
echo "正在清理临时文件..."
rm -f "$TMP_DIR"/temp_mfp_task_*.tsv
rmdir "$TMP_DIR"

echo "临时目录 $TMP_DIR 已成功删除。"
echo "✅ 第二步的合并与清理工作已完成！"