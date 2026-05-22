# 这个脚本不要bash，要一条条运行搭建环境，确保每一步没有问题。

# 创建名为 chem_clustering 的 conda 环境，指定 python=3.10
mamba create -n chem_cluster python=3.10 -y

# 激活环境
conda activate chem_cluster

# 从 conda-forge 安装所有依赖（优先使用 conda 安装以避免 pip 冲突）
mamba install -c conda-forge \
    rdkit \
    pubchempy \
    scikit-learn \
    scikit-learn-extra \
    umap-learn \
    pandas \
    openpyxl \
    numpy \
    tqdm \
    requests \
    matplotlib \
    pyclustering \
    mmh3 \
    -y

# Windows下运行安装包使用单行命令：
# mamba install -c conda-forge rdkit pubchempy scikit-learn scikit-learn-extra umap-learn pandas openpyxl numpy tqdm requests matplotlib pyclustering mmh3 -y