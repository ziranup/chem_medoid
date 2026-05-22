"""!
这是内置脚本，用于CLARANS计算。
 """


import numpy as np


class clarans_chem:
    """!
    @brief Class represents clustering algorithm CLARANS (a method for clustering objects for spatial data mining).
     
    """

    def __init__(self, data, number_clusters, numlocal, maxneighbor, metric=None, is_distance_matrix=False, random_state=None,
                 use_sss=False, sss_alpha0=None, sss_tau=None, sss_lambda=None):
        """!
        @brief Constructor of clustering algorithm CLARANS.
         
        @param[in] data (list or np.ndarray): 
            - If is_distance_matrix=False: list of points (each point is list/tuple).
            - If is_distance_matrix=True: square distance matrix (N x N), symmetric, zero diagonal.
        @param[in] number_clusters (uint): Amount of clusters.
        @param[in] numlocal (uint): Number of local minima searches.
        @param[in] maxneighbor (uint): Max neighbors examined per search.
        @param[in] metric (callable): Distance function (used only if is_distance_matrix=False).
        @param[in] is_distance_matrix (bool): If True, treat `data` as precomputed distance matrix.
        @param[in] random_state (int or None): Random seed for reproducibility. If None, uses system randomness.
        @param[in] use_sss (bool): Whether to enable Smoothed Search Space (SSS) strategy.
        @param[in] sss_alpha0 (float): Initial noise factor (α₀). If None, defaults to 0.2.
        @param[in] sss_tau (float): Threshold (τ). If None, defaults to 0.05.
        @param[in] sss_lambda (float): Step size (λ). If None, defaults to 0.05.
        """
         
        self.__is_distance_matrix = is_distance_matrix
        if is_distance_matrix:
            self.__distance_matrix = np.array(data, dtype=np.float32)
            self.__original_distance_matrix = self.__distance_matrix.copy()
            self.__n_points = self.__distance_matrix.shape[0]
            if self.__distance_matrix.shape[0] != self.__distance_matrix.shape[1]:
                raise ValueError("Distance matrix must be square.")

        else:
            self.__pointer_data = data
            self.__n_points = len(data)
            if metric is None:
                self.__distance_func = lambda x, y: sum((a - b) ** 2 for a, b in zip(x, y))
            else:
                self.__distance_func = metric
         
        self.__number_clusters = number_clusters
        self.__numlocal = numlocal
        self.__maxneighbor = maxneighbor
        self.__random_state = random_state
        
        #  SSS 模式:向距离矩阵添加小噪声并退火,使得距离矩阵更平滑,从而跳出局部最优,更接近PAM结果
        self.__use_sss = use_sss
        if use_sss:
            self.__alpha0 = sss_alpha0 if sss_alpha0 is not None else 0.2
            self.__tau = sss_tau if sss_tau is not None else 0.05
            self.__lambda = sss_lambda if sss_lambda is not None else 0.05
            # 生成 alpha_schedule
            self.__alpha_schedule = []
            a = self.__alpha0
            while a >= self.__tau:
                self.__alpha_schedule.append(a)
                a -= self.__lambda
            print(f"✅ SSS 模式启用: α₀={self.__alpha0}, τ={self.__tau}, λ={self.__lambda}")
        else:
            self.__alpha_schedule = None

        self.__clusters = []
        self.__current = []
        self.__belong = []
         
        self.__optimal_medoids = []
        self.__optimal_estimation = float('inf')

        self.__verify_arguments()


    def __verify_arguments(self):
        """!
        @brief Verify input parameters.
        """
        if self.__n_points == 0:
            raise ValueError("Input data is empty.")
        if self.__number_clusters <= 0:
            raise ValueError("Number of clusters must be > 0.")
        if self.__numlocal < 0:
            raise ValueError("numlocal must be >= 0.")
        if self.__maxneighbor < 0:
            raise ValueError("maxneighbor must be >= 0.")
        if self.__number_clusters > self.__n_points:
            raise ValueError("Number of clusters cannot exceed number of points.")


    def __get_distance(self, i, j):
        """!
        @brief Unified distance access.
        """
        if self.__is_distance_matrix:
            return self.__distance_matrix[i, j]
        else:
            return self.__distance_func(self.__pointer_data[i], self.__pointer_data[j])


    def __kmedoids_plusplus_init(self, random_state=None):
        """!
        @brief Initialize medoids using k-medoids++ strategy (distance matrix version).
        @details Based on k-means++ seeding, adapted for arbitrary distance matrices.
        @param[in] random_state (int or None): Random seed for reproducibility.
        @return (list) List of medoid indices.
        """
        if random_state is not None:
            np.random.seed(random_state)
        else:
            np.random.seed()    # 没有设置随机数种子的时候是真随机，不建议改为42

        n = self.__n_points
        k = self.__number_clusters
        
        medoids = [np.random.randint(n)]
        
        for _ in range(1, k):
            dist_to_nearest_medoid = np.min(self.__distance_matrix[:, medoids], axis=1)
            prob = dist_to_nearest_medoid.copy()
            prob[medoids] = 0.0
            total = prob.sum()
            if total == 0:
                candidates = [i for i in range(n) if i not in medoids]
                medoids.append(np.random.choice(candidates))
            else:
                prob = prob / total
                next_medoid = np.random.choice(n, p=prob)
                medoids.append(next_medoid)
                
        return medoids

    def process(self):
        """!
        @brief Performs cluster analysis.
        @return (clarans_chem) Returns itself.
        """
        # 使用 self.__random_state 控制 numpy 模块随机化
        if self.__random_state is not None:
            np.random.seed(self.__random_state)
        else:
            np.random.seed()    # 没有设置随机数种子的时候是真随机，不建议改为42

        if not self.__use_sss:
            # ========== 原始 CLARANS 模式 ==========
            for _ in range(self.__numlocal):
                self.__current = self.__kmedoids_plusplus_init(random_state=self.__random_state)
                self.__update_clusters(self.__current)
                self.__optimize_configuration()
                estimation = self.__calculate_estimation()
                if estimation < self.__optimal_estimation:
                    self.__optimal_medoids = self.__current[:]
                    self.__optimal_estimation = estimation
        else:
            # ========== SSS 模式 ==========
            best_medoids = None
            best_cost = float('inf')
            
            for alpha in self.__alpha_schedule:
                # 构建平滑距离矩阵
                D_smooth = self._add_noise_to_matrix(self.__distance_matrix, alpha)
                # 临时替换距离矩阵
                original_D = self.__distance_matrix
                self.__distance_matrix = D_smooth
                
                # 运行单次 CLARANS（numlocal=1）
                self.__current = self.__kmedoids_plusplus_init(random_state=self.__random_state)
                self.__update_clusters(self.__current)
                self.__optimize_configuration()
                # 在原始距离矩阵上评估 cost（关键！）
                cost = self.__calculate_estimation_original()
                
                if cost < best_cost:
                    best_cost = cost
                    best_medoids = self.__current[:]
                
                # 恢复原始距离矩阵
                self.__distance_matrix = original_D
            
            # 使用最优 medoids
            self.__optimal_medoids = best_medoids
            self.__update_clusters(self.__optimal_medoids)
            self.__optimal_estimation = best_cost

        return self
  
     
    def get_clusters(self):
        return self.__clusters
     
     
    def get_medoids(self):
        return self.__optimal_medoids


    def get_cluster_encoding(self):
        from pyclustering.cluster.encoder import type_encoding
        return type_encoding.CLUSTER_INDEX_LIST_SEPARATION


    def __update_clusters(self, medoids):
        """!
        @brief Assign each point to nearest medoid.
        """
        self.__belong = [-1] * self.__n_points
        self.__clusters = [[] for _ in range(len(medoids))]
        
        for point_idx in range(self.__n_points):
            best_medoid_idx = -1
            best_dist = float('inf')
            for m_idx, medoid_idx in enumerate(medoids):
                dist = self.__get_distance(point_idx, medoid_idx)
                if dist < best_dist:
                    best_dist = dist
                    best_medoid_idx = m_idx
            self.__clusters[best_medoid_idx].append(point_idx)
            self.__belong[point_idx] = best_medoid_idx
         
        # Remove empty clusters
        self.__clusters = [c for c in self.__clusters if len(c) > 0]
     
     
    def __optimize_configuration(self):
        """!
        @brief Optimize using total cost difference (supports distance matrix).
        """
        index_neighbor = 0
        while index_neighbor < self.__maxneighbor:
            idx_to_replace = np.random.randint(0, self.__number_clusters)
            current_medoid_idx = self.__current[idx_to_replace]

            # Safely sample a non-medoid candidate
            # 使用 np.setdiff1d 高效获取非 medoid 索引（即使 K 接近 N 也安全）
            # 若所有点都是 medoid（K=N），直接跳出 while 循环（符合逻辑：无法再优化）
            # 不影响正常流程（K << N 时性能几乎无损）
            non_medoids = np.setdiff1d(np.arange(self.__n_points), self.__current)
            if len(non_medoids) == 0:
                # All points are medoids → no swap possible, break neighbor search
                break
                        
            # ← 新增: 防止唯一候选导致无效循环（2026-04-03 Cumin）
            if len(non_medoids) == 1:
                candidate_idx = non_medoids[0]
                # 计算 delta_cost（复用下方逻辑）
                delta_cost = 0.0
                for point_idx in range(self.__n_points):
                    if point_idx in self.__current:
                        continue

                    # Current cost: distance to its current medoid
                    current_cluster_id = self.__belong[point_idx]
                    current_medoid_of_point = self.__current[current_cluster_id]
                    current_dist = self.__get_distance(point_idx, current_medoid_of_point)

                    # New cost: find closest medoid in new set
                    best_new_dist = float('inf')
                    for m_pos, m_idx in enumerate(self.__current):
                        test_medoid = candidate_idx if m_idx == current_medoid_idx else m_idx
                        d = self.__get_distance(point_idx, test_medoid)
                        if d < best_new_dist:
                            best_new_dist = d

                    delta_cost += (best_new_dist - current_dist)

                if delta_cost < 0:
                    self.__current[idx_to_replace] = candidate_idx
                    self.__update_clusters(self.__current)
                    index_neighbor = 0
                else:
                    # 唯一候选无效 → 立即退出（避免重复计算 maxneighbor 次）
                    break
                continue  # 跳过下方通用逻辑

            candidate_idx = np.random.choice(non_medoids)

            # 原版本,注释失效
            # candidate_idx = np.random.randint(0, self.__n_points)
            # while candidate_idx in self.__current:
            #     candidate_idx = np.random.randint(0, self.__n_points)

            delta_cost = 0.0
            for point_idx in range(self.__n_points):
                if point_idx in self.__current:
                    continue

                # Current cost: distance to its current medoid
                current_cluster_id = self.__belong[point_idx]
                current_medoid_of_point = self.__current[current_cluster_id]
                current_dist = self.__get_distance(point_idx, current_medoid_of_point)

                # New cost: find closest medoid in new set
                best_new_dist = float('inf')
                for m_pos, m_idx in enumerate(self.__current):
                    test_medoid = candidate_idx if m_idx == current_medoid_idx else m_idx
                    d = self.__get_distance(point_idx, test_medoid)
                    if d < best_new_dist:
                        best_new_dist = d

                delta_cost += (best_new_dist - current_dist)

            if delta_cost < 0:
                self.__current[idx_to_replace] = candidate_idx
                self.__update_clusters(self.__current)
                index_neighbor = 0
            else:
                index_neighbor += 1
     
     
    def __calculate_estimation(self):
        estimation = 0.0
        for cluster_id, cluster in enumerate(self.__clusters):
            medoid_idx = self.__current[cluster_id]
            for point_idx in cluster:
                estimation += self.__get_distance(point_idx, medoid_idx)
        return estimation

    # 在原始距离矩阵上计算 cost
    def __calculate_estimation_original(self):
        """在原始距离矩阵上计算当前 medoids 的总 cost"""
        if not self.__is_distance_matrix:
            return self.__calculate_estimation()  # fallback
        estimation = 0.0
        for cluster_id, cluster in enumerate(self.__clusters):
            medoid_idx = self.__current[cluster_id]
            for point_idx in cluster:
                estimation += self.__original_distance_matrix[point_idx, medoid_idx]
        return estimation

    # 添加噪声到距离矩阵
    def _add_noise_to_matrix(self, D, alpha):
        """向距离矩阵 D 添加 {-1,0,1} 噪声，返回对称非负矩阵"""
        N = D.shape[0]
        r_upper = np.random.choice([-1, 0, 1], size=(N, N))
        r_upper = np.triu(r_upper, k=1)  # k=1 避免对角线
        r = r_upper + r_upper.T  # 对称化
        
        D_noisy = D.copy()
        mask = (D > 0)
        D_noisy[mask] = D[mask] * (1 + r[mask] * alpha)
        
        # Ensure non-negativity and preserve original scale (do NOT clip to [0,1])
        D_noisy = np.clip(D_noisy, 0.0, None)  # Only lower bound
        # Enforce zero diagonal explicitly
        np.fill_diagonal(D_noisy, 0.0)
        return D_noisy
        # 移除上界 1.0 裁剪：Jaccard 距离 ∈ [0,1]，但乘以 (1±α) 后可能 >1（如 α=0.2 → 最大 1.2）。强制 ≤1 会扭曲距离结构。
        # 显式设对角线为 0：防止因浮点误差导致 D[i,i] > 0
        # 保持原始距离尺度：SSS 噪声应是比例扰动，而非截断