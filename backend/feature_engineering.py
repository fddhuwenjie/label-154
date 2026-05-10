# -*- coding: utf-8 -*-
"""
烟叶风味多标签分类模型 - 特征工程模块
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

from config import (
    RANDOM_STATE, MI_THRESHOLD, RFE_N_FEATURES_TO_SELECT,
    SENSORY_COLS, CHEMICAL_COLS, PHYSICAL_COLS, APPEARANCE_COLS
)


class FeatureEngineer:
    """特征工程类"""

    def __init__(self, feature_cols):
        self.feature_cols = feature_cols
        self.selected_features_rfe = []
        self.selected_features_mi = []
        self.key_features = []
        self.mi_ranking = []
        self.interaction_features = []
        self.final_features = []
        self.feature_report = {}

    def recursive_feature_elimination(self, X_train, y_train, n_features_to_select=None):
        """递归特征消除，对每个标签分别执行 RFE 并合并选中特征。

        Args:
            X_train (pd.DataFrame): 训练集特征矩阵。
            y_train (pd.DataFrame): 训练集标签矩阵，包含 Label_A、Label_B、Label_C。
            n_features_to_select (int, optional): 要选择的特征数量。默认为 None，
                依次尝试参数值、配置文件值、自动计算值。

        Returns:
            list[str]: RFE 筛选后的特征名称列表。
        """
        print("\n" + "=" * 60)
        print("特征工程步骤1: 递归特征消除(RFE)")
        print("=" * 60)

        all_selected = set()
        rfe_results = {}

        for label in ['Label_A', 'Label_B', 'Label_C']:
            print(f"\n处理标签: {label}")

            base_model = RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )

            if n_features_to_select is not None:
                n_select = n_features_to_select
            elif RFE_N_FEATURES_TO_SELECT is not None:
                n_select = RFE_N_FEATURES_TO_SELECT
            else:
                n_select = max(5, len(self.feature_cols) // 2)

            print(f"  RFE筛选特征数量: {n_select} (总特征数: {len(self.feature_cols)})")

            rfe = RFE(
                estimator=base_model,
                n_features_to_select=n_select,
                step=1
            )

            rfe.fit(X_train, y_train[label])

            selected = [self.feature_cols[i] for i, s in enumerate(rfe.support_) if s]
            rfe_results[label] = selected
            all_selected.update(selected)

            print(f"  选中特征数量: {len(selected)}")
            print(f"  选中特征: {selected}")

        self.selected_features_rfe = list(all_selected)

        print(f"\n" + "-" * 40)
        print(f"RFE筛选后特征总数: {len(self.selected_features_rfe)}")
        print(f"RFE筛选后特征列表:")

        for category, cols in [
            ('评吸指标', SENSORY_COLS),
            ('化学成分', CHEMICAL_COLS),
            ('物理特性', PHYSICAL_COLS),
            ('外观质量', APPEARANCE_COLS)
        ]:
            selected_in_cat = [f for f in self.selected_features_rfe if f in cols]
            if selected_in_cat:
                print(f"\n  {category}: {selected_in_cat}")

        self.feature_report['RFE筛选结果'] = {
            '各标签选中特征': rfe_results,
            '合并后特征数量': len(self.selected_features_rfe),
            '合并后特征列表': self.selected_features_rfe
        }

        return self.selected_features_rfe

    def mutual_information_selection(self, X_train, y_train, threshold=None):
        """基于互信息的特征筛选，同时记录特征按平均互信息值的排名。

        Args:
            X_train (pd.DataFrame): 训练集特征矩阵。
            y_train (pd.DataFrame): 训练集标签矩阵，包含 Label_A、Label_B、Label_C。
            threshold (float, optional): 互信息阈值。默认为 None，使用配置文件中的 MI_THRESHOLD。

        Returns:
            tuple[list[str], dict]: 包含两个元素的元组：
                - selected_features_mi (list[str]): 筛选后的特征名称列表。
                - mi_scores (dict): 各标签的互信息 DataFrame 字典，key 为标签名。
        """
        print("\n" + "=" * 60)
        print("特征工程步骤2: 互信息特征筛选")
        print("=" * 60)

        if threshold is None:
            threshold = MI_THRESHOLD

        print(f"互信息阈值: {threshold}")

        X_selected = X_train[self.selected_features_rfe]

        mi_scores = {}
        all_mi_selected = set()
        avg_mi_values = np.zeros(len(self.selected_features_rfe))

        for label in ['Label_A', 'Label_B', 'Label_C']:
            print(f"\n计算标签 {label} 的互信息值:")

            mi = mutual_info_classif(
                X_selected,
                y_train[label],
                random_state=RANDOM_STATE
            )

            mi_df = pd.DataFrame({
                '特征': self.selected_features_rfe,
                '互信息值': mi
            }).sort_values('互信息值', ascending=False)

            mi_scores[label] = mi_df
            avg_mi_values += mi

            selected = mi_df[mi_df['互信息值'] >= threshold]['特征'].tolist()
            all_mi_selected.update(selected)

            print(mi_df.to_string(index=False))
            print(f"\n  超过阈值的特征数量: {len(selected)}")

        avg_mi_values /= 3
        self.mi_ranking = pd.DataFrame({
            '特征': self.selected_features_rfe,
            '平均互信息值': avg_mi_values
        }).sort_values('平均互信息值', ascending=False)['特征'].tolist()

        self.selected_features_mi = list(all_mi_selected)

        print(f"\n" + "-" * 40)
        print(f"互信息筛选前特征数量: {len(self.selected_features_rfe)}")
        print(f"互信息筛选后特征数量: {len(self.selected_features_mi)}")
        print(f"筛选后关键品质指标: {self.selected_features_mi}")
        print(f"\n按平均互信息值排名 (Top 5): {self.mi_ranking[:5]}")

        removed = set(self.selected_features_rfe) - set(self.selected_features_mi)
        if removed:
            print(f"被移除的特征: {list(removed)}")

        self.key_features = self.selected_features_mi.copy()

        self.feature_report['互信息筛选结果'] = {
            '阈值': threshold,
            '筛选前特征数量': len(self.selected_features_rfe),
            '筛选后特征数量': len(self.selected_features_mi),
            '关键品质指标': self.selected_features_mi,
            '互信息排名前5': self.mi_ranking[:5],
            '各标签互信息值': {k: v.to_dict() for k, v in mi_scores.items()}
        }

        return self.selected_features_mi, mi_scores

    def create_interaction_features(self, X, top_n=5):
        """基于互信息排名前5的特征创建交互项，并通过 VIF 检测剔除高共线性交互项。

        Args:
            X (pd.DataFrame): 原始特征矩阵。
            top_n (int, optional): 选取互信息排名前 N 的特征用于交互。默认为 5。

        Returns:
            tuple[pd.DataFrame, list[str]]: 包含两个元素的元组：
                - X_new (pd.DataFrame): 添加交互特征后的特征矩阵。
                - final_features (list[str]): 最终特征名称列表（经过 VIF 剔除后）。
        """
        print("\n" + "=" * 60)
        print("特征工程步骤3: 创建特征交互项 (基于互信息Top5 + VIF剔除)")
        print("=" * 60)

        top_features = self.mi_ranking[:min(top_n, len(self.mi_ranking))]
        print(f"用于创建交互项的特征 (互信息排名前{len(top_features)}): {top_features}")

        X_new = X.copy()
        candidate_interaction_features = []

        for f1, f2 in combinations(top_features, 2):
            new_col = f"{f1}_x_{f2}"
            X_new[new_col] = X[f1] * X[f2]
            candidate_interaction_features.append(new_col)

            new_col_ratio = f"{f1}_div_{f2}"
            X_new[new_col_ratio] = X[f1] / (X[f2] + 1e-8)
            candidate_interaction_features.append(new_col_ratio)

        print(f"\n初始交互特征数量: {len(candidate_interaction_features)}")

        self.interaction_features = self._remove_high_vif_features(
            X_new, candidate_interaction_features
        )

        self.final_features = self.key_features + self.interaction_features

        print(f"\n" + "-" * 40)
        print(f"关键品质指标子集组成:")
        print(f"  关键品质指标: {len(self.key_features)} 个")
        print(f"  特征交互项 (VIF剔除后): {len(self.interaction_features)} 个")
        print(f"  总计: {len(self.final_features)} 个特征")

        self.feature_report['特征交互'] = {
            '用于交互的特征': top_features,
            '初始交互特征数量': len(candidate_interaction_features),
            'VIF剔除后交互特征数量': len(self.interaction_features),
            '交互特征列表': self.interaction_features,
            '最终特征数量': len(self.final_features)
        }

        return X_new, self.final_features

    def _remove_high_vif_features(self, X, candidate_features):
        """基于方差膨胀因子 (VIF) 剔除高共线性交互特征。

        Args:
            X (pd.DataFrame): 包含交互特征的数据矩阵。
            candidate_features (list[str]): 候选交互特征名称列表。

        Returns:
            list[str]: VIF <= 10 的交互特征名称列表。
        """
        print("\nVIF多重共线性检测:")

        remaining_features = list(candidate_features)
        vif_removed = []

        while True:
            features_data = X[remaining_features].astype(float)
            vif_values = []
            for i in range(len(remaining_features)):
                try:
                    vif = variance_inflation_factor(
                        features_data.values, i
                    )
                except Exception:
                    vif = float('inf')
                vif_values.append(vif)

            max_vif = max(vif_values)
            if max_vif <= 10:
                break

            max_idx = vif_values.index(max_vif)
            removed_feature = remaining_features.pop(max_idx)
            vif_removed.append((removed_feature, max_vif))
            print(f"  剔除: {removed_feature} (VIF={max_vif:.2f})")

        for feat, vif_val in zip(remaining_features, vif_values[:len(remaining_features)]):
            print(f"  保留: {feat} (VIF={vif_val:.2f})")

        if vif_removed:
            print(f"\nVIF剔除交互特征数量: {len(vif_removed)}")
        else:
            print("\n无交互特征因VIF过高被剔除")

        self.feature_report['VIF检测结果'] = {
            'VIF阈值': 10,
            '被剔除特征': vif_removed,
            '保留交互特征数量': len(remaining_features)
        }

        return remaining_features

    def transform_dataset(self, X):
        """转换数据集，添加交互特征。

        Args:
            X (pd.DataFrame): 原始特征矩阵。

        Returns:
            pd.DataFrame: 仅包含最终特征子集的数据矩阵。
        """
        X_new = X.copy()

        for feat in self.interaction_features:
            if '_x_' in feat:
                parts = feat.split('_x_')
                f1, f2 = parts[0], parts[1]
                if f1 in X.columns and f2 in X.columns:
                    X_new[feat] = X[f1] * X[f2]
            elif '_div_' in feat:
                parts = feat.split('_div_')
                f1, f2 = parts[0], parts[1]
                if f1 in X.columns and f2 in X.columns:
                    X_new[feat] = X[f1] / (X[f2] + 1e-8)

        return X_new[self.final_features]

    def run_feature_engineering(self, X_train, y_train, X_val, X_test):
        """执行完整的特征工程流程：RFE → 互信息筛选 → 交互特征创建 → VIF 剔除。

        Args:
            X_train (pd.DataFrame): 训练集特征矩阵。
            y_train (pd.DataFrame): 训练集标签矩阵。
            X_val (pd.DataFrame): 验证集特征矩阵。
            X_test (pd.DataFrame): 测试集特征矩阵。

        Returns:
            tuple: 包含五个元素的元组：
                - X_train_new (pd.DataFrame): 特征工程后的训练集。
                - X_val_new (pd.DataFrame): 特征工程后的验证集。
                - X_test_new (pd.DataFrame): 特征工程后的测试集。
                - final_features (list[str]): 最终特征名称列表。
                - feature_report (dict): 特征工程报告字典。
        """
        print("\n" + "=" * 80)
        print("                    特征工程流程开始")
        print("=" * 80)

        self.recursive_feature_elimination(X_train, y_train)

        self.mutual_information_selection(X_train, y_train)

        X_train_new, final_features = self.create_interaction_features(X_train)

        X_val_new = self.transform_dataset(X_val)
        X_test_new = self.transform_dataset(X_test)

        print("\n" + "=" * 80)
        print("                    特征工程完成")
        print("=" * 80)

        return (X_train_new[final_features], X_val_new, X_test_new,
                final_features, self.feature_report)
