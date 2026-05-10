# -*- coding: utf-8 -*-
"""
烟叶风味多标签分类模型 - 特征工程模块
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from itertools import combinations
from statsmodels.stats.outliers_influence import variance_inflation_factor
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
        self.interaction_features = []
        self.final_features = []
        self.feature_report = {}
        self.mi_ranked_features = []

    def recursive_feature_elimination(self, X_train, y_train, n_features_to_select=None):
        """递归特征消除。

        Args:
            X_train: 训练集特征。
            y_train: 训练集标签。
            n_features_to_select: 要选择的特征数量，默认使用配置文件中的 RFE_N_FEATURES_TO_SELECT。

        Returns:
            list: RFE 筛选后的特征列表。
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
        """基于互信息的特征筛选（记录排名信息）。

        Args:
            X_train: 训练集特征。
            y_train: 训练集标签。
            threshold: 互信息阈值，默认使用配置文件中的 MI_THRESHOLD。

        Returns:
            tuple: (筛选后的特征列表, 各标签互信息分数字典)。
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
        avg_mi = pd.Series(0.0, index=self.selected_features_rfe)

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

            mi_df['排名'] = range(1, len(mi_df) + 1)
            mi_scores[label] = mi_df

            selected = mi_df[mi_df['互信息值'] >= threshold]['特征'].tolist()
            all_mi_selected.update(selected)

            avg_mi += mi_df.set_index('特征')['互信息值']

            print(mi_df.to_string(index=False))
            print(f"\n  超过阈值的特征数量: {len(selected)}")

        avg_mi /= 3
        self.mi_ranked_features = avg_mi.sort_values(ascending=False).index.tolist()

        self.selected_features_mi = list(all_mi_selected)

        print(f"\n" + "-" * 40)
        print(f"互信息筛选前特征数量: {len(self.selected_features_rfe)}")
        print(f"互信息筛选后特征数量: {len(self.selected_features_mi)}")
        print(f"互信息综合排名前5特征: {self.mi_ranked_features[:5]}")
        print(f"筛选后关键品质指标: {self.selected_features_mi}")

        removed = set(self.selected_features_rfe) - set(self.selected_features_mi)
        if removed:
            print(f"被移除的特征: {list(removed)}")

        self.key_features = self.selected_features_mi.copy()

        self.feature_report['互信息筛选结果'] = {
            '阈值': threshold,
            '筛选前特征数量': len(self.selected_features_rfe),
            '筛选后特征数量': len(self.selected_features_mi),
            '关键品质指标': self.selected_features_mi,
            '互信息综合排名': self.mi_ranked_features,
            '各标签互信息值': {k: v.to_dict() for k, v in mi_scores.items()}
        }

        return self.selected_features_mi, mi_scores

    def _calculate_vif(self, X, features):
        """计算指定特征的方差膨胀因子(VIF)。

        Args:
            X: 包含所有特征的 DataFrame。
            features: 需要计算 VIF 的特征列表。

        Returns:
            dict: 特征名 -> VIF 值的映射。
        """
        vif_data = pd.DataFrame()
        vif_data['feature'] = features
        X_vif = X[features].copy()
        X_vif = X_vif.replace([np.inf, -np.inf], np.nan).dropna()

        vif_values = []
        for i in range(len(features)):
            try:
                vif = variance_inflation_factor(X_vif.values, i)
            except Exception:
                vif = np.inf
            vif_values.append(vif)

        vif_data['VIF'] = vif_values
        return dict(zip(vif_data['feature'], vif_data['VIF']))

    def create_interaction_features(self, X, top_n=5):
        """创建特征交互项（基于互信息排名前N特征 + VIF过滤）。

        Args:
            X: 输入特征 DataFrame。
            top_n: 用于生成交互项的互信息排名前N特征数。

        Returns:
            tuple: (包含交互项的新 DataFrame, 最终特征列表)。
        """
        print("\n" + "=" * 60)
        print("特征工程步骤3: 创建特征交互项")
        print("=" * 60)

        top_n = min(top_n, len(self.mi_ranked_features))
        features_for_interaction = self.mi_ranked_features[:top_n]
        features_for_interaction = [f for f in features_for_interaction if f in X.columns]

        print(f"用于创建交互项的特征（互信息排名前{top_n}）: {features_for_interaction}")

        X_new = X.copy()
        self.interaction_features = []

        for f1, f2 in combinations(features_for_interaction, 2):
            new_col = f"{f1}_x_{f2}"
            X_new[new_col] = X[f1] * X[f2]
            self.interaction_features.append(new_col)

            new_col_ratio = f"{f1}_div_{f2}"
            X_new[new_col_ratio] = X[f1] / (X[f2] + 1e-8)
            self.interaction_features.append(new_col_ratio)

        print(f"\n初始创建的交互特征数量: {len(self.interaction_features)}")
        print(f"交互特征列表:")
        for i, feat in enumerate(self.interaction_features, 1):
            print(f"  {i}. {feat}")

        if self.interaction_features:
            print(f"\n开始 VIF 多重共线性检测（阈值=10）...")
            candidate_features = self.key_features + self.interaction_features
            vif_dict = self._calculate_vif(X_new, candidate_features)

            print(f"\nVIF 计算结果:")
            for feat in self.interaction_features:
                vif = vif_dict.get(feat, np.inf)
                status = "保留" if vif <= 10 else "剔除"
                print(f"  {feat}: VIF={vif:.2f} [{status}]")

            filtered_interactions = [
                feat for feat in self.interaction_features
                if vif_dict.get(feat, np.inf) <= 10
            ]
            removed_count = len(self.interaction_features) - len(filtered_interactions)
            self.interaction_features = filtered_interactions

            print(f"\nVIF 过滤后保留的交互特征数量: {len(self.interaction_features)}")
            if removed_count > 0:
                print(f"已剔除 {removed_count} 个高共线性交互项")
        else:
            print("\n无交互特征需要检测")

        self.final_features = self.key_features + self.interaction_features

        print(f"\n" + "-" * 40)
        print(f"关键品质指标子集组成:")
        print(f"  关键品质指标: {len(self.key_features)} 个")
        print(f"  特征交互项: {len(self.interaction_features)} 个")
        print(f"  总计: {len(self.final_features)} 个特征")

        self.feature_report['特征交互'] = {
            '用于交互的特征': features_for_interaction,
            '初始交互特征数量': len(self.interaction_features) + (
                len([f for f in self.interaction_features if True]) if False else 0
            ),
            'VIF阈值': 10,
            '交互特征数量': len(self.interaction_features),
            '交互特征列表': self.interaction_features,
            '最终特征数量': len(self.final_features)
        }

        return X_new, self.final_features

    def transform_dataset(self, X):
        """转换数据集，添加交互特征。

        Args:
            X: 输入特征 DataFrame。

        Returns:
            pd.DataFrame: 转换后的特征 DataFrame（仅包含最终特征）。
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
        """执行完整的特征工程流程。

        Args:
            X_train: 训练集特征。
            y_train: 训练集标签。
            X_val: 验证集特征。
            X_test: 测试集特征。

        Returns:
            tuple: (训练集新特征, 验证集新特征, 测试集新特征, 最终特征列表, 特征工程报告)。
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
