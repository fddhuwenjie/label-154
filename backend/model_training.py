# -*- coding: utf-8 -*-
"""
烟叶风味多标签分类模型 - 模型训练模块
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from scipy.stats import randint, uniform
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, hamming_loss
)
import joblib
import warnings
warnings.filterwarnings('ignore')

from config import RANDOM_STATE, RF_PARAM_GRID, MODEL_DIR
import os


class MultiLabelRFModel:
    """多标签随机森林分类模型"""

    def __init__(self):
        self.base_model = None
        self.model = None
        self.best_params = None
        self.feature_importance = None
        self.training_report = {}

    def build_base_model(self):
        """构建基础模型。

        Returns:
            RandomForestClassifier: 初始化的基础随机森林模型。
        """
        print("\n" + "=" * 60)
        print("模型构建步骤1: 创建基础随机森林模型")
        print("=" * 60)

        self.base_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        print("基础模型参数:")
        for param, value in self.base_model.get_params().items():
            if param in ['n_estimators', 'max_depth', 'min_samples_split',
                        'min_samples_leaf', 'max_features', 'random_state']:
                print(f"  {param}: {value}")

        self.training_report['基础模型参数'] = {
            k: v for k, v in self.base_model.get_params().items()
            if k in ['n_estimators', 'max_depth', 'min_samples_split',
                    'min_samples_leaf', 'max_features']
        }

        return self.base_model

    def hyperparameter_tuning(self, X_train, y_train, param_distributions=None):
        """超参数优化（使用随机搜索）。

        Args:
            X_train: 训练集特征。
            y_train: 训练集标签。
            param_distributions: 参数分布字典，默认使用内置的连续分布。

        Returns:
            dict: 最优超参数组合。
        """
        print("\n" + "=" * 60)
        print("模型构建步骤2: 超参数优化（随机搜索）")
        print("=" * 60)

        if param_distributions is None:
            param_distributions = {
                'n_estimators': randint(50, 300),
                'max_depth': randint(5, 30),
                'min_samples_split': randint(2, 10),
                'min_samples_leaf': randint(1, 5),
                'max_features': uniform(0.2, 0.8)
            }

        print("参数搜索分布:")
        for param, dist in param_distributions.items():
            print(f"  {param}: {dist}")

        print("\n开始随机搜索 (n_iter=50, cv=5)...")

        random_search = RandomizedSearchCV(
            estimator=RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            param_distributions=param_distributions,
            n_iter=50,
            cv=5,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=1,
            random_state=RANDOM_STATE
        )

        random_search.fit(X_train, y_train['Label_A'])

        self.best_params = random_search.best_params_

        print(f"\n最优参数:")
        for param, value in self.best_params.items():
            print(f"  {param}: {value}")
        print(f"\n最优交叉验证得分: {random_search.best_score_:.4f}")

        self.training_report['超参数优化'] = {
            '搜索方式': 'RandomizedSearchCV',
            '搜索次数': 50,
            '交叉验证折数': 5,
            '参数分布': {k: str(v) for k, v in param_distributions.items()},
            '最优参数': self.best_params,
            '最优CV得分': random_search.best_score_
        }

        return self.best_params

    def train_model(self, X_train, y_train):
        """训练多标签模型。

        Args:
            X_train: 训练集特征。
            y_train: 训练集标签。

        Returns:
            MultiOutputClassifier: 训练完成的多标签分类模型。
        """
        print("\n" + "=" * 60)
        print("模型构建步骤3: 训练多标签分类模型")
        print("=" * 60)

        optimized_rf = RandomForestClassifier(
            **self.best_params,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        self.model = MultiOutputClassifier(optimized_rf)

        print("开始训练多标签模型...")
        self.model.fit(X_train, y_train)
        print("模型训练完成!")

        self.feature_importance = self.get_feature_importance(X_train.columns.tolist())

        return self.model

    def get_feature_importance(self, feature_names):
        """获取并排序特征重要性。

        Args:
            feature_names: 特征名称列表。

        Returns:
            pd.DataFrame: 按平均重要性降序排列的特征重要性DataFrame。
        """
        print("\n" + "=" * 60)
        print("模型构建步骤4: 计算特征重要性")
        print("=" * 60)

        importance_dict = {}
        labels = ['Label_A', 'Label_B', 'Label_C']

        for i, label in enumerate(labels):
            importance = self.model.estimators_[i].feature_importances_
            importance_dict[label] = importance

        avg_importance = np.mean(list(importance_dict.values()), axis=0)

        self.feature_importance = pd.DataFrame({
            '特征': feature_names,
            'Label_A重要性': importance_dict['Label_A'],
            'Label_B重要性': importance_dict['Label_B'],
            'Label_C重要性': importance_dict['Label_C'],
            '平均重要性': avg_importance
        }).sort_values('平均重要性', ascending=False)

        print("\n特征重要性排序 (Top 15):")
        print(self.feature_importance.head(15).to_string(index=False))

        self.training_report['特征重要性'] = self.feature_importance.to_dict()

        return self.feature_importance

    def _evaluate(self, X, y_true, dataset_name):
        """评估模型在指定数据集上的性能。

        Args:
            X: 输入特征。
            y_true: 真实标签。
            dataset_name: 数据集名称（用于日志和报告）。

        Returns:
            tuple: (评估结果字典, 预测结果DataFrame)。
        """
        y_pred = self.model.predict(X)
        y_pred_df = pd.DataFrame(y_pred, columns=['Label_A', 'Label_B', 'Label_C'])

        results = {}
        labels = ['Label_A', 'Label_B', 'Label_C']

        for i, label in enumerate(labels):
            cm = confusion_matrix(y_true[label], y_pred_df[label])
            acc = accuracy_score(y_true[label], y_pred_df[label])
            prec = precision_score(y_true[label], y_pred_df[label], zero_division=0)
            rec = recall_score(y_true[label], y_pred_df[label], zero_division=0)
            f1 = f1_score(y_true[label], y_pred_df[label], zero_division=0)

            results[label] = {
                '混淆矩阵': cm.tolist(),
                '准确率': acc,
                '精确率': prec,
                '召回率': rec,
                'F1分数': f1
            }

        results['Hamming_Loss'] = hamming_loss(y_true, y_pred_df)
        return results, y_pred_df

    def validate_model(self, X_val, y_val):
        """验证模型。

        Args:
            X_val: 验证集特征。
            y_val: 验证集标签。

        Returns:
            tuple: (验证结果字典, 验证集预测结果DataFrame)。
        """
        print("\n" + "=" * 60)
        print("验证体系步骤1: 验证集评估")
        print("=" * 60)

        validation_results, y_pred_df = self._evaluate(X_val, y_val, '验证集')

        labels = ['Label_A', 'Label_B', 'Label_C']
        for label in labels:
            print(f"\n{label} 验证结果:")
            cm = validation_results[label]['混淆矩阵']
            print(f"  混淆矩阵:")
            print(f"    TN={cm[0][0]}, FP={cm[0][1]}")
            print(f"    FN={cm[1][0]}, TP={cm[1][1]}")
            print(f"  准确率: {validation_results[label]['准确率']:.4f}")
            print(f"  精确率: {validation_results[label]['精确率']:.4f}")
            print(f"  召回率: {validation_results[label]['召回率']:.4f}")
            print(f"  F1分数: {validation_results[label]['F1分数']:.4f}")

        print(f"\n整体Hamming Loss: {validation_results['Hamming_Loss']:.4f}")

        self.training_report['验证集结果'] = validation_results

        return validation_results, y_pred_df

    def test_model(self, X_test, y_test):
        """测试模型。

        Args:
            X_test: 测试集特征。
            y_test: 测试集标签。

        Returns:
            tuple: (测试结果字典, 测试集预测结果DataFrame)。
        """
        print("\n" + "=" * 60)
        print("验证体系步骤2: 测试集评估")
        print("=" * 60)

        test_results, y_pred_df = self._evaluate(X_test, y_test, '测试集')

        labels = ['Label_A', 'Label_B', 'Label_C']

        print("\n测试集性能指标汇总:")
        print("-" * 60)
        print(f"{'标签':<10} {'准确率':<10} {'精确率':<10} {'召回率':<10} {'F1分数':<10}")
        print("-" * 60)

        for label in labels:
            print(f"{label:<10} {test_results[label]['准确率']:<10.4f} "
                  f"{test_results[label]['精确率']:<10.4f} "
                  f"{test_results[label]['召回率']:<10.4f} "
                  f"{test_results[label]['F1分数']:<10.4f}")

        print("-" * 60)

        subset_acc = accuracy_score(y_test.values.tolist(), y_pred_df.values.tolist())

        print(f"\n整体指标:")
        print(f"  Hamming Loss: {test_results['Hamming_Loss']:.4f}")
        print(f"  子集准确率: {subset_acc:.4f}")

        test_results['子集准确率'] = subset_acc
        self.training_report['测试集结果'] = test_results

        return test_results, y_pred_df

    def predict(self, X):
        """预测新样本。

        Args:
            X: 输入特征。

        Returns:
            pd.DataFrame: 包含各标签预测值和预测风味的DataFrame。
        """
        y_pred = self.model.predict(X)
        y_pred_df = pd.DataFrame(y_pred, columns=['Label_A', 'Label_B', 'Label_C'])

        results = []
        for idx, row in y_pred_df.iterrows():
            labels = []
            if row['Label_A'] == 1:
                labels.append('A')
            if row['Label_B'] == 1:
                labels.append('B')
            if row['Label_C'] == 1:
                labels.append('C')
            results.append('+'.join(labels) if labels else '无标签')

        y_pred_df['预测风味'] = results
        return y_pred_df

    def save_model(self, filepath=None):
        """保存模型。

        Args:
            filepath: 保存路径，默认使用配置文件中的 MODEL_DIR。

        Returns:
            str: 模型保存的完整路径。
        """
        if filepath is None:
            filepath = os.path.join(MODEL_DIR, 'tobacco_flavor_model.pkl')

        model_data = {
            'model': self.model,
            'best_params': self.best_params,
            'feature_importance': self.feature_importance
        }

        joblib.dump(model_data, filepath)
        print(f"\n模型已保存至: {filepath}")

        return filepath

    def load_model(self, filepath=None):
        """加载模型。

        Args:
            filepath: 加载路径，默认使用配置文件中的 MODEL_DIR。

        Returns:
            MultiOutputClassifier: 加载的模型。
        """
        if filepath is None:
            filepath = os.path.join(MODEL_DIR, 'tobacco_flavor_model.pkl')

        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.best_params = model_data['best_params']
        self.feature_importance = model_data['feature_importance']

        print(f"模型已从 {filepath} 加载")

        return self.model
