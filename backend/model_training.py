# -*- coding: utf-8 -*-
"""
烟叶风味多标签分类模型 - 模型训练模块
"""

import pandas as pd
import numpy as np
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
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
        """构建基础随机森林模型。

        Args:
            无。

        Returns:
            RandomForestClassifier: 配置好参数的基础随机森林模型实例。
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
        """使用随机搜索进行超参数优化。

        Args:
            X_train (pd.DataFrame): 训练集特征矩阵。
            y_train (pd.DataFrame): 训练集标签矩阵，包含 Label_A、Label_B、Label_C。
            param_distributions (dict, optional): 参数分布字典，key 为参数名，
                value 为 scipy.stats 分布对象。默认为 None，使用内置分布。

        Returns:
            dict: 最优超参数字典。
        """
        print("\n" + "=" * 60)
        print("模型构建步骤2: 超参数优化 (RandomizedSearchCV)")
        print("=" * 60)

        if param_distributions is None:
            param_distributions = {
                'n_estimators': randint(100, 500),
                'max_depth': randint(5, 30),
                'min_samples_split': randint(2, 11),
                'min_samples_leaf': randint(1, 5),
                'max_features': ['sqrt', 'log2', None]
            }

        print("参数搜索空间 (连续分布):")
        for param, dist in param_distributions.items():
            if hasattr(dist, 'rvs'):
                print(f"  {param}: {type(dist).__name__} (分布对象)")
            else:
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
            '搜索空间': {k: str(v) for k, v in param_distributions.items()},
            '最优参数': self.best_params,
            '最优CV得分': random_search.best_score_
        }

        return self.best_params

    def train_model(self, X_train, y_train):
        """训练多标签随机森林分类模型。

        Args:
            X_train (pd.DataFrame): 训练集特征矩阵。
            y_train (pd.DataFrame): 训练集标签矩阵，包含 Label_A、Label_B、Label_C。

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

        self.get_feature_importance(X_train.columns.tolist())

        return self.model

    def get_feature_importance(self, feature_names):
        """提取并返回排序后的特征重要性 DataFrame。

        Args:
            feature_names (list[str]): 特征名称列表。

        Returns:
            pd.DataFrame: 按平均重要性降序排列的特征重要性 DataFrame，
                包含列：特征、Label_A重要性、Label_B重要性、Label_C重要性、平均重要性。
        """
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
        """对指定数据集进行模型评估，计算各标签的混淆矩阵和分类指标。

        Args:
            X (pd.DataFrame): 特征矩阵。
            y_true (pd.DataFrame): 真实标签矩阵，包含 Label_A、Label_B、Label_C。
            dataset_name (str): 数据集名称，用于打印标识（如 "验证集"、"测试集"）。

        Returns:
            tuple[dict, pd.DataFrame]: 包含两个元素的元组：
                - results (dict): 各标签的评估指标字典，key 为标签名，
                  value 为包含混淆矩阵、准确率、精确率、召回率、F1分数的字典；
                  额外包含 'Hamming_Loss' 键。
                - y_pred_df (pd.DataFrame): 预测结果 DataFrame。
        """
        y_pred = self.model.predict(X)
        y_pred_df = pd.DataFrame(y_pred, columns=['Label_A', 'Label_B', 'Label_C'])

        results = {}
        labels = ['Label_A', 'Label_B', 'Label_C']

        print(f"\n{dataset_name}性能指标:")
        print("-" * 60)
        print(f"{'标签':<10} {'准确率':<10} {'精确率':<10} {'召回率':<10} {'F1分数':<10}")
        print("-" * 60)

        for label in labels:
            cm = confusion_matrix(y_true[label], y_pred_df[label])
            acc = accuracy_score(y_true[label], y_pred_df[label])
            prec = precision_score(y_true[label], y_pred_df[label], zero_division=0)
            rec = recall_score(y_true[label], y_pred_df[label], zero_division=0)
            f1 = f1_score(y_true[label], y_pred_df[label], zero_division=0)

            print(f"{label:<10} {acc:<10.4f} {prec:<10.4f} {rec:<10.4f} {f1:<10.4f}")

            results[label] = {
                '混淆矩阵': cm.tolist(),
                '准确率': acc,
                '精确率': prec,
                '召回率': rec,
                'F1分数': f1
            }

        print("-" * 60)

        hamming = hamming_loss(y_true, y_pred_df)
        print(f"整体Hamming Loss: {hamming:.4f}")
        results['Hamming_Loss'] = hamming

        return results, y_pred_df

    def validate_model(self, X_val, y_val):
        """在验证集上评估模型性能。

        Args:
            X_val (pd.DataFrame): 验证集特征矩阵。
            y_val (pd.DataFrame): 验证集真实标签矩阵。

        Returns:
            tuple[dict, pd.DataFrame]: 包含两个元素的元组：
                - validation_results (dict): 验证集各标签评估指标字典。
                - y_pred_df (pd.DataFrame): 验证集预测结果。
        """
        print("\n" + "=" * 60)
        print("验证体系步骤1: 验证集评估")
        print("=" * 60)

        validation_results, y_pred_df = self._evaluate(X_val, y_val, "验证集")

        self.training_report['验证集结果'] = validation_results

        return validation_results, y_pred_df

    def test_model(self, X_test, y_test):
        """在测试集上评估模型性能。

        Args:
            X_test (pd.DataFrame): 测试集特征矩阵。
            y_test (pd.DataFrame): 测试集真实标签矩阵。

        Returns:
            tuple[dict, pd.DataFrame]: 包含两个元素的元组：
                - test_results (dict): 测试集各标签评估指标字典，
                  额外包含 '子集准确率' 键。
                - y_pred_df (pd.DataFrame): 测试集预测结果。
        """
        print("\n" + "=" * 60)
        print("验证体系步骤2: 测试集评估")
        print("=" * 60)

        test_results, y_pred_df = self._evaluate(X_test, y_test, "测试集")

        subset_acc = accuracy_score(y_test.values.tolist(), y_pred_df.values.tolist())
        print(f"子集准确率: {subset_acc:.4f}")

        test_results['子集准确率'] = subset_acc
        self.training_report['测试集结果'] = test_results

        return test_results, y_pred_df

    def predict(self, X):
        """对新样本进行多标签预测。

        Args:
            X (pd.DataFrame): 待预测的特征矩阵。

        Returns:
            pd.DataFrame: 预测结果 DataFrame，包含 Label_A、Label_B、Label_C 列
                及 '预测风味' 列（如 "A+B"）。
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
        """保存模型及相关参数到磁盘。

        Args:
            filepath (str, optional): 模型保存路径。默认为 None，
                使用配置文件中的 MODEL_DIR/tobacco_flavor_model.pkl。

        Returns:
            str: 模型保存的文件路径。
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
        """从磁盘加载模型及相关参数。

        Args:
            filepath (str, optional): 模型文件路径。默认为 None，
                使用配置文件中的 MODEL_DIR/tobacco_flavor_model.pkl。

        Returns:
            MultiOutputClassifier: 加载的多标签分类模型。
        """
        if filepath is None:
            filepath = os.path.join(MODEL_DIR, 'tobacco_flavor_model.pkl')

        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.best_params = model_data['best_params']
        self.feature_importance = model_data['feature_importance']

        print(f"模型已从 {filepath} 加载")

        return self.model
