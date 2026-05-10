# -*- coding: utf-8 -*-
"""
烟叶风味多标签分类模型 - 可视化模块
"""

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc
import os

from config import OUTPUT_DIR, FIGURE_DPI, FIGURE_SIZE

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class Visualizer:
    """可视化类"""

    def __init__(self, output_dir=None, figsize=None, dpi=None):
        """初始化可视化器，统一配置图表参数。

        Args:
            output_dir (str, optional): 图表输出目录。默认为 None，使用配置文件中的 OUTPUT_DIR。
            figsize (tuple[int, int], optional): 默认图表尺寸 (宽, 高)。默认为 None，使用配置文件中的 FIGURE_SIZE。
            dpi (int, optional): 图表分辨率。默认为 None，使用配置文件中的 FIGURE_DPI。
        """
        self.output_dir = output_dir or OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)
        self.figsize = figsize or FIGURE_SIZE
        self.dpi = dpi or FIGURE_DPI
        self.figures = []

    def _create_figure(self, nrows=1, ncols=1, title=None, figsize=None):
        """创建并配置 matplotlib 图表对象。

        Args:
            nrows (int, optional): 子图行数。默认为 1。
            ncols (int, optional): 子图列数。默认为 1。
            title (str, optional): 图表总标题。默认为 None。
            figsize (tuple[int, int], optional): 图表尺寸，覆盖默认配置。默认为 None。

        Returns:
            tuple[plt.Figure, np.ndarray]: 包含两个元素的元组：
                - fig (plt.Figure): matplotlib Figure 对象。
                - axes (np.ndarray): Axes 对象数组。
        """
        fig_size = figsize or self.figsize
        fig, axes = plt.subplots(nrows, ncols, figsize=fig_size)
        if title:
            fig.suptitle(title, fontsize=14, fontweight='bold')
        return fig, axes

    def _save_figure(self, fig, filename):
        """保存图表到输出目录并关闭。

        Args:
            fig (plt.Figure): 要保存的 matplotlib Figure 对象。
            filename (str): 输出文件名。

        Returns:
            str: 保存的文件路径。
        """
        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        self.figures.append(filepath)
        print(f"图表已保存: {filepath}")
        return filepath

    def plot_label_distribution(self, y_data, title="标签分布", filename="label_distribution.png"):
        """绘制标签分布柱状图。

        Args:
            y_data (pd.DataFrame): 标签数据，包含 Label_A、Label_B、Label_C 列。
            title (str, optional): 图表标题。默认为 "标签分布"。
            filename (str, optional): 输出文件名。默认为 "label_distribution.png"。

        Returns:
            str: 保存的文件路径。
        """
        fig, axes = self._create_figure(nrows=1, ncols=3, title=title, figsize=(15, 5))

        labels = ['Label_A', 'Label_B', 'Label_C']
        colors = ['#3498db', '#e74c3c', '#2ecc71']

        for i, (label, color) in enumerate(zip(labels, colors)):
            counts = y_data[label].value_counts().sort_index()
            axes[i].bar(['负类(0)', '正类(1)'], counts.values, color=color, alpha=0.7)
            axes[i].set_title(f'{label} 分布')
            axes[i].set_ylabel('样本数量')

            for j, v in enumerate(counts.values):
                axes[i].text(j, v + 0.5, str(v), ha='center', fontsize=12)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_feature_importance(self, feature_importance, top_n=15,
                                filename="feature_importance.png"):
        """绘制特征重要性水平条形图。

        Args:
            feature_importance (pd.DataFrame): 特征重要性 DataFrame，
                包含 '特征'、'平均重要性'、'Label_A重要性'、'Label_B重要性'、'Label_C重要性' 列。
            top_n (int, optional): 显示前 N 个重要特征。默认为 15。
            filename (str, optional): 输出文件名。默认为 "feature_importance.png"。

        Returns:
            str: 保存的文件路径。
        """
        fig, axes = self._create_figure(nrows=2, ncols=2, title='特征重要性分析', figsize=(16, 14))

        top_features = feature_importance.head(top_n)

        ax = axes[0, 0]
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))[::-1]
        ax.barh(range(top_n), top_features['平均重要性'].values[::-1], color=colors)
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(top_features['特征'].values[::-1])
        ax.set_xlabel('重要性')
        ax.set_title('平均特征重要性 (Top {})'.format(top_n))

        for idx, (label, ax) in enumerate(zip(['Label_A', 'Label_B', 'Label_C'],
                                              [axes[0, 1], axes[1, 0], axes[1, 1]])):
            col_name = f'{label}重要性'
            sorted_df = feature_importance.sort_values(col_name, ascending=False).head(top_n)

            colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_n))[::-1]
            ax.barh(range(top_n), sorted_df[col_name].values[::-1], color=colors)
            ax.set_yticks(range(top_n))
            ax.set_yticklabels(sorted_df['特征'].values[::-1])
            ax.set_xlabel('重要性')
            ax.set_title(f'{label} 特征重要性 (Top {top_n})')

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_confusion_matrices(self, y_true, y_pred, filename="confusion_matrices.png"):
        """绘制各标签的混淆矩阵热力图。

        Args:
            y_true (pd.DataFrame): 真实标签，包含 Label_A、Label_B、Label_C 列。
            y_pred (pd.DataFrame): 预测标签，包含 Label_A、Label_B、Label_C 列。
            filename (str, optional): 输出文件名。默认为 "confusion_matrices.png"。

        Returns:
            str: 保存的文件路径。
        """
        fig, axes = self._create_figure(nrows=1, ncols=3, title='各标签混淆矩阵', figsize=(15, 5))

        labels = ['Label_A', 'Label_B', 'Label_C']
        titles = ['风味A', '风味B', '风味C']

        for i, (label, title) in enumerate(zip(labels, titles)):
            cm = confusion_matrix(y_true[label], y_pred[label])

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                       xticklabels=['预测负类', '预测正类'],
                       yticklabels=['实际负类', '实际正类'])
            axes[i].set_title(f'{title} 混淆矩阵')
            axes[i].set_ylabel('实际值')
            axes[i].set_xlabel('预测值')

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_metrics_comparison(self, val_results, test_results,
                                filename="metrics_comparison.png"):
        """绘制验证集与测试集各指标对比柱状图。

        Args:
            val_results (dict): 验证集评估结果字典，各标签包含准确率、精确率、召回率、F1分数。
            test_results (dict): 测试集评估结果字典，各标签包含准确率、精确率、召回率、F1分数。
            filename (str, optional): 输出文件名。默认为 "metrics_comparison.png"。

        Returns:
            str: 保存的文件路径。
        """
        fig, axes = self._create_figure(nrows=2, ncols=2, title='验证集与测试集性能指标对比', figsize=(14, 12))

        labels = ['Label_A', 'Label_B', 'Label_C']
        metrics = ['准确率', '精确率', '召回率', 'F1分数']

        x = np.arange(len(labels))
        width = 0.35

        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]

            val_values = [val_results[label][metric] for label in labels]
            test_values = [test_results[label][metric] for label in labels]

            bars1 = ax.bar(x - width/2, val_values, width, label='验证集', color='#3498db', alpha=0.8)
            bars2 = ax.bar(x + width/2, test_values, width, label='测试集', color='#e74c3c', alpha=0.8)

            ax.set_ylabel(metric)
            ax.set_title(f'{metric}对比')
            ax.set_xticks(x)
            ax.set_xticklabels(['风味A', '风味B', '风味C'])
            ax.legend()
            ax.set_ylim(0, 1.1)

            for bar in bars1:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=9)

            for bar in bars2:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_feature_correlation(self, X, feature_cols, filename="feature_correlation.png"):
        """绘制特征相关性下三角热力图。

        Args:
            X (pd.DataFrame): 特征数据矩阵。
            feature_cols (list[str]): 用于绘图的特征名称列表（最多取前 20 个）。
            filename (str, optional): 输出文件名。默认为 "feature_correlation.png"。

        Returns:
            str: 保存的文件路径。
        """
        cols_to_plot = feature_cols[:min(20, len(feature_cols))]

        fig, ax = self._create_figure(nrows=1, ncols=1, title='特征相关性热力图', figsize=(14, 12))

        corr_matrix = X[cols_to_plot].corr()

        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
                   cmap='RdBu_r', center=0, ax=ax,
                   square=True, linewidths=0.5,
                   annot_kws={'size': 8})

        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_mi_scores(self, mi_scores, filename="mi_scores.png"):
        """绘制各标签的互信息值水平条形图。

        Args:
            mi_scores (dict): 各标签的互信息 DataFrame 字典，key 为标签名，
                value 为包含 '特征'、'互信息值' 列的 DataFrame。
            filename (str, optional): 输出文件名。默认为 "mi_scores.png"。

        Returns:
            str: 保存的文件路径。
        """
        fig, axes = self._create_figure(nrows=1, ncols=3, title='各标签特征互信息值', figsize=(18, 6))

        labels = ['Label_A', 'Label_B', 'Label_C']
        colors = ['#3498db', '#e74c3c', '#2ecc71']

        for i, (label, color) in enumerate(zip(labels, colors)):
            mi_df = mi_scores[label].head(15)

            axes[i].barh(range(len(mi_df)), mi_df['互信息值'].values[::-1], color=color, alpha=0.7)
            axes[i].set_yticks(range(len(mi_df)))
            axes[i].set_yticklabels(mi_df['特征'].values[::-1])
            axes[i].set_xlabel('互信息值')
            axes[i].set_title(f'{label} 互信息值 (Top 15)')
            axes[i].axvline(x=0.05, color='red', linestyle='--', label='阈值=0.05')
            axes[i].legend()

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_data_overview(self, data, feature_cols, filename="data_overview.png"):
        """绘制数据概览组合图（箱线图、类别分布、省份分布、香型分布）。

        Args:
            data (pd.DataFrame): 原始数据 DataFrame。
            feature_cols (list[str]): 特征列名列表。
            filename (str, optional): 输出文件名。默认为 "data_overview.png"。

        Returns:
            str: 保存的文件路径。
        """
        fig, axes = self._create_figure(nrows=2, ncols=2, title='数据概览', figsize=(16, 14))

        ax = axes[0, 0]
        cols_to_plot = feature_cols[:min(10, len(feature_cols))]
        data[cols_to_plot].boxplot(ax=ax, rot=45)
        ax.set_title('主要特征分布箱线图')
        ax.set_ylabel('标准化值')

        ax = axes[0, 1]
        if '样品类别' in data.columns:
            data['样品类别'].value_counts().plot(kind='bar', ax=ax, color='#3498db', alpha=0.7)
            ax.set_title('样品类别分布')
            ax.set_ylabel('数量')
            ax.tick_params(axis='x', rotation=45)

        ax = axes[1, 0]
        if '省份' in data.columns:
            data['省份'].value_counts().head(10).plot(kind='bar', ax=ax, color='#2ecc71', alpha=0.7)
            ax.set_title('省份分布 (Top 10)')
            ax.set_ylabel('数量')
            ax.tick_params(axis='x', rotation=45)

        ax = axes[1, 1]
        if '香型' in data.columns:
            data['香型'].value_counts().plot(kind='pie', ax=ax, autopct='%1.1f%%')
            ax.set_title('香型分布')
            ax.set_ylabel('')

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_rfe_results(self, rfe_features, all_features, filename="rfe_results.png"):
        """绘制 RFE 特征筛选结果图。

        Args:
            rfe_features (list[str]): RFE 选中的特征名称列表。
            all_features (list[str]): 所有候选特征名称列表。
            filename (str, optional): 输出文件名。默认为 "rfe_results.png"。

        Returns:
            str: 保存的文件路径。
        """
        fig, ax = self._create_figure(nrows=1, ncols=1, title=None, figsize=(12, 8))

        feature_status = ['选中' if f in rfe_features else '未选中' for f in all_features]

        colors = ['#2ecc71' if s == '选中' else '#e74c3c' for s in feature_status]

        y_pos = range(len(all_features))
        ax.barh(y_pos, [1] * len(all_features), color=colors, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(all_features)
        ax.set_xlabel('特征选择状态')
        ax.set_title(f'RFE特征筛选结果 (选中 {len(rfe_features)}/{len(all_features)} 个特征)')

        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#2ecc71', label='选中'),
                         Patch(facecolor='#e74c3c', label='未选中')]
        ax.legend(handles=legend_elements, loc='lower right')

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def generate_all_figures(self):
        """返回所有已生成图表的文件路径列表。

        Args:
            无。

        Returns:
            list[str]: 图表文件路径列表。
        """
        return self.figures
