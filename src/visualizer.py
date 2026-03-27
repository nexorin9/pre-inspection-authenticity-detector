"""可视化报告生成模块

生成控制图、趋势对比图、异常标注图等可视化输出（PNG格式），
嵌入报告，帮助用户直观理解美化检测结果。
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')  # 使用非交互式后端
from pathlib import Path
from typing import Any, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.beautification_detector import BeautificationType, InspectionWindow, MultiIndicatorResult
from src.config import DEFAULT_OUTPUT_DIR
from src.spc_engine import AnomalyPoint, ControlLimits

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120


def _ensure_output_dir(output_dir: str) -> Path:
    """确保输出目录存在"""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_control_chart(
    values: np.ndarray,
    dates: np.ndarray,
    control_limits: ControlLimits,
    anomalies: Optional[list[AnomalyPoint]] = None,
    title: Optional[str] = None,
    ylabel: str = "指标值",
    save_path: Optional[str] = None,
    figsize: tuple[int, int] = (14, 6),
    inspection_window: Optional[InspectionWindow] = None
) -> str:
    """绘制 SPC 控制图（含 UCL/CL/LCL 和异常点标注）

    Args:
        values: 数值数组
        dates: 日期数组
        control_limits: 控制限对象
        anomalies: 异常点列表（可选）
        title: 图表标题
        ylabel: Y轴标签
        save_path: 保存路径（可选）
        figsize: 图形尺寸
        inspection_window: 疑似评审窗口（可选）

    Returns:
        保存的文件路径
    """
    fig, ax = plt.subplots(figsize=figsize)

    # 将日期转换为数值用于绘图
    if isinstance(dates, np.ndarray) and np.issubdtype(dates.dtype, np.datetime64):
        x_values = mdates.date2num(dates)
        date_format = True
    else:
        x_values = np.arange(len(values))
        date_format = False

    # 绘制数据点
    ax.plot(x_values, values, 'b-', linewidth=1.5, marker='o', markersize=4, label='指标值')

    # 绘制控制限
    ax.axhline(y=control_limits.ucl, color='r', linestyle='--', linewidth=1.5, label=f'UCL ({control_limits.ucl:.2f})')
    ax.axhline(y=control_limits.cl, color='g', linestyle='-', linewidth=1.5, label=f'CL ({control_limits.cl:.2f})')
    ax.axhline(y=control_limits.lcl, color='r', linestyle='--', linewidth=1.5, label=f'LCL ({control_limits.lcl:.2f})')

    # 填充控制区域
    ax.fill_between(x_values, control_limits.lcl, control_limits.ucl, alpha=0.1, color='gray', label='控制区域')

    # 标注异常点
    if anomalies:
        anomaly_x = []
        anomaly_y = []
        for a in anomalies:
            if date_format:
                # 根据索引找到对应位置
                idx = min(a.index, len(x_values) - 1)
                anomaly_x.append(x_values[idx])
            else:
                anomaly_x.append(a.index)
            anomaly_y.append(a.value)

        ax.scatter(anomaly_x, anomaly_y, color='red', s=100, zorder=5, marker='X', label=f'异常点 ({len(anomalies)}个)')

        # 为异常点添加标注
        for a in anomalies:
            idx = min(a.index, len(x_values) - 1)
            ax.annotate(
                f'{a.rule_name}\n{a.value:.2f}',
                xy=(x_values[idx], a.value),
                xytext=(10, 10),
                textcoords='offset points',
                fontsize=7,
                bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'yellow', 'alpha': 0.7},
                arrowprops={'arrowstyle': '->', 'connectionstyle': 'arc3,rad=0'}
            )

    # 标注疑似评审窗口
    if inspection_window:
        start_idx = inspection_window.start_index
        end_idx = min(inspection_window.end_index + 1, len(x_values) - 1)
        if end_idx > start_idx:
            if date_format:
                window_x = [x_values[start_idx], x_values[end_idx]]
            else:
                window_x = [start_idx, end_idx]

            # 绘制窗口区域
            rect = Rectangle(
                (window_x[0], ax.get_ylim()[0]),
                window_x[1] - window_x[0],
                ax.get_ylim()[1] - ax.get_ylim()[0],
                linewidth=2,
                edgecolor='orange',
                facecolor='orange',
                alpha=0.2,
                label=f'疑似评审窗口 (置信度 {inspection_window.confidence:.1%})'
            )
            ax.add_patch(rect)

    # 设置标题和标签
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('时间', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.legend(loc='upper right', fontsize=9)

    # 设置x轴日期格式
    if date_format:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=45, ha='right')

    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # 保存
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        save_path = str(_ensure_output_dir(DEFAULT_OUTPUT_DIR) / 'control_chart.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.close(fig)
    return save_path


def plot_trend_comparison(
    actual_values: np.ndarray,
    dates: np.ndarray,
    predicted_values: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    title: Optional[str] = None,
    ylabel: str = "指标值",
    save_path: Optional[str] = None,
    figsize: tuple[int, int] = (14, 6),
    inspection_window: Optional[InspectionWindow] = None
) -> str:
    """绘制趋势对比图（实际值 vs 预测基准线）

    Args:
        actual_values: 实际值数组
        dates: 日期数组
        predicted_values: 预测基准线数组
        lower_bound: 置信区间下界
        upper_bound: 置信区间上界
        title: 图表标题
        ylabel: Y轴标签
        save_path: 保存路径（可选）
        figsize: 图形尺寸
        inspection_window: 疑似评审窗口（可选）

    Returns:
        保存的文件路径
    """
    fig, ax = plt.subplots(figsize=figsize)

    # 将日期转换为数值用于绘图
    if isinstance(dates, np.ndarray) and np.issubdtype(dates.dtype, np.datetime64):
        x_values = mdates.date2num(dates)
        date_format = True
    else:
        x_values = np.arange(len(actual_values))
        date_format = False

    # 绘制置信区间
    ax.fill_between(x_values, lower_bound, upper_bound, alpha=0.3, color='lightblue', label='95% 置信区间')

    # 绘制预测基准线
    ax.plot(x_values, predicted_values, 'g--', linewidth=2, label='预测基准线')

    # 绘制实际值
    ax.plot(x_values, actual_values, 'b-', linewidth=1.5, marker='o', markersize=4, label='实际值')

    # 标注疑似评审窗口
    if inspection_window:
        start_idx = inspection_window.start_index
        end_idx = min(inspection_window.end_index + 1, len(x_values) - 1)
        if end_idx > start_idx:
            if date_format:
                window_x = [x_values[start_idx], x_values[end_idx]]
            else:
                window_x = [start_idx, end_idx]

            rect = Rectangle(
                (window_x[0], ax.get_ylim()[0]),
                window_x[1] - window_x[0],
                ax.get_ylim()[1] - ax.get_ylim()[0],
                linewidth=2,
                edgecolor='orange',
                facecolor='orange',
                alpha=0.2,
                label=f'疑似评审窗口 (置信度 {inspection_window.confidence:.1%})'
            )
            ax.add_patch(rect)

    # 设置标题和标签
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('时间', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.legend(loc='upper right', fontsize=9)

    # 设置x轴日期格式
    if date_format:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=45, ha='right')

    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # 保存
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        save_path = str(_ensure_output_dir(DEFAULT_OUTPUT_DIR) / 'trend_comparison.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.close(fig)
    return save_path


def plot_beautification_heatmap(
    multi_result: MultiIndicatorResult,
    title: str = "多指标美化程度热力图",
    save_path: Optional[str] = None,
    figsize: tuple[int, int] = (12, 8)
) -> str:
    """绘制美化程度热力图

    Args:
        multi_result: 多指标美化检测结果
        title: 图表标题
        save_path: 保存路径（可选）
        figsize: 图形尺寸

    Returns:
        保存的文件路径
    """
    # 提取指标和科室信息
    details = multi_result.details
    if not details:
        # 如果没有详情，创建一个空白图
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, '无美化检测数据', ha='center', va='center', fontsize=14)
        ax.axis('off')
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            save_path = str(_ensure_output_dir(DEFAULT_OUTPUT_DIR) / 'beautification_heatmap.png')
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return save_path

    # 构建指标-科室矩阵
    indicators = list({d.indicator for d in details})
    departments = list({d.department for d in details})
    indicators.sort()
    departments.sort()

    # 创建美化得分矩阵
    score_matrix = np.zeros((len(departments), len(indicators)))
    type_matrix = np.zeros((len(departments), len(indicators)))

    for d in details:
        dept_idx = departments.index(d.department)
        ind_idx = indicators.index(d.indicator)
        score_matrix[dept_idx, ind_idx] = d.beautification_score
        # 美化类型编码：NONE=0, TREND=1, THRESHOLD=2, MIXED=3
        if d.beautification_type == BeautificationType.TREND_BEAUTIFICATION:
            type_matrix[dept_idx, ind_idx] = 1
        elif d.beautification_type == BeautificationType.THRESHOLD_BEAUTIFICATION:
            type_matrix[dept_idx, ind_idx] = 2
        elif d.beautification_type == BeautificationType.MIXED:
            type_matrix[dept_idx, ind_idx] = 3

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # 左图：美化得分热力图
    im1 = axes[0].imshow(score_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=100)
    axes[0].set_xticks(np.arange(len(indicators)))
    axes[0].set_yticks(np.arange(len(departments)))
    axes[0].set_xticklabels(indicators, rotation=45, ha='right', fontsize=9)
    axes[0].set_yticklabels(departments, fontsize=9)
    axes[0].set_title('美化得分 (0-100)', fontsize=12)

    # 添加数值标注
    for i in range(len(departments)):
        for j in range(len(indicators)):
            score = score_matrix[i, j]
            color = 'white' if score > 60 else 'black'
            axes[0].text(j, i, f'{score:.0f}', ha='center', va='center', color=color, fontsize=8)

    plt.colorbar(im1, ax=axes[0], shrink=0.8, label='美化得分')

    # 右图：美化类型热力图
    cmap_types = matplotlib.colors.ListedColormap(['#90EE90', '#FFD700', '#FFA500', '#FF4500'])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm = matplotlib.colors.BoundaryNorm(bounds, cmap_types.N)

    axes[1].imshow(type_matrix, cmap=cmap_types, aspect='auto', norm=norm)
    axes[1].set_xticks(np.arange(len(indicators)))
    axes[1].set_yticks(np.arange(len(departments)))
    axes[1].set_xticklabels(indicators, rotation=45, ha='right', fontsize=9)
    axes[1].set_yticklabels(departments, fontsize=9)
    axes[1].set_title('美化类型', fontsize=12)

    # 添加类型标注
    type_labels = {0: '无', 1: '趋势', 2: '阈值', 3: '混合'}
    for i in range(len(departments)):
        for j in range(len(indicators)):
            type_val = type_matrix[i, j]
            axes[1].text(j, i, type_labels.get(type_val, ''), ha='center', va='center', color='black', fontsize=8)

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#90EE90', label='无美化'),
        Patch(facecolor='#FFD700', label='趋势美化'),
        Patch(facecolor='#FFA500', label='阈值美化'),
        Patch(facecolor='#FF4500', label='混合美化')
    ]
    axes[1].legend(handles=legend_elements, loc='upper right', fontsize=8)

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    # 保存
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        save_path = str(_ensure_output_dir(DEFAULT_OUTPUT_DIR) / 'beautification_heatmap.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.close(fig)
    return save_path


def plot_inspection_window(
    values: np.ndarray,
    dates: np.ndarray,
    inspection_window: InspectionWindow,
    beautification_score: float,
    title: Optional[str] = None,
    ylabel: str = "指标值",
    save_path: Optional[str] = None,
    figsize: tuple[int, int] = (14, 6)
) -> str:
    """在时间轴上标注疑似评审时间窗口

    Args:
        values: 数值数组
        dates: 日期数组
        inspection_window: 疑似评审窗口对象
        beautification_score: 美化得分
        title: 图表标题
        ylabel: Y轴标签
        save_path: 保存路径（可选）
        figsize: 图形尺寸

    Returns:
        保存的文件路径
    """
    fig, ax = plt.subplots(figsize=figsize)

    # 将日期转换为数值用于绘图
    if isinstance(dates, np.ndarray) and np.issubdtype(dates.dtype, np.datetime64):
        x_values = mdates.date2num(dates)
        date_format = True
    else:
        x_values = np.arange(len(values))
        date_format = False

    # 绘制数据点
    ax.plot(x_values, values, 'b-', linewidth=1.5, marker='o', markersize=4, label='指标值')

    # 计算基线（窗口前的均值）
    if inspection_window.start_index > 0:
        baseline = np.mean(values[:inspection_window.start_index])
    else:
        baseline = np.mean(values)

    # 绘制基线
    ax.axhline(y=baseline, color='gray', linestyle=':', linewidth=1.5, label=f'基线 ({baseline:.2f})')

    # 获取窗口范围
    start_idx = inspection_window.start_index
    end_idx = min(inspection_window.end_index + 1, len(x_values) - 1)

    if date_format:
        window_x = [x_values[start_idx], x_values[end_idx]]
    else:
        window_x = [start_idx, end_idx]

    # 绘制评审窗口
    y_min, y_max = ax.get_ylim()
    rect = Rectangle(
        (window_x[0], y_min),
        window_x[1] - window_x[0],
        y_max - y_min,
        linewidth=3,
        edgecolor='red',
        facecolor='red',
        alpha=0.15,
        label=f'疑似评审窗口 (第{start_idx+1}-{end_idx+1}周)'
    )
    ax.add_patch(rect)

    # 标注窗口起止点
    ax.axvline(x=x_values[start_idx], color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.axvline(x=x_values[end_idx], color='red', linestyle='--', linewidth=1.5, alpha=0.7)

    # 计算改善幅度
    window_values = values[start_idx:end_idx + 1]
    if len(window_values) > 0 and baseline != 0:
        improvement = (baseline - np.mean(window_values)) / baseline * 100
        improvement_text = f'改善 {improvement:.1f}%'
    else:
        improvement_text = ''

    # 添加信息框
    info_text = (
        f'疑似评审窗口信息\n'
        f'━━━━━━━━━━━━━\n'
        f'起始周: 第{start_idx + 1}周\n'
        f'持续周数: {inspection_window.duration_weeks}周\n'
        f'置信度: {inspection_window.confidence:.1%}\n'
        f'美化得分: {beautification_score:.1f}/100\n'
        f'{improvement_text}'
    )

    props = {'boxstyle': 'round,pad=0.5', 'facecolor': 'wheat', 'alpha': 0.9}
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=9,
             verticalalignment='top', bbox=props, family='monospace')

    # 设置标题和标签
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    else:
        ax.set_title(f'评审时间窗口检测（美化得分: {beautification_score:.1f}）', fontsize=14, fontweight='bold')
    ax.set_xlabel('时间', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.legend(loc='upper right', fontsize=9)

    # 设置x轴日期格式
    if date_format:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=45, ha='right')

    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # 保存
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        save_path = str(_ensure_output_dir(DEFAULT_OUTPUT_DIR) / 'inspection_window.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.close(fig)
    return save_path


def plot_department_ranking(
    department_scores: dict[str, float],
    title: str = "科室美化程度排名",
    save_path: Optional[str] = None,
    figsize: tuple[int, int] = (10, 6)
) -> str:
    """生成科室美化程度排名图

    Args:
        department_scores: 科室-得分字典
        title: 图表标题
        save_path: 保存路径（可选）
        figsize: 图形尺寸

    Returns:
        保存的文件路径
    """
    # 排序
    sorted_depts = sorted(department_scores.items(), key=lambda x: x[1], reverse=True)
    departments = [d[0] for d in sorted_depts]
    scores = [d[1] for d in sorted_depts]

    fig, ax = plt.subplots(figsize=figsize)

    # 根据得分设置颜色
    colors = []
    for score in scores:
        if score >= 60:
            colors.append('#FF4500')  # 高风险 - 橙红
        elif score >= 40:
            colors.append('#FFD700')  # 中风险 - 黄色
        else:
            colors.append('#90EE90')  # 低风险 - 浅绿

    bars = ax.barh(departments, scores, color=colors, edgecolor='black', linewidth=0.5)

    # 添加数值标签
    for bar, score in zip(bars, scores):
        width = bar.get_width()
        ax.text(width + 1, bar.get_y() + bar.get_height() / 2,
                f'{score:.1f}', ha='left', va='center', fontsize=10)

    # 添加参考线
    ax.axvline(x=50, color='orange', linestyle='--', linewidth=1.5, alpha=0.7, label='警戒线 (50)')
    ax.axvline(x=70, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='高风险线 (70)')

    ax.set_xlabel('美化得分', fontsize=11)
    ax.set_ylabel('科室', fontsize=11)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlim(0, max(scores) * 1.15 if scores else 100)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()

    # 保存
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        save_path = str(_ensure_output_dir(DEFAULT_OUTPUT_DIR) / 'department_ranking.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.close(fig)
    return save_path


def plot_batch_summary(
    batch_results: list[dict[str, Any]],
    save_path: Optional[str] = None,
    figsize: tuple[int, int] = (14, 10)
) -> str:
    """生成批量分析总览图

    Args:
        batch_results: 批量分析结果列表，每个元素包含 file_name, overall_score, risk_level 等
        save_path: 保存路径（可选）
        figsize: 图形尺寸

    Returns:
        保存的文件路径
    """
    if not batch_results:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, '无批量分析结果', ha='center', va='center', fontsize=14)
        ax.axis('off')
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            save_path = str(_ensure_output_dir(DEFAULT_OUTPUT_DIR) / 'batch_summary.png')
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return save_path

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # 图1：综合得分排名
    ax1 = axes[0, 0]
    sorted_results = sorted(batch_results, key=lambda x: x.get('overall_score', 0), reverse=True)
    file_names = [r.get('file_name', f'文件{i}') for i, r in enumerate(sorted_results)]
    overall_scores = [r.get('overall_score', 0) for r in sorted_results]

    colors = []
    for score in overall_scores:
        if score >= 60:
            colors.append('#FF4500')
        elif score >= 40:
            colors.append('#FFD700')
        else:
            colors.append('#90EE90')

    ax1.barh(range(len(file_names)), overall_scores, color=colors)
    ax1.set_yticks(range(len(file_names)))
    ax1.set_yticklabels(file_names, fontsize=9)
    ax1.set_xlabel('综合美化得分')
    ax1.set_title('各文件美化得分排名', fontweight='bold')
    ax1.axvline(x=50, color='orange', linestyle='--', alpha=0.7)

    # 图2：风险等级分布
    ax2 = axes[0, 1]
    risk_counts = {'low': 0, 'medium': 0, 'high': 0}
    for r in batch_results:
        level = r.get('risk_level', 'low')
        if level in risk_counts:
            risk_counts[level] += 1

    risk_labels = list(risk_counts.keys())
    risk_values = list(risk_counts.values())
    risk_colors = ['#90EE90', '#FFD700', '#FF4500']

    ax2.pie(risk_values, labels=risk_labels, autopct='%1.1f%%', colors=risk_colors, startangle=90)
    ax2.set_title('风险等级分布', fontweight='bold')

    # 图3：科室得分热力图
    ax3 = axes[1, 0]
    all_dept_scores = {}
    for r in batch_results:
        dept_scores = r.get('department_scores', {})
        for dept, score in dept_scores.items():
            if dept not in all_dept_scores:
                all_dept_scores[dept] = []
            all_dept_scores[dept].append(score)

    if all_dept_scores:
        dept_names = list(all_dept_scores.keys())
        avg_scores = [np.mean(scores) for scores in all_dept_scores.values()]

        ax3.bar(dept_names, avg_scores, color=['#FF4500' if s >= 60 else '#FFD700' if s >= 40 else '#90EE90' for s in avg_scores])
        ax3.set_xlabel('科室')
        ax3.set_ylabel('平均美化得分')
        ax3.set_title('各科室平均美化得分', fontweight='bold')
        ax3.tick_params(axis='x', rotation=45)
        ax3.axhline(y=50, color='orange', linestyle='--', alpha=0.7)

    # 图4：摘要统计
    ax4 = axes[1, 1]
    ax4.axis('off')

    total_files = len(batch_results)
    avg_score = np.mean(overall_scores) if overall_scores else 0
    high_risk_count = risk_counts['high']
    suspected_count = sum(1 for r in batch_results if r.get('overall_score', 0) >= 50)

    summary_text = (
        f'批量分析摘要\n'
        f'━━━━━━━━━━━━━━━\n'
        f'分析文件数: {total_files}\n'
        f'平均美化得分: {avg_score:.1f}\n'
        f'高风险文件: {high_risk_count}\n'
        f'疑似美化文件: {suspected_count}\n'
        f'━━━━━━━━━━━━━━━\n'
        f'高风险: {high_risk_count} 个文件\n'
        f'中风险: {risk_counts["medium"]} 个文件\n'
        f'低风险: {risk_counts["low"]} 个文件'
    )

    ax4.text(0.3, 0.5, summary_text, fontsize=12, family='monospace',
             verticalalignment='center', bbox={'boxstyle': 'round', 'facecolor': 'wheat', 'alpha': 0.5})

    fig.suptitle('批量分析总览报告', fontsize=16, fontweight='bold')
    plt.tight_layout()

    # 保存
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        save_path = str(_ensure_output_dir(DEFAULT_OUTPUT_DIR) / 'batch_summary.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.close(fig)
    return save_path


def save_report_figures(
    output_dir: str,
    spc_result: Optional[dict[str, Any]] = None,
    baseline_result: Optional[dict[str, Any]] = None,
    beautification_result: Optional[dict[str, Any]] = None,
    multi_beautification_result: Optional[MultiIndicatorResult] = None,
    df: Optional[pd.DataFrame] = None,
    indicator: Optional[str] = None,
    department: Optional[str] = None
) -> dict[str, str]:
    """将所有图表保存到 output/ 目录

    Args:
        output_dir: 输出目录路径
        spc_result: SPC 分析结果字典
        baseline_result: 基线预测结果字典
        beautification_result: 美化检测结果字典
        multi_beautification_result: 多指标美化检测结果
        df: 原始 DataFrame
        indicator: 指标名称
        department: 科室名称

    Returns:
        保存的文件路径字典
    """
    _ensure_output_dir(output_dir)
    saved_files = {}

    # 1. 控制图
    if spc_result is not None and df is not None and indicator is not None:
        try:
            # 获取数据
            mask = df["indicator"] == indicator
            if department and "department" in df.columns:
                mask = mask & (df["department"] == department)
            subset = df[mask].sort_values("date")
            values = subset["value"].values
            dates = subset["date"].values

            # 获取控制限
            ctrl_limits = spc_result.get("control_limits", {})
            from src.spc_engine import ControlLimits
            cl = ControlLimits(
                ucl=ctrl_limits.get("ucl", 0),
                cl=ctrl_limits.get("cl", 0),
                lcl=ctrl_limits.get("lcl", 0),
                sigma=ctrl_limits.get("sigma", 0)
            )

            # 获取异常点
            anomalies_data = spc_result.get("anomalies", [])
            anomalies = [
                AnomalyPoint(
                    index=a["index"],
                    date=a["date"],
                    value=a["value"],
                    rule_name=a["rule"],
                    description=a["description"]
                )
                for a in anomalies_data
            ]

            # 获取评审窗口
            inspection_window = None
            if beautification_result and "inspection_window" in beautification_result:
                iw = beautification_result["inspection_window"]
                if iw:
                    from src.beautification_detector import InspectionWindow
                    inspection_window = InspectionWindow(
                        start_index=iw["start_index"],
                        end_index=iw["end_index"],
                        start_date=iw["start_date"],
                        end_date=iw["end_date"],
                        duration_weeks=iw["duration_weeks"],
                        confidence=iw["confidence"]
                    )

            title = f'{indicator} - SPC 控制图'
            if department:
                title = f'{indicator}（{department}）- SPC 控制图'

            path = os.path.join(output_dir, 'control_chart.png')
            plot_control_chart(
                values, dates, cl, anomalies,
                title=title,
                ylabel=indicator,
                save_path=path,
                inspection_window=inspection_window
            )
            saved_files['control_chart'] = path
        except Exception as e:
            saved_files['control_chart'] = f'Error: {str(e)}'

    # 2. 趋势对比图
    if baseline_result is not None and df is not None and indicator is not None:
        try:
            mask = df["indicator"] == indicator
            if department and "department" in df.columns:
                mask = mask & (df["department"] == department)
            subset = df[mask].sort_values("date")
            values = subset["value"].values
            dates = subset["date"].values

            rolling_baseline = baseline_result.get("rolling_baseline", {})
            baseline_values = rolling_baseline.get("values", values)
            intervals = rolling_baseline.get("intervals", [])
            lower_bounds = [ci[0] for ci in intervals]
            upper_bounds = [ci[1] for ci in intervals]

            # 获取评审窗口
            inspection_window = None
            if beautification_result and "inspection_window" in beautification_result:
                iw = beautification_result["inspection_window"]
                if iw:
                    from src.beautification_detector import InspectionWindow
                    inspection_window = InspectionWindow(
                        start_index=iw["start_index"],
                        end_index=iw["end_index"],
                        start_date=iw["start_date"],
                        end_date=iw["end_date"],
                        duration_weeks=iw["duration_weeks"],
                        confidence=iw["confidence"]
                    )

            title = f'{indicator} - 趋势对比'
            if department:
                title = f'{indicator}（{department}）- 趋势对比'

            path = os.path.join(output_dir, 'trend_comparison.png')
            plot_trend_comparison(
                values, dates,
                np.array(baseline_values),
                np.array(lower_bounds),
                np.array(upper_bounds),
                title=title,
                ylabel=indicator,
                save_path=path,
                inspection_window=inspection_window
            )
            saved_files['trend_comparison'] = path
        except Exception as e:
            saved_files['trend_comparison'] = f'Error: {str(e)}'

    # 3. 美化热力图
    if multi_beautification_result is not None:
        try:
            path = os.path.join(output_dir, 'beautification_heatmap.png')
            plot_beautification_heatmap(
                multi_beautification_result,
                title='多指标美化程度分析',
                save_path=path
            )
            saved_files['beautification_heatmap'] = path
        except Exception as e:
            saved_files['beautification_heatmap'] = f'Error: {str(e)}'

    # 4. 评审窗口图
    if beautification_result is not None and df is not None and indicator is not None:
        try:
            iw = beautification_result.get("inspection_window")
            if iw:
                mask = df["indicator"] == indicator
                if department and "department" in df.columns:
                    mask = mask & (df["department"] == department)
                subset = df[mask].sort_values("date")
                values = subset["value"].values
                dates = subset["date"].values

                from src.beautification_detector import InspectionWindow
                inspection_window = InspectionWindow(
                    start_index=iw["start_index"],
                    end_index=iw["end_index"],
                    start_date=iw["start_date"],
                    end_date=iw["end_date"],
                    duration_weeks=iw["duration_weeks"],
                    confidence=iw["confidence"]
                )

                title = f'{indicator} - 评审时间窗口'
                if department:
                    title = f'{indicator}（{department}）- 评审时间窗口'

                path = os.path.join(output_dir, 'inspection_window.png')
                plot_inspection_window(
                    values, dates,
                    inspection_window,
                    beautification_result.get("beautification_score", 0),
                    title=title,
                    ylabel=indicator,
                    save_path=path
                )
                saved_files['inspection_window'] = path
        except Exception as e:
            saved_files['inspection_window'] = f'Error: {str(e)}'

    # 5. 科室排名图
    if multi_beautification_result is not None:
        try:
            dept_scores = multi_beautification_result.department_scores
            if dept_scores:
                path = os.path.join(output_dir, 'department_ranking.png')
                plot_department_ranking(
                    dept_scores,
                    title='科室美化程度排名',
                    save_path=path
                )
                saved_files['department_ranking'] = path
        except Exception as e:
            saved_files['department_ranking'] = f'Error: {str(e)}'

    return saved_files
