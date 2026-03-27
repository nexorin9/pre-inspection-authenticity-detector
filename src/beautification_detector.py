"""检前美化模式识别引擎

核心算法：结合 SPC 控制限和 ITS（中断时间序列）方法，
识别检前 4-8 周内的系统性美化模式。

检测逻辑：
1. 识别数据连续变好 ≥3 周的疑似评审窗口
2. 计算美化得分（综合 SPC 偏离度和趋势异常）
3. 区分"趋势美化"和"阈值美化"
4. 对多指标批量检测并综合评分
"""
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.spc_engine import apply_western_electric_rules, calculate_control_limits


class BeautificationType(Enum):
    """美化类型枚举"""
    NONE = "none"                          # 无美化
    TREND_BEAUTIFICATION = "trend"         # 趋势美化（持续变好）
    THRESHOLD_BEAUTIFICATION = "threshold" # 阈值美化（刚好卡在临界点）
    MIXED = "mixed"                         # 混合类型


@dataclass
class InspectionWindow:
    """疑似评审时间窗口"""
    start_index: int
    end_index: int
    start_date: Any
    end_date: Any
    duration_weeks: int
    confidence: float  # 置信度 0-1


@dataclass
class IndicatorBeautificationResult:
    """单个指标的美化检测结果"""
    indicator: str
    department: str
    beautification_score: float  # 0-100 美化得分
    beautification_type: BeautificationType
    is_suspected: bool  # 是否疑似美化
    inspection_window: Optional[InspectionWindow]
    trend_score: float  # 趋势异常得分 0-100
    threshold_score: float  # 阈值异常得分 0-100
    spc_deviation_score: float  # SPC 偏离得分 0-100
    consecutive_improving_weeks: int  # 连续变好周数
    improvement_magnitude: float  # 改善幅度（相对于基线）
    description: str  # 结果描述


@dataclass
class MultiIndicatorResult:
    """多指标综合美化检测结果"""
    overall_score: float  # 综合美化得分 0-100
    suspected_indicators: list[str]  # 疑似美化指标列表
    clean_indicators: list[str]  # 无明显美化指标列表
    department_scores: dict[str, float]  # 各科室美化得分
    risk_level: str  # 风险等级：low/medium/high
    details: list[IndicatorBeautificationResult]  # 各指标详情


def detect_consecutive_improvement(
    values: np.ndarray,
    min_weeks: int = 3,
    tolerance: float = 0.01
) -> list[int]:
    """检测连续改善的起始点

    Args:
        values: 数值数组
        min_weeks: 最小连续改善周数
        tolerance: 容差（改善小于此值视为无改善）

    Returns:
        连续改善 ≥min_weeks 的起始索引列表
    """
    if len(values) < min_weeks:
        return []

    improving_starts = []

    for i in range(len(values) - min_weeks + 1):
        window = values[i:i + min_weeks]
        # 检查是否单调递增（对于"越低越好"指标如平均住院日）
        # 或者单调递减（对于"越高越好"指标如床位周转率）
        # 这里使用相对变化判断

        is_improving = True
        for j in range(1, len(window)):
            # 变化太小视为无变化
            if abs(window[j] - window[j-1]) < tolerance:
                continue
            # 判断是改善还是恶化（简化：假设所有指标都是"越低越好"如住院日、感染率）
            # 后续可以根据指标类型调整
            if window[j] >= window[j-1]:  # 值变大（恶化）
                is_improving = False
                break

        if is_improving:
            improving_starts.append(i)

    return improving_starts


def detect_pre_inspection_window(
    df: pd.DataFrame,
    indicator: str,
    department: Optional[str] = None,
    date_col: str = "date",
    value_col: str = "value",
    min_consecutive_weeks: int = 3,
    max_window_weeks: int = 8
) -> Optional[InspectionWindow]:
    """自动识别疑似评审时间窗口

    检测逻辑：
    1. 寻找数据连续变好 ≥min_consecutive_weeks 的区间
    2. 窗口长度通常为 4-8 周（评审准备期）
    3. 计算窗口置信度

    Args:
        df: DataFrame
        indicator: 指标名称
        department: 科室名称（可选）
        date_col: 日期列名
        value_col: 数值列名
        min_consecutive_weeks: 最小连续变好周数
        max_window_weeks: 最大窗口周数

    Returns:
        InspectionWindow 对象，如果未检测到则返回 None
    """
    # 筛选数据
    mask = df["indicator"] == indicator
    if department and "department" in df.columns:
        mask = mask & (df["department"] == department)

    subset = df[mask].copy()

    if len(subset) < min_consecutive_weeks + 4:  # 至少需要一些基线数据
        return None

    # 按日期排序
    if date_col in subset.columns:
        subset = subset.sort_values(date_col)

    values = subset[value_col].values
    dates = subset[date_col].values

    # 检测连续改善的起始点
    improving_starts = detect_consecutive_improvement(values, min_consecutive_weeks)

    if not improving_starts:
        return None

    # 对于每个可能的起始点，评估窗口质量
    best_window = None
    best_confidence = 0.0

    for start_idx in improving_starts:
        # 评估从起始点开始的改善持续情况
        window_values = values[start_idx:]

        if len(window_values) < 2:
            continue

        # 计算改善持续周数和改善幅度
        consecutive_count = 1
        for i in range(1, len(window_values)):
            if window_values[i] < window_values[i-1] - 0.001:  # 有明显改善
                consecutive_count += 1
            else:
                break

        if consecutive_count < min_consecutive_weeks:
            continue

        # 限制最大窗口
        end_idx = min(start_idx + consecutive_count, start_idx + max_window_weeks, len(values))
        actual_weeks = end_idx - start_idx

        # 计算改善幅度（相对于基线）
        baseline = np.mean(values[:start_idx]) if start_idx > 0 else np.mean(values[:4])
        if baseline == 0:
            baseline = 1.0

        improvement = (baseline - window_values[0]) / baseline * 100  # 百分比

        # 计算置信度：结合持续周数和改善幅度
        # 周数因素（越长越可疑）
        duration_score = min(1.0, actual_weeks / 6.0)  # 6周为理想窗口

        # 改善幅度因素（越大越可疑但要合理）
        magnitude_score = min(1.0, abs(improvement) / 20.0)  # 20%为典型大幅改善

        # 稳定性因素（改善过程中波动小更可疑）
        if actual_weeks > 1:
            volatility = np.std(window_values[:actual_weeks]) / (np.mean(window_values[:actual_weeks]) + 1e-10)
            stability_score = max(0.0, 1.0 - volatility * 10)
        else:
            stability_score = 0.5

        confidence = (duration_score * 0.4 + magnitude_score * 0.3 + stability_score * 0.3)

        if confidence > best_confidence:
            best_confidence = confidence
            best_window = InspectionWindow(
                start_index=start_idx,
                end_index=end_idx - 1,
                start_date=dates[start_idx],
                end_date=dates[end_idx - 1],
                duration_weeks=actual_weeks,
                confidence=confidence
            )

    return best_window


def calculate_trend_score(
    values: np.ndarray,
    window: Optional[InspectionWindow] = None
) -> tuple[float, int]:
    """计算趋势异常得分

    检测是否存在持续的单调改善趋势（美化特征）

    Args:
        values: 数值数组
        window: 可选的疑似窗口

    Returns:
        (趋势得分 0-100, 连续变好周数)
    """
    if len(values) < 4:
        return 0.0, 0

    # 使用窗口数据或全部数据
    if window is not None:
        start, end = window.start_index, window.end_index + 1
        window_values = values[start:end]
    else:
        window_values = values

    if len(window_values) < 3:
        return 0.0, 0

    # 计算趋势（线性回归斜率）
    x = np.arange(len(window_values))
    try:
        slope = np.polyfit(x, window_values, 1)[0]
    except Exception:
        slope = 0.0

    # 标准化斜率（相对于均值）
    mean_val = np.mean(window_values)
    if mean_val == 0:
        mean_val = 1.0
    normalized_slope = slope / mean_val * 100  # 百分比变化/周

    # 计算连续下降（或上升，取决于指标类型）的周数
    consecutive_count = 1
    max_consecutive = 1
    for i in range(1, len(window_values)):
        # 假设"越低越好"指标
        if window_values[i] <= window_values[i-1] - 0.001:
            consecutive_count += 1
            max_consecutive = max(max_consecutive, consecutive_count)
        else:
            consecutive_count = 1

    # 趋势得分
    # 1. 斜率为负且绝对值较大（假设越低越好）
    # 2. 连续改善周数越多
    slope_score = min(100.0, abs(normalized_slope) * 50)

    # 连续改善得分（3周开始可疑，6周以上高度可疑）
    consecutive_score = min(100.0, max_consecutive * 15)

    trend_score = slope_score * 0.5 + consecutive_score * 0.5

    return min(100.0, trend_score), max_consecutive


def calculate_threshold_score(
    values: np.ndarray,
    window: Optional[InspectionWindow] = None,
    threshold_ratio: float = 0.05
) -> float:
    """计算阈值异常得分

    检测是否存在"刚好卡在临界点"的美化模式

    Args:
        values: 数值数组
        window: 可选的疑似窗口
        threshold_ratio: 临界点容差比例（距临界点5%以内视为可疑）

    Returns:
        阈值得分 0-100
    """
    if len(values) < 4:
        return 0.0

    # 使用窗口数据或全部数据
    if window is not None:
        start, end = window.start_index, window.end_index + 1
        window_values = values[start:end]
    else:
        window_values = values[-8:]  # 只看最近8周

    if len(window_values) < 2:
        return 0.0

    # 计算控制限
    try:
        limits = calculate_control_limits(values)
    except Exception:
        return 0.0

    # 检测是否有值"刚好"落在临界点附近
    threshold_violations = 0
    for val in window_values:
        # 距离 UCL 或 LCL 很近但未超过
        if val < limits.ucl and val > limits.ucl * (1 - threshold_ratio):
            threshold_violations += 1
        elif val > limits.lcl and val < limits.lcl * (1 + threshold_ratio):
            threshold_violations += 1

    # 阈值得分
    if len(window_values) == 0:
        return 0.0

    threshold_score = min(100.0, (threshold_violations / len(window_values)) * 100 * 3)

    # 额外检测：如果值都在控制限内但非常接近，尤其是单一方向聚集
    # 例如所有值都在 UCL-5% 到 UCL 之间
    ucl_proximity = [val for val in window_values if limits.ucl * (1 - threshold_ratio) < val < limits.ucl]
    lcl_proximity = [val for val in window_values if limits.lcl < val < limits.lcl * (1 + threshold_ratio)]

    if len(ucl_proximity) / len(window_values) > 0.7:
        threshold_score += 20
    if len(lcl_proximity) / len(window_values) > 0.7:
        threshold_score += 20

    return min(100.0, threshold_score)


def calculate_spc_deviation_score(
    df: pd.DataFrame,
    indicator: str,
    department: Optional[str] = None,
    window: Optional[InspectionWindow] = None,
    date_col: str = "date",
    value_col: str = "value"
) -> float:
    """计算 SPC 偏离得分

    使用 SPC 控制限检测异常点比例

    Args:
        df: DataFrame
        indicator: 指标名称
        department: 科室名称
        window: 可选的疑似窗口
        date_col: 日期列名
        value_col: 数值列名

    Returns:
        SPC 偏离得分 0-100
    """
    # 筛选数据
    mask = df["indicator"] == indicator
    if department and "department" in df.columns:
        mask = mask & (df["department"] == department)

    subset = df[mask].copy()

    if len(subset) < 4:
        return 0.0

    # 按日期排序
    if date_col in subset.columns:
        subset = subset.sort_values(date_col)

    values = subset[value_col].values

    # 计算控制限
    try:
        limits = calculate_control_limits(values)
    except Exception:
        return 0.0

    # 检测控制限偏离
    if window is not None:
        start, end = window.start_index, window.end_index + 1
        window_values = values[start:end]
    else:
        window_values = values[-8:]

    if len(window_values) == 0:
        return 0.0

    # 计算超出控制限的点比例
    violations = sum(1 for v in window_values if v > limits.ucl or v < limits.lcl)
    deviation_ratio = violations / len(window_values)

    # 同时检测趋势规则异常
    anomalies = apply_western_electric_rules(values)
    window_anomalies = [a for a in anomalies if window.start_index <= a.index <= window.end_index] if window else []

    # 综合得分
    control_limit_score = min(100.0, deviation_ratio * 100 * 5)  # 超出控制限最可疑
    rule_score = min(100.0, len(window_anomalies) * 20)  # 每条规则触发加20分

    return min(100.0, control_limit_score * 0.6 + rule_score * 0.4)


def calculate_beautification_score(
    trend_score: float,
    threshold_score: float,
    spc_deviation_score: float,
    window_confidence: float = 0.5
) -> float:
    """综合计算美化得分

    Args:
        trend_score: 趋势异常得分
        threshold_score: 阈值异常得分
        spc_deviation_score: SPC 偏离得分
        window_confidence: 窗口置信度

    Returns:
        综合美化得分 0-100
    """
    # 加权平均：趋势最重要，SPC 次之，阈值参考
    score = (
        trend_score * 0.40 +
        spc_deviation_score * 0.35 +
        threshold_score * 0.15 +
        window_confidence * 100 * 0.10
    )

    return min(100.0, score)


def classify_beautification_type(
    trend_score: float,
    threshold_score: float
) -> BeautificationType:
    """区分美化类型

    Args:
        trend_score: 趋势得分
        threshold_score: 阈值得分

    Returns:
        美化类型
    """
    TREND_THRESHOLD = 40.0
    THRESHOLD_DETECTION_THRESHOLD = 30.0

    if trend_score < TREND_THRESHOLD and threshold_score < THRESHOLD_DETECTION_THRESHOLD:
        return BeautificationType.NONE
    elif trend_score >= TREND_THRESHOLD and threshold_score < THRESHOLD_DETECTION_THRESHOLD:
        return BeautificationType.TREND_BEAUTIFICATION
    elif trend_score < TREND_THRESHOLD and threshold_score >= THRESHOLD_DETECTION_THRESHOLD:
        return BeautificationType.THRESHOLD_BEAUTIFICATION
    else:
        return BeautificationType.MIXED


def generate_anomaly_summary(
    result: IndicatorBeautificationResult
) -> str:
    """生成指标异常摘要

    Args:
        result: 美化检测结果

    Returns:
        摘要描述字符串
    """
    if result.beautification_type == BeautificationType.NONE:
        return f"指标 {result.indicator} 未检测到明显美化模式。"

    window_info = ""
    if result.inspection_window:
        window_info = f"疑似评审窗口：第 {result.inspection_window.start_index + 1} 周至第 {result.inspection_window.end_index + 1} 周（置信度 {result.inspection_window.confidence:.1%}）。"

    type_desc = {
        BeautificationType.TREND_BEAUTIFICATION: "趋势美化",
        BeautificationType.THRESHOLD_BEAUTIFICATION: "阈值美化",
        BeautificationType.MIXED: "混合美化"
    }.get(result.beautification_type, "未知")

    return (
        f"指标 {result.indicator}（{result.department}）检测到 {type_desc} 模式。 "
        f"美化得分：{result.beautification_score:.1f}/100。 "
        f"连续变好 {result.consecutive_improving_weeks} 周，改善幅度 {result.improvement_magnitude:.1f}%。 "
        f"{window_info}"
        f"趋势得分 {result.trend_score:.1f}，阈值得分 {result.threshold_score:.1f}，SPC偏离得分 {result.spc_deviation_score:.1f}。"
    )


def detect_beautification(
    df: pd.DataFrame,
    indicator: str,
    department: Optional[str] = None,
    date_col: str = "date",
    value_col: str = "value",
    beautification_threshold: float = 50.0,
    min_consecutive_weeks: int = 3
) -> IndicatorBeautificationResult:
    """检测单个指标的美化模式

    Args:
        df: DataFrame
        indicator: 指标名称
        department: 科室名称（可选）
        date_col: 日期列名
        value_col: 数值列名
        beautification_threshold: 美化得分阈值，超过此值认为疑似美化
        min_consecutive_weeks: 最小连续变好周数

    Returns:
        IndicatorBeautificationResult 美化检测结果
    """
    # 筛选数据
    mask = df["indicator"] == indicator
    if department and "department" in df.columns:
        mask = mask & (df["department"] == department)

    subset = df[mask].copy()

    if len(subset) == 0:
        return IndicatorBeautificationResult(
            indicator=indicator,
            department=department or "全院",
            beautification_score=0.0,
            beautification_type=BeautificationType.NONE,
            is_suspected=False,
            inspection_window=None,
            trend_score=0.0,
            threshold_score=0.0,
            spc_deviation_score=0.0,
            consecutive_improving_weeks=0,
            improvement_magnitude=0.0,
            description=f"未找到指标 {indicator}" + (f" 和科室 {department}" if department else "")
        )

    # 按日期排序
    if date_col in subset.columns:
        subset = subset.sort_values(date_col)

    values = subset[value_col].values

    # 检测疑似评审窗口
    window = detect_pre_inspection_window(
        df, indicator, department, date_col, value_col, min_consecutive_weeks
    )

    # 计算各项得分
    trend_score, consecutive_weeks = calculate_trend_score(values, window)
    threshold_score = calculate_threshold_score(values, window)
    spc_deviation_score = calculate_spc_deviation_score(
        df, indicator, department, window, date_col, value_col
    )

    # 综合美化得分
    window_confidence = window.confidence if window else 0.0
    beautification_score = calculate_beautification_score(
        trend_score, threshold_score, spc_deviation_score, window_confidence
    )

    # 美化类型分类
    beautification_type = classify_beautification_type(trend_score, threshold_score)

    # 计算改善幅度
    if window and window.start_index > 0:
        baseline = np.mean(values[:window.start_index])
        window_mean = np.mean(values[window.start_index:window.end_index + 1])
        if baseline != 0:
            improvement_magnitude = (baseline - window_mean) / baseline * 100
        else:
            improvement_magnitude = 0.0
    else:
        # 与整体均值对比
        overall_mean = np.mean(values)
        if len(values) >= 4:
            recent_mean = np.mean(values[-4:])
        else:
            recent_mean = np.mean(values)
        if overall_mean != 0:
            improvement_magnitude = (overall_mean - recent_mean) / overall_mean * 100
        else:
            improvement_magnitude = 0.0

    # 判断是否疑似美化
    is_suspected = (
        beautification_score >= beautification_threshold and
        beautification_type != BeautificationType.NONE
    )

    # 生成描述
    if beautification_type == BeautificationType.NONE:
        description = f"指标 {indicator}（{department or '全院'}）未检测到明显美化模式。"
    else:
        description = generate_anomaly_summary(IndicatorBeautificationResult(
            indicator=indicator,
            department=department or "全院",
            beautification_score=beautification_score,
            beautification_type=beautification_type,
            is_suspected=is_suspected,
            inspection_window=window,
            trend_score=trend_score,
            threshold_score=threshold_score,
            spc_deviation_score=spc_deviation_score,
            consecutive_improving_weeks=consecutive_weeks,
            improvement_magnitude=improvement_magnitude,
            description=""
        ))

    return IndicatorBeautificationResult(
        indicator=indicator,
        department=department or "全院",
        beautification_score=beautification_score,
        beautification_type=beautification_type,
        is_suspected=is_suspected,
        inspection_window=window,
        trend_score=trend_score,
        threshold_score=threshold_score,
        spc_deviation_score=spc_deviation_score,
        consecutive_improving_weeks=consecutive_weeks,
        improvement_magnitude=improvement_magnitude,
        description=description
    )


def detect_multiple_indicators(
    df: pd.DataFrame,
    indicators: Optional[list[str]] = None,
    departments: Optional[list[str]] = None,
    date_col: str = "date",
    value_col: str = "value",
    beautification_threshold: float = 50.0,
    min_consecutive_weeks: int = 3
) -> MultiIndicatorResult:
    """对多指标批量检测美化模式

    Args:
        df: DataFrame
        indicators: 要检测的指标列表（None 表示全部）
        departments: 要检测的科室列表（None 表示全部）
        date_col: 日期列名
        value_col: 数值列名
        beautification_threshold: 美化得分阈值
        min_consecutive_weeks: 最小连续变好周数

    Returns:
        MultiIndicatorResult 多指标综合检测结果
    """
    # 获取指标列表
    if indicators is None:
        indicators = df["indicator"].unique().tolist() if "indicator" in df.columns else []

    # 获取科室列表
    if departments is None:
        dept_col = None
        for col in ["department", "dept"]:
            if col in df.columns:
                dept_col = col
                break
        departments = df[dept_col].unique().tolist() if dept_col else [None]

    # 存储各指标检测结果
    all_results: list[IndicatorBeautificationResult] = []
    suspected_indicators: list[str] = []
    clean_indicators: list[str] = []
    department_scores: dict[str, list[float]] = {}

    for indicator in indicators:
        for department in departments:
            result = detect_beautification(
                df, indicator, department, date_col, value_col,
                beautification_threshold, min_consecutive_weeks
            )

            all_results.append(result)

            # 记录疑似美化指标
            if result.is_suspected:
                suspected_indicators.append(f"{indicator}（{result.department}）")
            else:
                clean_indicators.append(f"{indicator}（{result.department}）")

            # 科室得分
            dept = result.department
            if dept not in department_scores:
                department_scores[dept] = []
            department_scores[dept].append(result.beautification_score)

    # 计算综合得分
    all_scores = [r.beautification_score for r in all_results]
    overall_score = np.mean(all_scores) if all_scores else 0.0

    # 计算各科室平均得分
    dept_avg_scores = {
        dept: np.mean(scores) for dept, scores in department_scores.items()
    }

    # 风险等级
    if overall_score >= 60.0:
        risk_level = "high"
    elif overall_score >= 40.0:
        risk_level = "medium"
    else:
        risk_level = "low"

    return MultiIndicatorResult(
        overall_score=overall_score,
        suspected_indicators=suspected_indicators,
        clean_indicators=clean_indicators,
        department_scores=dept_avg_scores,
        risk_level=risk_level,
        details=all_results
    )


def run_beautification_detection(
    df: pd.DataFrame,
    indicator: Optional[str] = None,
    department: Optional[str] = None,
    date_col: str = "date",
    value_col: str = "value",
    beautification_threshold: float = 50.0,
    min_consecutive_weeks: int = 3
) -> dict[str, Any]:
    """运行完整的美化检测分析

    Args:
        df: DataFrame
        indicator: 指标名称（可选，为 None 时检测所有指标）
        department: 科室名称（可选）
        date_col: 日期列名
        value_col: 数值列名
        beautification_threshold: 美化得分阈值
        min_consecutive_weeks: 最小连续变好周数

    Returns:
        包含检测结果的字典
    """
    if indicator:
        # 单指标检测
        result = detect_beautification(
            df, indicator, department, date_col, value_col,
            beautification_threshold, min_consecutive_weeks
        )

        return {
            "indicator": indicator,
            "department": department or "全院",
            "beautification_score": result.beautification_score,
            "beautification_type": result.beautification_type.value,
            "is_suspected": result.is_suspected,
            "inspection_window": {
                "start_index": result.inspection_window.start_index if result.inspection_window else None,
                "end_index": result.inspection_window.end_index if result.inspection_window else None,
                "start_date": str(result.inspection_window.start_date) if result.inspection_window else None,
                "end_date": str(result.inspection_window.end_date) if result.inspection_window else None,
                "duration_weeks": result.inspection_window.duration_weeks if result.inspection_window else 0,
                "confidence": result.inspection_window.confidence if result.inspection_window else 0.0
            } if result.inspection_window else None,
            "trend_score": result.trend_score,
            "threshold_score": result.threshold_score,
            "spc_deviation_score": result.spc_deviation_score,
            "consecutive_improving_weeks": result.consecutive_improving_weeks,
            "improvement_magnitude": result.improvement_magnitude,
            "description": result.description
        }
    else:
        # 多指标检测
        multi_result = detect_multiple_indicators(
            df, None, None, date_col, value_col,
            beautification_threshold, min_consecutive_weeks
        )

        return {
            "overall_score": multi_result.overall_score,
            "risk_level": multi_result.risk_level,
            "suspected_indicators": multi_result.suspected_indicators,
            "clean_indicators": multi_result.clean_indicators,
            "department_scores": multi_result.department_scores,
            "details": [
                {
                    "indicator": r.indicator,
                    "department": r.department,
                    "beautification_score": r.beautification_score,
                    "beautification_type": r.beautification_type.value,
                    "is_suspected": r.is_suspected,
                    "trend_score": r.trend_score,
                    "threshold_score": r.threshold_score,
                    "spc_deviation_score": r.spc_deviation_score,
                    "consecutive_improving_weeks": r.consecutive_improving_weeks,
                    "improvement_magnitude": r.improvement_magnitude,
                    "description": r.description
                }
                for r in multi_result.details
            ]
        }
