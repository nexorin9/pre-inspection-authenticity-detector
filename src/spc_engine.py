"""SPC 控制图引擎

实现统计过程控制（SPC）基准线，包括：
- 均值图、控制限计算（3σ原则）
- Western Electric Rules 趋势规则（8条规则）
- 过程能力指标（Cp/Cpk）
- 异常点检测
"""
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd


@dataclass
class ControlLimits:
    """控制限结构"""
    ucl: float  # 上控制限
    cl: float   # 中心线
    lcl: float  # 下控制限
    sigma: float  # 标准差


@dataclass
class AnomalyPoint:
    """异常点结构"""
    index: int
    date: Any
    value: float
    rule_name: str
    description: str


@dataclass
class SPCResult:
    """SPC 分析结果"""
    control_limits: ControlLimits
    anomalies: list[AnomalyPoint]
    process_capability: Optional[dict[str, float]]
    baseline_mean: float
    baseline_std: float


def calculate_control_limits(
    values: np.ndarray,
    sigma_multiplier: float = 3.0
) -> ControlLimits:
    """计算控制限（3σ原则）

    Args:
        values: 数值数组
        sigma_multiplier: 控制限倍数，默认3

    Returns:
        ControlLimits 对象，包含 UCL、CL、LCL
    """
    values = values[~np.isnan(values)]
    if len(values) == 0:
        raise ValueError("数据为空，无法计算控制限")

    mean = np.mean(values)
    std = np.std(values, ddof=1)  # 使用样本标准差

    ucl = mean + sigma_multiplier * std
    lcl = mean - sigma_multiplier * std

    return ControlLimits(
        ucl=ucl,
        cl=mean,
        lcl=lcl,
        sigma=std
    )


def calculate_process_capability(
    values: np.ndarray,
    lsl: Optional[float] = None,
    usl: Optional[float] = None,
    target: Optional[float] = None
) -> dict[str, float]:
    """计算过程能力指标

    Args:
        values: 数值数组
        lsl: 规格下限（Lower Specification Limit）
        usl: 规格上限（Upper Specification Limit）
        target: 目标值

    Returns:
        包含 Cp, Cpk, Pp, Ppk, Cm, Cmk 的字典
    """
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return {"Cp": np.nan, "Cpk": np.nan, "Pp": np.nan, "Ppk": np.nan, "Cm": np.nan, "Cmk": np.nan}

    mean = np.mean(values)
    std = np.std(values, ddof=1)

    result = {}

    # 短期过程能力（ Cp, Cpk）
    if lsl is not None and usl is not None:
        sigma = std
        if sigma == 0:
            result["Cp"] = np.inf
            result["Cpk"] = np.inf
        else:
            cp = (usl - lsl) / (6 * sigma)
            cpu = (usl - mean) / (3 * sigma)
            cpl = (mean - lsl) / (3 * sigma)
            result["Cp"] = cp
            result["Cpk"] = min(cpu, cpl)
    else:
        result["Cp"] = np.nan
        result["Cpk"] = np.nan

    # 长期过程能力（Pp, Ppk）
    # 使用相同的公式，命名区分
    if lsl is not None and usl is not None:
        sigma = std
        if sigma == 0:
            result["Pp"] = np.inf
            result["Ppk"] = np.inf
        else:
            pp = (usl - lsl) / (6 * sigma)
            ppu = (usl - mean) / (3 * sigma)
            ppl = (mean - lsl) / (3 * sigma)
            result["Pp"] = pp
            result["Ppk"] = min(ppu, ppl)
    else:
        result["Pp"] = np.nan
        result["Ppk"] = np.nan

    # Cm, Cmk（使用移动极差估算 sigma）
    if len(values) >= 2:
        mr = np.abs(np.diff(values)).mean()
        sigma_mr = mr / 1.128  # d2 for n=2
        if sigma_mr > 0 and lsl is not None and usl is not None:
            result["Cm"] = (usl - lsl) / (6 * sigma_mr)
            result["Cmk"] = min((usl - mean) / (3 * sigma_mr), (mean - lsl) / (3 * sigma_mr))
        else:
            result["Cm"] = np.nan
            result["Cmk"] = np.nan
    else:
        result["Cm"] = np.nan
        result["Cmk"] = np.nan

    # 目标值偏差
    if target is not None:
        result["deviation_from_target"] = mean - target
    else:
        result["deviation_from_target"] = np.nan

    result["mean"] = mean
    result["std"] = std

    return result


def _check_rule_1(
    values: np.ndarray,
    dates: pd.Index,
    cl: float,
    ucl: float,
    lcl: float
) -> list[AnomalyPoint]:
    """规则1：任何点落在控制限之外"""
    anomalies = []
    for i, (val, date) in enumerate(zip(values, dates)):
        if val > ucl or val < lcl:
            anomalies.append(AnomalyPoint(
                index=i,
                date=date,
                value=val,
                rule_name="Rule 1",
                description=f"点落在控制限之外 ({val:.2f}, {'>' if val > ucl else '<'}{'UCL' if val > ucl else 'LCL'})"
            ))
    return anomalies


def _check_rule_2(
    values: np.ndarray,
    dates: pd.Index,
    cl: float
) -> list[AnomalyPoint]:
    """规则2：连续9个点落在中心线同一侧"""
    anomalies = []
    for i in range(len(values) - 8):
        window = values[i:i+9]
        if all(window > cl) or all(window < cl):
            anomalies.append(AnomalyPoint(
                index=i+8,
                date=dates[i+8],
                value=values[i+8],
                rule_name="Rule 2",
                description=f"连续9个点落在中心线同一侧（第{i+1}-{i+9}点）"
            ))
    return anomalies


def _check_rule_3(
    values: np.ndarray,
    dates: pd.Index,
    cl: float
) -> list[AnomalyPoint]:
    """规则3：连续6个点单调递增或递减"""
    anomalies = []
    for i in range(len(values) - 5):
        window = values[i:i+6]
        if all(np.diff(window) > 0) or all(np.diff(window) < 0):
            anomalies.append(AnomalyPoint(
                index=i+5,
                date=dates[i+5],
                value=values[i+5],
                rule_name="Rule 3",
                description=f"连续6个点单调递增/递减趋势（第{i+1}-{i+6}点）"
            ))
    return anomalies


def _check_rule_4(
    values: np.ndarray,
    dates: pd.Index,
    cl: float,
    sigma: float
) -> list[AnomalyPoint]:
    """规则4：连续14个点交替上下跳动"""
    anomalies = []
    for i in range(len(values) - 13):
        window = values[i:i+14]
        diffs = np.diff(window)
        # 如果正负交替，diffs应该全为正或全为负
        if all(diffs > 0) or all(diffs < 0):
            continue
        # 检查交替模式：连续14个点交替上下
        alternating = True
        for j in range(len(diffs) - 1):
            if (diffs[j] > 0 and diffs[j+1] > 0) or (diffs[j] < 0 and diffs[j+1] < 0):
                alternating = False
                break
        if alternating:
            anomalies.append(AnomalyPoint(
                index=i+13,
                date=dates[i+13],
                value=values[i+13],
                rule_name="Rule 4",
                description=f"连续14个点交替上下跳动（第{i+1}-{i+14}点）"
            ))
    return anomalies


def _check_rule_5(
    values: np.ndarray,
    dates: pd.Index,
    cl: float,
    sigma: float
) -> list[AnomalyPoint]:
    """规则5：连续5个点中有4个点落在1σ区域之外（中心线同一侧）"""
    anomalies = []
    zone_a_upper = cl + sigma
    zone_a_lower = cl - sigma
    for i in range(len(values) - 4):
        window = values[i:i+5]
        above_count = sum(1 for v in window if v > zone_a_upper)
        below_count = sum(1 for v in window if v < zone_a_lower)
        if above_count >= 4 or below_count >= 4:
            anomalies.append(AnomalyPoint(
                index=i+4,
                date=dates[i+4],
                value=values[i+4],
                rule_name="Rule 5",
                description=f"连续5个点中有{above_count if above_count >= 4 else below_count}个点落在1σ区域之外"
            ))
    return anomalies


def _check_rule_6(
    values: np.ndarray,
    dates: pd.Index,
    cl: float,
    sigma: float
) -> list[AnomalyPoint]:
    """规则6：连续15个点落在1σ区域之内（中心线附近）"""
    anomalies = []
    zone_a_upper = cl + sigma
    zone_a_lower = cl - sigma
    for i in range(len(values) - 14):
        window = values[i:i+15]
        if all(zone_a_lower <= v <= zone_a_upper for v in window):
            anomalies.append(AnomalyPoint(
                index=i+14,
                date=dates[i+14],
                value=values[i+14],
                rule_name="Rule 6",
                description=f"连续15个点落在1σ区域之内（第{i+1}-{i+15}点）"
            ))
    return anomalies


def _check_rule_7(
    values: np.ndarray,
    dates: pd.Index,
    cl: float,
    sigma: float
) -> list[AnomalyPoint]:
    """规则7：连续8个点落在1σ区域之外（中心线两侧）"""
    anomalies = []
    zone_a_upper = cl + sigma
    zone_a_lower = cl - sigma
    for i in range(len(values) - 7):
        window = values[i:i+8]
        if all(v > zone_a_upper or v < zone_a_lower for v in window):
            anomalies.append(AnomalyPoint(
                index=i+7,
                date=dates[i+7],
                value=values[i+7],
                rule_name="Rule 7",
                description=f"连续8个点全部落在1σ区域之外（第{i+1}-{i+8}点）"
            ))
    return anomalies


def _check_rule_8(
    values: np.ndarray,
    dates: pd.Index,
    cl: float,
    sigma: float
) -> list[AnomalyPoint]:
    """规则8：连续8个点没有一个落在1σ区域之内"""
    anomalies = []
    zone_a_upper = cl + sigma
    zone_a_lower = cl - sigma
    for i in range(len(values) - 7):
        window = values[i:i+8]
        if all(v > zone_a_upper or v < zone_a_lower for v in window):
            # 进一步检查是否确实没有任何点在1σ内
            in_zone_count = sum(1 for v in window if zone_a_lower <= v <= zone_a_upper)
            if in_zone_count == 0:
                anomalies.append(AnomalyPoint(
                    index=i+7,
                    date=dates[i+7],
                    value=values[i+7],
                    rule_name="Rule 8",
                    description=f"连续8个点没有一个落在1σ区域之内（第{i+1}-{i+8}点）"
                ))
    return anomalies


def apply_western_electric_rules(
    values: np.ndarray,
    dates: Optional[pd.Index] = None,
    control_limits: Optional[ControlLimits] = None,
    sigma_multiplier: float = 3.0
) -> list[AnomalyPoint]:
    """应用 Western Electric Rules 检测异常点

    8条规则：
    1. 任何点落在控制限之外
    2. 连续9个点落在中心线同一侧
    3. 连续6个点单调递增或递减
    4. 连续14个点交替上下跳动
    5. 连续5个点中有4个点落在1σ区域之外
    6. 连续15个点落在1σ区域之内
    7. 连续8个点落在1σ区域之外（中心线两侧）
    8. 连续8个点没有一个落在1σ区域之内

    Args:
        values: 数值数组
        dates: 日期索引（可选）
        control_limits: 预计算的控制限（可选）
        sigma_multiplier: 控制限倍数

    Returns:
        异常点列表
    """
    values = np.array(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) < 3:
        return []

    if dates is None:
        dates = pd.Index(range(len(values)))
    else:
        dates = pd.Index(dates)

    if control_limits is None:
        control_limits = calculate_control_limits(values, sigma_multiplier)

    cl = control_limits.cl
    ucl = control_limits.ucl
    lcl = control_limits.lcl
    sigma = control_limits.sigma

    all_anomalies = []

    # 规则1
    all_anomalies.extend(_check_rule_1(values, dates, cl, ucl, lcl))
    # 规则2
    all_anomalies.extend(_check_rule_2(values, dates, cl))
    # 规则3
    all_anomalies.extend(_check_rule_3(values, dates, cl))
    # 规则4
    all_anomalies.extend(_check_rule_4(values, dates, cl, sigma))
    # 规则5
    all_anomalies.extend(_check_rule_5(values, dates, cl, sigma))
    # 规则6
    all_anomalies.extend(_check_rule_6(values, dates, cl, sigma))
    # 规则7
    all_anomalies.extend(_check_rule_7(values, dates, cl, sigma))
    # 规则8
    all_anomalies.extend(_check_rule_8(values, dates, cl, sigma))

    # 按索引排序
    all_anomalies.sort(key=lambda x: x.index)

    return all_anomalies


def build_baseline_from_historical(
    df: pd.DataFrame,
    indicator: str,
    department: Optional[str] = None,
    date_col: str = "date",
    value_col: str = "value",
    min_periods: int = 12
) -> tuple[dict[str, Any], np.ndarray]:
    """从历史数据建立 SPC 基准线

    Args:
        df: 包含历史数据的 DataFrame
        indicator: 指标名称
        department: 科室名称（可选）
        date_col: 日期列名
        value_col: 数值列名
        min_periods: 建立基准所需的最少周期数

    Returns:
        (基准线参数字典, 数值数组)
    """
    # 筛选数据
    mask = df["indicator"] == indicator
    if department and "department" in df.columns:
        mask = mask & (df["department"] == department)

    subset = df[mask].copy()

    if len(subset) < min_periods:
        raise ValueError(f"数据点不足：需要至少{min_periods}个点，当前只有{len(subset)}个")

    # 按日期排序
    if date_col in subset.columns:
        subset = subset.sort_values(date_col)

    values = subset[value_col].values

    # 计算控制限
    control_limits = calculate_control_limits(values)

    # 计算过程能力（无规格限时仅计算统计量）
    capability = calculate_process_capability(values)

    baseline_params = {
        "indicator": indicator,
        "department": department or "全院",
        "n_periods": len(values),
        "date_range": (subset[date_col].min(), subset[date_col].max()) if date_col in subset.columns else (None, None),
        "control_limits": control_limits,
        "capability": capability
    }

    return baseline_params, values


def detect_anomalies(
    values: np.ndarray,
    dates: Optional[pd.Index] = None,
    control_limits: Optional[ControlLimits] = None,
    sigma_multiplier: float = 3.0,
    apply_rules: bool = True
) -> SPCResult:
    """检测异常点

    Args:
        values: 数值数组
        dates: 日期索引
        control_limits: 预计算的控制限
        sigma_multiplier: 控制限倍数
        apply_rules: 是否应用 Western Electric Rules

    Returns:
        SPCResult 对象
    """
    values = np.array(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) == 0:
        raise ValueError("数据为空")

    if dates is None:
        dates = pd.Index(range(len(values)))

    if control_limits is None:
        control_limits = calculate_control_limits(values, sigma_multiplier)

    anomalies = []
    if apply_rules:
        anomalies = apply_western_electric_rules(values, dates, control_limits, sigma_multiplier)

    # 检查超出控制限的点（作为 Rule 1 的一部分，但单独列出便于理解）
    for i, (val, date) in enumerate(zip(values, dates)):
        if val > control_limits.ucl or val < control_limits.lcl:
            # 检查是否已经被规则1标记
            if not any(a.index == i and a.rule_name == "Rule 1" for a in anomalies):
                anomalies.append(AnomalyPoint(
                    index=i,
                    date=date,
                    value=val,
                    rule_name="Control Limit Violation",
                    description=f"点超出控制限 ({val:.2f} {'>' if val > control_limits.ucl else '<'}{'UCL' if val > control_limits.ucl else 'LCL'})"
                ))

    # 按索引排序
    anomalies.sort(key=lambda x: x.index)

    # 计算过程能力
    capability = calculate_process_capability(values)

    return SPCResult(
        control_limits=control_limits,
        anomalies=anomalies,
        process_capability=capability,
        baseline_mean=control_limits.cl,
        baseline_std=control_limits.sigma
    )


def run_spc_analysis(
    df: pd.DataFrame,
    indicator: str,
    department: Optional[str] = None,
    date_col: str = "date",
    value_col: str = "value",
    sigma_multiplier: float = 3.0
) -> dict[str, Any]:
    """运行完整的 SPC 分析

    Args:
        df: DataFrame
        indicator: 指标名称
        department: 科室名称
        date_col: 日期列名
        value_col: 数值列名
        sigma_multiplier: 控制限倍数

    Returns:
        包含分析结果的字典
    """
    # 建立基准线
    baseline_params, values = build_baseline_from_historical(
        df, indicator, department, date_col, value_col
    )

    # 获取日期序列
    mask = df["indicator"] == indicator
    if department and "department" in df.columns:
        mask = mask & (df["department"] == department)
    subset = df[mask].sort_values(date_col)
    dates = pd.Index(subset[date_col].values)

    # 检测异常
    spc_result = detect_anomalies(
        values, dates,
        baseline_params["control_limits"],
        sigma_multiplier
    )

    return {
        "indicator": indicator,
        "department": department or "全院",
        "n_periods": len(values),
        "date_range": baseline_params["date_range"],
        "control_limits": {
            "ucl": spc_result.control_limits.ucl,
            "cl": spc_result.control_limits.cl,
            "lcl": spc_result.control_limits.lcl,
            "sigma": spc_result.control_limits.sigma
        },
        "anomalies": [
            {
                "index": a.index,
                "date": str(a.date),
                "value": a.value,
                "rule": a.rule_name,
                "description": a.description
            }
            for a in spc_result.anomalies
        ],
        "process_capability": spc_result.process_capability,
        "anomaly_count": len(spc_result.anomalies)
    }
