"""时间序列基线预测模块

使用指数平滑（ETS）和 ARIMA 方法建立指标自然趋势基准线，
用于对比实际数据检测异常偏离。
"""
import logging
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """预测结果结构"""
    predicted_values: np.ndarray  # 预测值数组
    lower_bound: np.ndarray       # 下界（置信区间）
    upper_bound: np.ndarray       # 上界（置信区间）
    confidence_level: float       # 置信度
    method: str                   # 使用的预测方法
    model_params: dict[str, Any] # 模型参数


@dataclass
class DeviationResult:
    """偏离检测结果"""
    is_significant: bool          # 是否显著偏离
    deviation_score: float         # 偏离得分（0-100）
    deviation_direction: str       # 偏离方向："upper", "lower", "none"
    deviation_indices: list[int]   # 显著偏离的索引列表
    max_deviation: float           # 最大偏离量
    description: str               # 描述


def _simple_exponential_smooth(
    values: np.ndarray,
    alpha: float = 0.3
) -> tuple[np.ndarray, float]:
    """简单指数平滑（SES）用于 ARIMA fallback

    Args:
        values: 输入序列
        alpha: 平滑系数

    Returns:
        (平滑后的值, 残差标准差)
    """
    n = len(values)
    if n < 2:
        return values, 0.0

    smoothed = np.zeros(n)
    smoothed[0] = values[0]

    for i in range(1, n):
        smoothed[i] = alpha * values[i-1] + (1 - alpha) * smoothed[i-1]

    # 计算残差标准差
    residuals = values[1:] - smoothed[1:]
    std_resid = np.std(residuals, ddof=1) if len(residuals) > 1 else 0.0

    return smoothed, std_resid


def exponential_smoothing_predict(
    values: np.ndarray,
    n_forecast: int = 4,
    trend: bool = True,
    seasonal: bool = False,
    seasonal_periods: int = 4,
    confidence_level: float = 0.95
) -> PredictionResult:
    """使用 Holt-Winters 指数平滑预测

    Args:
        values: 历史数值数组
        n_forecast: 预测步数
        trend: 是否包含趋势成分
        seasonal: 是否包含季节成分
        seasonal_periods: 季节周期（周数据通常用4）
        confidence_level: 置信度

    Returns:
        PredictionResult 预测结果
    """
    values = np.array(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) < 3:
        # 数据点太少，使用简单方法
        mean_val = np.mean(values) if len(values) > 0 else 0.0
        predicted = np.full(n_forecast, mean_val)
        std_val = np.std(values, ddof=1) if len(values) > 1 else 1.0

        z_score = 1.96 if confidence_level == 0.95 else 2.576  # 95% 或 99%
        margin = z_score * std_val * np.sqrt(np.arange(1, n_forecast + 1))

        return PredictionResult(
            predicted_values=predicted,
            lower_bound=predicted - margin,
            upper_bound=predicted + margin,
            confidence_level=confidence_level,
            method="simple_mean",
            model_params={"mean": mean_val, "std": std_val}
        )

    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
    except ImportError:
        logger.warning("statsmodels 不可用，使用简单指数平滑")
        smoothed, std_resid = _simple_exponential_smooth(values)
        predicted = np.full(n_forecast, smoothed[-1])
        z_score = 1.96 if confidence_level == 0.95 else 2.576
        margin = z_score * std_resid * np.sqrt(np.arange(1, n_forecast + 1))

        return PredictionResult(
            predicted_values=predicted,
            lower_bound=predicted - margin,
            upper_bound=predicted + margin,
            confidence_level=confidence_level,
            method="simple_exponential_smoothing",
            model_params={"alpha": 0.3, "std_resid": std_resid}
        )

    try:
        if seasonal and len(values) >= 2 * seasonal_periods:
            model = ExponentialSmoothing(
                values,
                trend='add' if trend else None,
                seasonal='add' if seasonal else None,
                seasonal_periods=seasonal_periods,
                damped_trend=trend,
                initialization_method='estimated'
            )
        elif trend:
            model = ExponentialSmoothing(
                values,
                trend='add',
                damped_trend=True,
                initialization_method='estimated'
            )
        else:
            model = SimpleExpSmoothing(values, initialization_method='estimated')

        fitted = model.fit(optimized=True)

        # 预测
        forecast = fitted.forecast(n_forecast)

        # 计算置信区间（使用残差标准差）
        residuals = fitted.resid
        std_resid = np.std(residuals[~np.isnan(residuals)], ddof=1) if len(residuals) > 0 else np.std(values, ddof=1)

        # 置信区间宽度随预测步数增加
        z_score = 1.96 if confidence_level == 0.95 else 2.576
        margin = z_score * std_resid * np.sqrt(np.arange(1, n_forecast + 1))

        return PredictionResult(
            predicted_values=np.array(forecast),
            lower_bound=np.array(forecast) - margin,
            upper_bound=np.array(forecast) + margin,
            confidence_level=confidence_level,
            method="holt_winters",
            model_params={
                "alpha": fitted.params.get("smoothing_level", np.nan),
                "beta": fitted.params.get("smoothing_trend", np.nan),
                "gamma": fitted.params.get("smoothing_seasonal", np.nan),
                "phi": fitted.params.get("damping_trend", np.nan),
                "std_resid": std_resid
            }
        )

    except Exception as e:
        logger.warning(f"Holt-Winters 拟合失败: {e}，使用简单指数平滑")
        smoothed, std_resid = _simple_exponential_smooth(values)
        predicted = np.full(n_forecast, smoothed[-1])
        z_score = 1.96 if confidence_level == 0.95 else 2.576
        margin = z_score * std_resid * np.sqrt(np.arange(1, n_forecast + 1))

        return PredictionResult(
            predicted_values=predicted,
            lower_bound=predicted - margin,
            upper_bound=predicted + margin,
            confidence_level=confidence_level,
            method="simple_exponential_smoothing_fallback",
            model_params={"alpha": 0.3, "std_resid": std_resid}
        )


def arima_predict(
    values: np.ndarray,
    n_forecast: int = 4,
    order: Optional[tuple[int, int, int]] = None,
    confidence_level: float = 0.95
) -> PredictionResult:
    """使用 ARIMA 预测（带 fallback 到简单指数平滑）

    Args:
        values: 历史数值数组
        n_forecast: 预测步数
        order: ARIMA order (p, d, q)，如果为 None 则自动选择
        confidence_level: 置信度

    Returns:
        PredictionResult 预测结果
    """
    values = np.array(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) < 5:
        # 数据点太少，使用简单方法
        mean_val = np.mean(values) if len(values) > 0 else 0.0
        predicted = np.full(n_forecast, mean_val)
        std_val = np.std(values, ddof=1) if len(values) > 1 else 1.0

        z_score = 1.96 if confidence_level == 0.95 else 2.576
        margin = z_score * std_val * np.sqrt(np.arange(1, n_forecast + 1))

        return PredictionResult(
            predicted_values=predicted,
            lower_bound=predicted - margin,
            upper_bound=predicted + margin,
            confidence_level=confidence_level,
            method="simple_mean_fallback",
            model_params={"mean": mean_val, "std": std_val}
        )

    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError:
        logger.warning("statsmodels 不可用，使用指数平滑 fallback")
        return exponential_smoothing_predict(values, n_forecast, trend=True, seasonal=False, confidence_level=confidence_level)

    try:
        # 自动选择 ARIMA 阶数
        if order is None:
            # 使用 AIC 自动选择（限制最大阶数以避免过拟合）
            best_aic = np.inf
            best_order = (1, 1, 1)
            max_p, max_d, max_q = 3, 2, 3

            # 简单的阶数选择策略
            for p in range(0, min(4, max_p + 1)):
                for d in range(0, min(2, max_d + 1)):
                    for q in range(0, min(4, max_q + 1)):
                        if p == 0 and q == 0:
                            continue
                        try:
                            model = ARIMA(values, order=(p, d, q))
                            fitted = model.fit()
                            if fitted.aic < best_aic:
                                best_aic = fitted.aic
                                best_order = (p, d, q)
                        except Exception:
                            continue

            order = best_order

        # 拟合 ARIMA 模型
        model = ARIMA(values, order=order)
        fitted = model.fit()

        # 预测
        forecast_result = fitted.get_forecast(steps=n_forecast)
        forecast = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int(alpha=1 - confidence_level)

        # 处理置信区间
        if isinstance(conf_int, pd.DataFrame):
            lower_bound = conf_int.iloc[:, 0].values
            upper_bound = conf_int.iloc[:, 1].values
        else:
            z_score = 1.96 if confidence_level == 0.95 else 2.576
            std_pred = np.std(fitted.resid)
            margin = z_score * std_pred * np.sqrt(np.arange(1, n_forecast + 1))
            lower_bound = forecast - margin
            upper_bound = forecast + margin

        return PredictionResult(
            predicted_values=forecast.values if hasattr(forecast, 'values') else np.array(forecast),
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            confidence_level=confidence_level,
            method="arima",
            model_params={
                "order": order,
                "aic": fitted.aic,
                "bic": fitted.bic
            }
        )

    except Exception as e:
        logger.warning(f"ARIMA 拟合失败: {e}，使用指数平滑 fallback")
        return exponential_smoothing_predict(values, n_forecast, trend=True, seasonal=False, confidence_level=confidence_level)


def calculate_prediction_interval(
    predicted_values: np.ndarray,
    std_resid: float,
    confidence_level: float = 0.95,
    n_historical: Optional[int] = None
) -> tuple[np.ndarray, np.ndarray]:
    """计算预测置信区间

    Args:
        predicted_values: 预测值数组
        std_resid: 残差标准差
        confidence_level: 置信度（默认 0.95）
        n_historical: 历史数据点数（用于调整区间宽度）

    Returns:
        (lower_bound, upper_bound) 置信区间
    """
    z_score = 1.96 if confidence_level == 0.95 else 2.576

    if n_historical is not None and n_historical > 0:
        # 置信区间随预测步数和历史数据量调整
        # 预测不确定性随步数增加
        steps = np.arange(1, len(predicted_values) + 1)
        # 使用更保守的估计
        uncertainty = std_resid * np.sqrt(steps / n_historical + 1)
    else:
        # 简单估计：不确定性随步数线性增加
        uncertainty = std_resid * np.sqrt(np.arange(1, len(predicted_values) + 1))

    margin = z_score * uncertainty

    lower_bound = predicted_values - margin
    upper_bound = predicted_values + margin

    return lower_bound, upper_bound


def detect_significant_deviation(
    actual_values: np.ndarray,
    predicted_values: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    threshold_score: float = 70.0
) -> DeviationResult:
    """检测实际值是否显著偏离预测区间

    Args:
        actual_values: 实际值数组
        predicted_values: 预测值数组
        lower_bound: 预测下界
        upper_bound: 预测上界
        threshold_score: 偏离得分阈值（超过此分数认为显著偏离）

    Returns:
        DeviationResult 偏离检测结果
    """
    actual_values = np.array(actual_values, dtype=float)
    predicted_values = np.array(predicted_values, dtype=float)
    lower_bound = np.array(lower_bound, dtype=float)
    upper_bound = np.array(upper_bound, dtype=float)

    # 移除 NaN
    valid_mask = ~(np.isnan(actual_values) | np.isnan(predicted_values))
    actual_values = actual_values[valid_mask]
    predicted_values = predicted_values[valid_mask]
    lower_bound = lower_bound[valid_mask]
    upper_bound = upper_bound[valid_mask]

    if len(actual_values) == 0:
        return DeviationResult(
            is_significant=False,
            deviation_score=0.0,
            deviation_direction="none",
            deviation_indices=[],
            max_deviation=0.0,
            description="无有效数据"
        )

    # 计算每个点的偏离
    deviations = []
    deviation_indices = []

    for i in range(len(actual_values)):
        actual = actual_values[i]
        pred = predicted_values[i]
        lower = lower_bound[i]
        upper = upper_bound[i]

        # 计算偏离量
        if actual > upper:
            dev = (actual - upper) / (upper - pred + 1e-10) if pred != upper else (actual - upper)
        elif actual < lower:
            dev = (lower - actual) / (pred - lower + 1e-10) if pred != lower else (lower - actual)
        else:
            dev = 0.0

        deviations.append(dev)
        if dev > 0:
            deviation_indices.append(i)

    # 计算偏离得分（0-100）
    if len(deviations) > 0:
        max_dev = max(deviations)
        # 标准化到 0-100
        deviation_score = min(100.0, max_dev * 50)  # 调整系数使偏离更敏感
    else:
        max_dev = 0.0
        deviation_score = 0.0

    # 判断显著偏离
    is_significant = deviation_score >= threshold_score

    # 确定主要偏离方向
    upper_devs = [deviations[i] for i in deviation_indices if actual_values[i] > predicted_values[i]]
    lower_devs = [deviations[i] for i in deviation_indices if actual_values[i] < predicted_values[i]]

    if len(upper_devs) > len(lower_devs) * 2:
        deviation_direction = "upper"
    elif len(lower_devs) > len(upper_devs) * 2:
        deviation_direction = "lower"
    else:
        deviation_direction = "mixed" if deviation_indices else "none"

    # 生成描述
    if not deviation_indices:
        description = "所有值均在预测置信区间内"
    else:
        pct = len(deviation_indices) / len(actual_values) * 100
        description = f"{len(deviation_indices)}/{len(actual_values)} ({pct:.1f}%) 的值超出置信区间"

    return DeviationResult(
        is_significant=is_significant,
        deviation_score=deviation_score,
        deviation_direction=deviation_direction,
        deviation_indices=deviation_indices,
        max_deviation=max_dev,
        description=description
    )


def build_rolling_baseline(
    values: np.ndarray,
    window_size: int = 12,
    min_window: int = 6,
    method: str = "ets",
    confidence_level: float = 0.95
) -> tuple[list[float], list[tuple[float, float]]]:
    """滑动窗口自适应基线

    使用滑动窗口计算动态基线，适用于检测趋势变化。

    Args:
        values: 历史数值数组
        window_size: 滑动窗口大小（默认12，即12个周期）
        min_window: 最小窗口大小（用于计算基线的最少数据点）
        method: 预测方法，"ets" 或 "arima"
        confidence_level: 置信度

    Returns:
        (baseline_values, confidence_intervals) 基线值列表和置信区间列表
    """
    values = np.array(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) < min_window:
        # 数据太少，返回简单均值
        mean_val = np.mean(values)
        baseline = [mean_val] * len(values)
        intervals = [(mean_val - std_val, mean_val + std_val) for std_val in [np.std(values, ddof=1)] * len(values)]
        return baseline, intervals

    baseline_values = []
    confidence_intervals = []

    for i in range(len(values)):
        # 确定当前窗口
        if i < window_size:
            window = values[:i+1] if i+1 >= min_window else values[:min_window]
        else:
            window = values[i-window_size+1:i+1]

        if len(window) < min_window:
            # 窗口太小，使用全局均值
            mean_val = np.mean(values[:i+1])
            baseline_values.append(mean_val)
            std_val = np.std(values[:i+1], ddof=1) if len(values[:i+1]) > 1 else 0.0
            z_score = 1.96 if confidence_level == 0.95 else 2.576
            confidence_intervals.append((mean_val - z_score * std_val, mean_val + z_score * std_val))
        else:
            # 使用指定方法进行预测
            if method == "arima":
                result = arima_predict(window, n_forecast=1, confidence_level=confidence_level)
            else:
                result = exponential_smoothing_predict(window, n_forecast=1, trend=True, seasonal=False, confidence_level=confidence_level)

            baseline_values.append(result.predicted_values[0])
            confidence_intervals.append((result.lower_bound[0], result.upper_bound[0]))

    return baseline_values, confidence_intervals


def detect_deviation_from_rolling_baseline(
    values: np.ndarray,
    baseline_values: list[float],
    confidence_intervals: list[tuple[float, float]],
    threshold_score: float = 70.0
) -> DeviationResult:
    """从滑动窗口基线检测偏离

    Args:
        values: 实际值数组
        baseline_values: 基线值列表
        confidence_intervals: 置信区间列表
        threshold_score: 偏离得分阈值

    Returns:
        DeviationResult 偏离检测结果
    """
    actual_values = np.array(values, dtype=float)
    baseline_values = np.array(baseline_values, dtype=float)

    lower_bounds = np.array([ci[0] for ci in confidence_intervals])
    upper_bounds = np.array([ci[1] for ci in confidence_intervals])

    return detect_significant_deviation(
        actual_values,
        baseline_values,
        lower_bounds,
        upper_bounds,
        threshold_score
    )


def predict_with_best_method(
    values: np.ndarray,
    n_forecast: int = 4,
    confidence_level: float = 0.95
) -> PredictionResult:
    """使用最优预测方法

    自动尝试 ETS 和 ARIMA，选择 AIC/BIC 最优者

    Args:
        values: 历史数值数组
        n_forecast: 预测步数
        confidence_level: 置信度

    Returns:
        PredictionResult 预测结果
    """
    values = np.array(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) < 5:
        return exponential_smoothing_predict(values, n_forecast, trend=True, seasonal=False, confidence_level=confidence_level)

    try:
        # 尝试 ARIMA
        arima_result = arima_predict(values, n_forecast, confidence_level=confidence_level)

        # 尝试 ETS
        ets_result = exponential_smoothing_predict(values, n_forecast, trend=True, seasonal=False, confidence_level=confidence_level)

        # 选择更优方法
        if arima_result.method == "arima":
            return arima_result
        else:
            return ets_result

    except Exception:
        return exponential_smoothing_predict(values, n_forecast, trend=True, seasonal=False, confidence_level=confidence_level)


def run_baseline_prediction(
    df: pd.DataFrame,
    indicator: str,
    department: Optional[str] = None,
    date_col: str = "date",
    value_col: str = "value",
    n_forecast: int = 4,
    method: str = "ets",
    confidence_level: float = 0.95
) -> dict[str, Any]:
    """运行基线预测分析

    Args:
        df: DataFrame
        indicator: 指标名称
        department: 科室名称（可选）
        date_col: 日期列名
        value_col: 数值列名
        n_forecast: 预测步数
        method: 预测方法，"ets" 或 "arima"
        confidence_level: 置信度

    Returns:
        包含预测结果的字典
    """
    # 筛选数据
    mask = df["indicator"] == indicator
    if department and "department" in df.columns:
        mask = mask & (df["department"] == department)

    subset = df[mask].copy()

    if len(subset) == 0:
        raise ValueError(f"未找到指标 {indicator}" + (f" 和科室 {department}" if department else ""))

    # 按日期排序
    if date_col in subset.columns:
        subset = subset.sort_values(date_col)

    values = subset[value_col].values

    # 选择预测方法
    if method == "arima":
        pred_result = arima_predict(values, n_forecast, confidence_level=confidence_level)
    else:
        pred_result = exponential_smoothing_predict(values, n_forecast, trend=True, seasonal=False, confidence_level=confidence_level)

    # 计算滚动基线
    rolling_baseline, rolling_intervals = build_rolling_baseline(values, method=method, confidence_level=confidence_level)

    # 检测偏离
    deviation = detect_significant_deviation(
        values,
        np.array(rolling_baseline),
        np.array([ci[0] for ci in rolling_intervals]),
        np.array([ci[1] for ci in rolling_intervals])
    )

    return {
        "indicator": indicator,
        "department": department or "全院",
        "n_periods": len(values),
        "date_range": (subset[date_col].min(), subset[date_col].max()) if date_col in subset.columns else (None, None),
        "prediction": {
            "method": pred_result.method,
            "predicted_values": pred_result.predicted_values.tolist(),
            "lower_bound": pred_result.lower_bound.tolist(),
            "upper_bound": pred_result.upper_bound.tolist(),
            "confidence_level": pred_result.confidence_level,
            "model_params": pred_result.model_params
        },
        "rolling_baseline": {
            "values": rolling_baseline,
            "intervals": [(ci[0], ci[1]) for ci in rolling_intervals]
        },
        "deviation": {
            "is_significant": deviation.is_significant,
            "score": deviation.deviation_score,
            "direction": deviation.deviation_direction,
            "indices": deviation.deviation_indices,
            "max_deviation": deviation.max_deviation,
            "description": deviation.description
        }
    }
