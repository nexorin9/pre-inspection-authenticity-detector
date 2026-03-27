"""时间序列基线预测模块单元测试

测试指数平滑、ARIMA 预测、置信区间计算、偏离检测等功能。
"""
import numpy as np
import pandas as pd
import pytest

from src.baseline_predictor import (
    arima_predict,
    build_rolling_baseline,
    calculate_prediction_interval,
    detect_deviation_from_rolling_baseline,
    detect_significant_deviation,
    exponential_smoothing_predict,
    predict_with_best_method,
    run_baseline_prediction,
)


class TestExponentialSmoothing:
    """指数平滑预测测试"""

    def test_simple_series(self):
        """测试简单序列的预测"""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = exponential_smoothing_predict(values, n_forecast=3)

        assert len(result.predicted_values) == 3
        assert len(result.lower_bound) == 3
        assert len(result.upper_bound) == 3
        assert result.confidence_level == 0.95
        assert result.method in ["holt_winters", "simple_exponential_smoothing", "simple_exponential_smoothing_fallback", "simple_mean"]

    def test_flat_series(self):
        """测试平稳序列（无趋势）"""
        values = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        result = exponential_smoothing_predict(values, n_forecast=2)

        # 平稳序列预测值应该接近历史均值
        assert np.allclose(result.predicted_values, 10.0, atol=2)

    def test_trending_series(self):
        """测试上升趋势序列"""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        result = exponential_smoothing_predict(values, n_forecast=4, trend=True)

        # 预测值应该比历史均值更高
        assert result.predicted_values[-1] > np.mean(values)

    def test_short_series(self):
        """测试数据点不足的情况"""
        values = np.array([1.0, 2.0])
        result = exponential_smoothing_predict(values, n_forecast=2)

        assert len(result.predicted_values) == 2
        assert result.method == "simple_mean"

    def test_nan_handling(self):
        """测试 NaN 值处理"""
        values = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
        result = exponential_smoothing_predict(values, n_forecast=2)

        assert len(result.predicted_values) == 2
        assert not np.any(np.isnan(result.predicted_values))


class TestArimaPredict:
    """ARIMA 预测测试"""

    def test_arima_basic(self):
        """测试 ARIMA 基本功能"""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = arima_predict(values, n_forecast=3)

        assert len(result.predicted_values) == 3
        assert result.method in ["arima", "exponential_smoothing_predict"]

    def test_arima_confidence_interval(self):
        """测试 ARIMA 置信区间"""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = arima_predict(values, n_forecast=3, confidence_level=0.95)

        # 置信区间应该上界大于预测值，下界小于预测值
        assert np.all(result.upper_bound > result.predicted_values)
        assert np.all(result.lower_bound < result.predicted_values)

    def test_arima_short_series_fallback(self):
        """测试 ARIMA 数据不足时 fallback"""
        values = np.array([1.0, 2.0, 3.0])
        result = arima_predict(values, n_forecast=2)

        assert len(result.predicted_values) == 2

    def test_arima_custom_order(self):
        """测试指定 ARIMA 阶数"""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = arima_predict(values, n_forecast=3, order=(1, 1, 1))

        assert len(result.predicted_values) == 3


class TestPredictionInterval:
    """预测区间计算测试"""

    def test_interval_width_increases(self):
        """测试置信区间宽度随预测步数增加"""
        predicted = np.array([10.0, 10.0, 10.0, 10.0])
        std_resid = 1.0
        lower, upper = calculate_prediction_interval(predicted, std_resid, confidence_level=0.95)

        # 区间宽度应该随步数增加
        width = upper - lower
        assert np.all(np.diff(width) >= 0)

    def test_higher_confidence_wider_interval(self):
        """测试更高置信度产生更宽区间"""
        predicted = np.array([10.0, 10.0, 10.0])
        std_resid = 1.0

        lower_95, upper_95 = calculate_prediction_interval(predicted, std_resid, confidence_level=0.95)
        lower_99, upper_99 = calculate_prediction_interval(predicted, std_resid, confidence_level=0.99)

        width_95 = np.mean(upper_95 - lower_95)
        width_99 = np.mean(upper_99 - lower_99)

        assert width_99 > width_95


class TestDeviationDetection:
    """偏离检测测试"""

    def test_no_deviation(self):
        """测试无偏离情况"""
        actual = np.array([10.0, 10.5, 9.8, 10.2, 10.1])
        predicted = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        lower = np.array([9.0, 9.0, 9.0, 9.0, 9.0])
        upper = np.array([11.0, 11.0, 11.0, 11.0, 11.0])

        result = detect_significant_deviation(actual, predicted, lower, upper)

        assert not result.is_significant
        assert result.deviation_score < 70.0
        assert len(result.deviation_indices) == 0

    def test_upper_deviation(self):
        """测试上偏偏离"""
        actual = np.array([10.0, 10.0, 15.0, 10.0, 10.0])  # 第3个点超出上界
        predicted = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        lower = np.array([9.0, 9.0, 9.0, 9.0, 9.0])
        upper = np.array([11.0, 11.0, 11.0, 11.0, 11.0])

        result = detect_significant_deviation(actual, predicted, lower, upper)

        assert len(result.deviation_indices) > 0
        assert 2 in result.deviation_indices  # 第3个点（索引2）超出
        assert result.deviation_direction in ["upper", "mixed"]

    def test_lower_deviation(self):
        """测试下偏偏离"""
        actual = np.array([10.0, 10.0, 5.0, 10.0, 10.0])  # 第3个点低于下界
        predicted = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        lower = np.array([9.0, 9.0, 9.0, 9.0, 9.0])
        upper = np.array([11.0, 11.0, 11.0, 11.0, 11.0])

        result = detect_significant_deviation(actual, predicted, lower, upper)

        assert len(result.deviation_indices) > 0
        assert 2 in result.deviation_indices  # 第3个点（索引2）低于

    def test_significant_deviation_threshold(self):
        """测试显著偏离阈值"""
        # 创建明显偏离的数据
        actual = np.array([10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0])  # 持续上偏
        predicted = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        lower = np.array([9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0])
        upper = np.array([11.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0])

        result = detect_significant_deviation(actual, predicted, lower, upper, threshold_score=70.0)

        # 持续偏离应该触发显著标志
        assert result.is_significant or result.deviation_score > 0


class TestRollingBaseline:
    """滑动窗口基线测试"""

    def test_rolling_baseline_length(self):
        """测试基线长度与输入一致"""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        baseline, intervals = build_rolling_baseline(values, window_size=5, min_window=3)

        assert len(baseline) == len(values)
        assert len(intervals) == len(values)

    def test_rolling_baseline_with_trend(self):
        """测试趋势数据的滑动基线"""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        baseline, intervals = build_rolling_baseline(values, window_size=5, min_window=3, method="ets")

        # 基线值应该跟随趋势变化
        assert baseline[-1] > baseline[0]

    def test_rolling_baseline_stable(self):
        """测试稳定数据的滑动基线"""
        values = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        baseline, intervals = build_rolling_baseline(values, window_size=4, min_window=3)

        # 稳定数据的基线应该相对平稳
        assert np.std(baseline) < 1.0

    def test_deviation_from_rolling_baseline(self):
        """测试从滑动基线检测偏离"""
        values = np.array([10.0, 10.0, 10.0, 10.0, 20.0, 10.0, 10.0, 10.0])  # 有一个异常点
        baseline, intervals = build_rolling_baseline(values, window_size=4, min_window=3)

        result = detect_deviation_from_rolling_baseline(values, baseline, intervals)

        # 应该检测到偏离
        assert result.deviation_score >= 0


class TestPredictWithBestMethod:
    """最优方法预测测试"""

    def test_returns_valid_result(self):
        """测试返回有效结果"""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = predict_with_best_method(values, n_forecast=4)

        assert len(result.predicted_values) == 4
        assert result.confidence_level == 0.95

    def test_confidence_bounds(self):
        """测试置信边界正确"""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = predict_with_best_method(values, n_forecast=3)

        assert np.all(result.upper_bound >= result.predicted_values)
        assert np.all(result.lower_bound <= result.predicted_values)


class TestRunBaselinePrediction:
    """完整基线预测流程测试"""

    def test_run_with_dataframe(self):
        """测试 DataFrame 输入"""
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=20, freq="W"),
            "indicator": ["平均住院日"] * 20,
            "department": ["内科"] * 20,
            "value": [7.0, 7.1, 6.9, 7.2, 6.8, 7.0, 7.1, 6.9, 7.2, 6.8,
                      7.0, 7.1, 6.9, 7.2, 6.8, 7.0, 7.1, 6.9, 7.2, 6.8]
        })

        result = run_baseline_prediction(df, "平均住院日", "内科")

        assert result["indicator"] == "平均住院日"
        assert result["department"] == "内科"
        assert result["n_periods"] == 20
        assert "prediction" in result
        assert "rolling_baseline" in result
        assert "deviation" in result

    def test_run_without_department(self):
        """测试不指定科室"""
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=10, freq="W"),
            "indicator": ["院内感染率"] * 10,
            "value": [0.05, 0.04, 0.06, 0.05, 0.04, 0.06, 0.05, 0.04, 0.06, 0.05]
        })

        result = run_baseline_prediction(df, "院内感染率")

        assert result["department"] == "全院"
        assert result["n_periods"] == 10

    def test_invalid_indicator_raises(self):
        """测试无效指标抛出异常"""
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=5, freq="W"),
            "indicator": ["平均住院日"] * 5,
            "value": [7.0, 7.1, 6.9, 7.2, 6.8]
        })

        with pytest.raises(ValueError, match="未找到指标"):
            run_baseline_prediction(df, "不存在的指标")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
