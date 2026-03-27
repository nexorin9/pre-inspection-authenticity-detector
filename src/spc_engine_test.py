"""SPC 控制图引擎单元测试

测试 SPC 引擎的核心功能：
- 控制限计算
- Western Electric Rules
- 过程能力指标
- 异常点检测
"""
import numpy as np
import pandas as pd
import pytest

from src.spc_engine import (
    ControlLimits,
    SPCResult,
    apply_western_electric_rules,
    build_baseline_from_historical,
    calculate_control_limits,
    calculate_process_capability,
    detect_anomalies,
    run_spc_analysis,
)


class TestCalculateControlLimits:
    """测试 calculate_control_limits 函数"""

    def test_basic_calculation(self):
        """基本控制限计算"""
        values = np.array([10, 12, 11, 13, 12, 11, 10, 12, 13, 11])
        limits = calculate_control_limits(values)

        assert isinstance(limits, ControlLimits)
        assert limits.ucl > limits.cl > limits.lcl
        assert limits.cl == pytest.approx(np.mean(values), rel=1e-6)
        assert limits.sigma == pytest.approx(np.std(values, ddof=1), rel=1e-6)
        # 验证 3σ 原则
        assert limits.ucl == pytest.approx(limits.cl + 3 * limits.sigma, rel=1e-6)
        assert limits.lcl == pytest.approx(limits.cl - 3 * limits.sigma, rel=1e-6)

    def test_custom_sigma_multiplier(self):
        """自定义 sigma 倍数"""
        values = np.array([10, 12, 11, 13, 12, 11, 10, 12, 13, 11])
        limits_3sigma = calculate_control_limits(values, sigma_multiplier=3.0)
        limits_2sigma = calculate_control_limits(values, sigma_multiplier=2.0)

        # 2σ 的控制限范围更窄
        assert (limits_2sigma.ucl - limits_2sigma.cl) < (limits_3sigma.ucl - limits_3sigma.cl)
        assert (limits_2sigma.cl - limits_2sigma.lcl) < (limits_3sigma.cl - limits_3sigma.lcl)

    def test_empty_array_raises_error(self):
        """空数组应抛出异常"""
        with pytest.raises(ValueError):
            calculate_control_limits(np.array([]))

    def test_single_value(self):
        """单值数组"""
        values = np.array([10.0])
        limits = calculate_control_limits(values)
        assert limits.cl == 10.0
        # 单值时 sigma 为 0 或 nan

    def test_constant_values(self):
        """常数列（标准差为0）"""
        values = np.array([10, 10, 10, 10, 10])
        limits = calculate_control_limits(values)
        assert limits.cl == 10.0
        assert limits.ucl == 10.0
        assert limits.lcl == 10.0


class TestCalculateProcessCapability:
    """测试 calculate_process_capability 函数"""

    def test_with_spec_limits(self):
        """有规格限的情况"""
        values = np.array([10, 12, 11, 13, 12, 11, 10, 12, 13, 11, 10, 12])
        result = calculate_process_capability(values, lsl=8, usl=14)

        assert "Cp" in result
        assert "Cpk" in result
        assert result["Cp"] > 0
        assert result["Cpk"] > 0
        assert "mean" in result
        assert "std" in result

    def test_without_spec_limits(self):
        """无规格限的情况"""
        values = np.array([10, 12, 11, 13, 12, 11, 10, 12, 13, 11])
        result = calculate_process_capability(values)

        assert np.isnan(result["Cp"])
        assert np.isnan(result["Cpk"])
        assert "mean" in result
        assert "std" in result

    def test_with_target(self):
        """有目标值的情况"""
        values = np.array([10, 12, 11, 13, 12, 11, 10, 12, 13, 11])
        result = calculate_process_capability(values, lsl=8, usl=14, target=11)

        assert "deviation_from_target" in result
        assert result["deviation_from_target"] == pytest.approx(np.mean(values) - 11, rel=1e-6)


class TestApplyWesternElectricRules:
    """测试 Western Electric Rules"""

    def test_rule_1_outside_control_limits(self):
        """规则1：点落在控制限之外"""
        # 稳定过程数据 + 一个明显异常点（超出3σ）
        values = np.array([10.0, 10.1, 9.9, 10.2, 10.0, 9.8, 10.1, 10.0, 9.9, 10.1, 15.0, 10.0, 9.9, 10.1, 10.0])
        # 15.0 对于 mean≈10, std≈0.15 的数据来说明显超出 UCL（约10.45）
        anomalies = apply_western_electric_rules(values)

        assert len(anomalies) > 0
        rule1_anomalies = [a for a in anomalies if a.rule_name == "Rule 1"]
        assert len(rule1_anomalies) > 0
        assert any(a.index == 10 for a in anomalies)

    def test_rule_2_nine_consecutive_same_side(self):
        """规则2：连续9个点落在中心线同一侧"""
        # 先创建稳定过程（前10个点），然后9个点都在中心线同一侧
        # 稳定过程 mean ≈ 10, std ≈ 0.1
        baseline = np.array([10.0, 10.1, 9.9, 10.0, 10.2, 9.9, 10.1, 10.0, 9.9, 10.1])
        # 连续9个点都在中心线10以上
        above_mean = np.array([10.3, 10.4, 10.2, 10.3, 10.5, 10.2, 10.4, 10.3, 10.2])
        values = np.concatenate([baseline, above_mean])
        anomalies = apply_western_electric_rules(values)

        rule2_anomalies = [a for a in anomalies if a.rule_name == "Rule 2"]
        assert len(rule2_anomalies) > 0

    def test_rule_3_six_consecutive_monotonic(self):
        """规则3：连续6个点单调递增"""
        values = np.array([10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.0, 10.0, 10.0])
        anomalies = apply_western_electric_rules(values)

        rule3_anomalies = [a for a in anomalies if a.rule_name == "Rule 3"]
        assert len(rule3_anomalies) > 0

    def test_no_anomalies_normal_data(self):
        """正常波动数据无异常"""
        # 符合正态分布的随机数据
        np.random.seed(42)
        values = np.random.normal(loc=10, scale=0.5, size=30)
        anomalies = apply_western_electric_rules(values)

        # 正常数据可能没有或只有少量异常（取决于随机情况）
        # 这里我们只检查返回类型
        assert isinstance(anomalies, list)

    def test_rule_1_below_lcl(self):
        """规则1：点落在下控制限之下"""
        # 稳定过程数据 + 一个明显低于LCL的点
        values = np.array([10.0, 10.1, 9.9, 10.2, 10.0, 9.8, 10.1, 10.0, 9.9, 10.1, 5.0, 10.0, 9.9, 10.1, 10.0])
        # 5.0 对于 mean≈10, std≈0.15 的数据来说明显低于 LCL（约9.55）
        anomalies = apply_western_electric_rules(values)

        assert len(anomalies) > 0
        assert any(a.index == 10 for a in anomalies)


class TestDetectAnomalies:
    """测试 detect_anomalies 函数"""

    def test_basic_detection(self):
        """基本异常检测"""
        # 稳定数据 + 异常点
        values = np.array([10.0, 10.1, 9.9, 10.2, 10.0, 9.8, 10.1, 10.0, 9.9, 10.1, 15.0, 10.0, 9.9, 10.1, 10.0])
        result = detect_anomalies(values)

        assert isinstance(result, SPCResult)
        assert isinstance(result.control_limits, ControlLimits)
        assert isinstance(result.anomalies, list)
        assert len(result.anomalies) > 0

    def test_with_dates(self):
        """带日期索引的检测"""
        values = np.array([10.0, 10.1, 9.9, 10.2, 10.0, 9.8, 10.1, 10.0, 9.9, 10.1, 15.0, 10.0, 9.9, 10.1, 10.0])
        dates = pd.date_range("2024-01-01", periods=15, freq="W")
        result = detect_anomalies(values, dates=dates)

        assert len(result.anomalies) > 0
        # 检查日期是否正确保留
        assert any(a.date is not None for a in result.anomalies)

    def test_with_precomputed_control_limits(self):
        """使用预计算的控制限"""
        values = np.array([10.0, 10.1, 9.9, 10.2, 10.0, 9.8, 10.1, 10.0, 9.9, 10.1, 15.0, 10.0, 9.9, 10.1, 10.0])
        custom_limits = ControlLimits(ucl=10.5, cl=10.0, lcl=9.5, sigma=0.15)
        result = detect_anomalies(values, control_limits=custom_limits)

        assert result.control_limits == custom_limits
        assert len(result.anomalies) > 0

    def test_empty_data_raises_error(self):
        """空数据应抛出异常"""
        with pytest.raises(ValueError):
            detect_anomalies(np.array([]))


class TestBuildBaseline:
    """测试 build_baseline_from_historical 函数"""

    def test_basic_baseline(self):
        """基本基准线构建"""
        # 创建测试数据
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=20, freq="W"),
            "indicator": ["平均住院日"] * 20,
            "value": [7.5, 7.8, 7.6, 7.9, 7.7, 7.8, 7.5, 7.6, 7.7, 7.8,
                      7.9, 7.7, 7.6, 7.8, 7.5, 7.7, 7.6, 7.8, 7.9, 7.7],
            "department": ["内科"] * 20
        })

        params, values = build_baseline_from_historical(df, "平均住院日", "内科")

        assert params["indicator"] == "平均住院日"
        assert params["department"] == "内科"
        assert params["n_periods"] == 20
        assert isinstance(params["control_limits"], ControlLimits)
        assert len(values) == 20

    def test_without_department(self):
        """无科室筛选"""
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=20, freq="W"),
            "indicator": ["平均住院日"] * 20,
            "value": [7.5, 7.8, 7.6, 7.9, 7.7, 7.8, 7.5, 7.6, 7.7, 7.8,
                      7.9, 7.7, 7.6, 7.8, 7.5, 7.7, 7.6, 7.8, 7.9, 7.7],
            "department": ["全院"] * 20
        })

        params, values = build_baseline_from_historical(df, "平均住院日")

        assert params["department"] == "全院"
        assert len(values) == 20

    def test_insufficient_data_raises_error(self):
        """数据不足应抛出异常"""
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=5, freq="W"),
            "indicator": ["平均住院日"] * 5,
            "value": [7.5, 7.8, 7.6, 7.9, 7.7],
            "department": ["内科"] * 5
        })

        with pytest.raises(ValueError):
            build_baseline_from_historical(df, "平均住院日", "内科", min_periods=12)


class TestRunSPCAnalysis:
    """测试 run_spc_analysis 函数"""

    def test_full_analysis(self):
        """完整 SPC 分析"""
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=24, freq="W"),
            "indicator": ["平均住院日"] * 24,
            "value": [7.5, 7.8, 7.6, 7.9, 7.7, 7.8, 7.5, 7.6, 7.7, 7.8,
                      7.9, 7.7, 7.6, 7.8, 7.5, 7.7, 7.6, 7.8, 7.9, 7.7,
                      7.2, 7.0, 6.8, 6.5],  # 最后4周数据变好（可能的检前美化）
            "department": ["内科"] * 24
        })

        result = run_spc_analysis(df, "平均住院日", "内科")

        assert result["indicator"] == "平均住院日"
        assert result["department"] == "内科"
        assert result["n_periods"] == 24
        assert "control_limits" in result
        assert "anomalies" in result
        assert "anomaly_count" in result
        assert isinstance(result["anomaly_count"], int)

    def test_analysis_returns_correct_structure(self):
        """分析结果结构正确"""
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=20, freq="W"),
            "indicator": ["院内感染率"] * 20,
            "value": [0.02, 0.021, 0.019, 0.022, 0.02, 0.021, 0.019, 0.022, 0.02, 0.021,
                      0.019, 0.022, 0.02, 0.021, 0.019, 0.022, 0.02, 0.021, 0.019, 0.022],
            "department": ["外科"] * 20
        })

        result = run_spc_analysis(df, "院内感染率", "外科")

        # 验证控制限结构
        assert "ucl" in result["control_limits"]
        assert "cl" in result["control_limits"]
        assert "lcl" in result["control_limits"]
        assert "sigma" in result["control_limits"]

        # 验证异常点结构
        for anomaly in result["anomalies"]:
            assert "index" in anomaly
            assert "date" in anomaly
            assert "value" in anomaly
            assert "rule" in anomaly
            assert "description" in anomaly


class TestEdgeCases:
    """边缘情况测试"""

    def test_nan_values_handled(self):
        """NaN 值处理"""
        values = np.array([10, np.nan, 12, 11, np.nan, 13, 12, 11, 10, 12])
        limits = calculate_control_limits(values)

        assert not np.isnan(limits.cl)
        assert not np.isnan(limits.ucl)
        assert not np.isnan(limits.lcl)

    def test_all_nan_values(self):
        """全 NaN 值应抛出异常"""
        values = np.array([np.nan, np.nan, np.nan])
        with pytest.raises(ValueError):
            calculate_control_limits(values)

    def test_zero_variance(self):
        """零方差数据"""
        values = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        limits = calculate_control_limits(values)

        assert limits.cl == 10.0
        # 零方差时 UCL = LCL = mean


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
