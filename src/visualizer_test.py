"""可视化报告生成模块测试"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 确保可以导入 src 模块
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.beautification_detector import (
    BeautificationType,
    IndicatorBeautificationResult,
    InspectionWindow,
    MultiIndicatorResult,
)
from src.spc_engine import AnomalyPoint, ControlLimits
from src.visualizer import (
    _ensure_output_dir,
    plot_batch_summary,
    plot_beautification_heatmap,
    plot_control_chart,
    plot_department_ranking,
    plot_inspection_window,
    plot_trend_comparison,
    save_report_figures,
)


class TestEnsureOutputDir:
    """测试 _ensure_output_dir 函数"""

    def test_creates_directory(self, tmp_path):
        """测试创建目录"""
        test_dir = tmp_path / "test_output"
        result = _ensure_output_dir(str(test_dir))
        assert test_dir.exists()
        assert result == test_dir


class TestPlotControlChart:
    """测试 plot_control_chart 函数"""

    def test_basic_control_chart(self, tmp_path):
        """测试基本控制图生成"""
        values = np.array([8.0, 8.5, 7.8, 8.2, 8.1, 7.9, 8.3, 8.4, 8.0, 8.2])
        dates = np.arange(len(values))
        limits = ControlLimits(ucl=9.0, cl=8.0, lcl=7.0, sigma=0.5)

        save_path = tmp_path / "control_chart.png"
        result = plot_control_chart(
            values, dates, limits,
            title="测试控制图",
            save_path=str(save_path)
        )

        assert save_path.exists()
        assert "control_chart.png" in result

    def test_control_chart_with_anomalies(self, tmp_path):
        """测试带异常点的控制图"""
        values = np.array([8.0, 8.5, 7.8, 9.5, 8.2, 7.9, 6.8, 8.3, 8.4, 8.0])
        dates = np.arange(len(values))
        limits = ControlLimits(ucl=9.0, cl=8.0, lcl=7.0, sigma=0.5)

        anomalies = [
            AnomalyPoint(index=3, date=3, value=9.5, rule_name="Rule 1", description="超出UCL"),
            AnomalyPoint(index=6, date=6, value=6.8, rule_name="Rule 1", description="超出LCL")
        ]

        save_path = tmp_path / "control_chart_anomalies.png"
        plot_control_chart(
            values, dates, limits, anomalies,
            title="带异常点的控制图",
            save_path=str(save_path)
        )

        assert save_path.exists()

    def test_control_chart_with_window(self, tmp_path):
        """测试带评审窗口的控制图"""
        values = np.array([8.0, 8.5, 7.8, 8.2, 8.1, 7.9, 7.5, 7.3, 7.1, 7.0])
        dates = np.arange(len(values))
        limits = ControlLimits(ucl=9.0, cl=8.0, lcl=7.0, sigma=0.5)

        window = InspectionWindow(
            start_index=5,
            end_index=9,
            start_date="2024-05-01",
            end_date="2024-06-01",
            duration_weeks=5,
            confidence=0.75
        )

        save_path = tmp_path / "control_chart_window.png"
        plot_control_chart(
            values, dates, limits,
            title="带评审窗口的控制图",
            save_path=str(save_path),
            inspection_window=window
        )

        assert save_path.exists()


class TestPlotTrendComparison:
    """测试 plot_trend_comparison 函数"""

    def test_basic_trend_comparison(self, tmp_path):
        """测试基本趋势对比图"""
        actual = np.array([8.0, 8.5, 7.8, 8.2, 8.1, 7.9, 7.5, 7.3, 7.1, 7.0])
        dates = np.arange(len(actual))
        predicted = np.array([8.0, 8.1, 8.0, 8.1, 8.0, 8.1, 8.0, 8.1, 8.0, 8.1])
        lower = predicted - 0.5
        upper = predicted + 0.5

        save_path = tmp_path / "trend.png"
        plot_trend_comparison(
            actual, dates, predicted, lower, upper,
            title="测试趋势对比",
            save_path=str(save_path)
        )

        assert save_path.exists()


class TestPlotBeautificationHeatmap:
    """测试 plot_beautification_heatmap 函数"""

    def test_empty_result(self, tmp_path):
        """测试空结果的绘图"""
        multi_result = MultiIndicatorResult(
            overall_score=0.0,
            suspected_indicators=[],
            clean_indicators=[],
            department_scores={},
            risk_level="low",
            details=[]
        )

        save_path = tmp_path / "heatmap.png"
        plot_beautification_heatmap(
            multi_result,
            save_path=str(save_path)
        )

        assert save_path.exists()

    def test_with_details(self, tmp_path):
        """测试带详情的热力图"""
        details = [
            IndicatorBeautificationResult(
                indicator="平均住院日",
                department="内科",
                beautification_score=65.0,
                beautification_type=BeautificationType.TREND_BEAUTIFICATION,
                is_suspected=True,
                inspection_window=None,
                trend_score=70.0,
                threshold_score=30.0,
                spc_deviation_score=60.0,
                consecutive_improving_weeks=5,
                improvement_magnitude=15.0,
                description="趋势美化"
            ),
            IndicatorBeautificationResult(
                indicator="院内感染率",
                department="内科",
                beautification_score=35.0,
                beautification_type=BeautificationType.NONE,
                is_suspected=False,
                inspection_window=None,
                trend_score=20.0,
                threshold_score=10.0,
                spc_deviation_score=15.0,
                consecutive_improving_weeks=2,
                improvement_magnitude=5.0,
                description="无美化"
            )
        ]

        multi_result = MultiIndicatorResult(
            overall_score=50.0,
            suspected_indicators=["平均住院日（内科）"],
            clean_indicators=["院内感染率（内科）"],
            department_scores={"内科": 50.0},
            risk_level="medium",
            details=details
        )

        save_path = tmp_path / "heatmap_detail.png"
        plot_beautification_heatmap(
            multi_result,
            save_path=str(save_path)
        )

        assert save_path.exists()


class TestPlotInspectionWindow:
    """测试 plot_inspection_window 函数"""

    def test_basic_window_plot(self, tmp_path):
        """测试基本窗口标注"""
        values = np.array([8.0, 8.5, 7.8, 8.2, 8.1, 7.9, 7.5, 7.3, 7.1, 7.0])
        dates = np.arange(len(values))

        window = InspectionWindow(
            start_index=5,
            end_index=9,
            start_date="2024-05-01",
            end_date="2024-06-01",
            duration_weeks=5,
            confidence=0.75
        )

        save_path = tmp_path / "window.png"
        plot_inspection_window(
            values, dates, window, 65.0,
            title="测试评审窗口",
            save_path=str(save_path)
        )

        assert save_path.exists()


class TestPlotDepartmentRanking:
    """测试 plot_department_ranking 函数"""

    def test_basic_ranking(self, tmp_path):
        """测试基本科室排名"""
        scores = {
            "内科": 65.0,
            "外科": 45.0,
            "ICU": 75.0,
            "儿科": 30.0
        }

        save_path = tmp_path / "ranking.png"
        plot_department_ranking(
            scores,
            save_path=str(save_path)
        )

        assert save_path.exists()


class TestPlotBatchSummary:
    """测试 plot_batch_summary 函数"""

    def test_empty_batch(self, tmp_path):
        """测试空批量结果"""
        save_path = tmp_path / "batch.png"
        plot_batch_summary(
            [],
            save_path=str(save_path)
        )

        assert save_path.exists()

    def test_with_batch_results(self, tmp_path):
        """测试带批量结果的图表"""
        batch_results = [
            {
                "file_name": "内科_2024.csv",
                "overall_score": 65.0,
                "risk_level": "high",
                "department_scores": {"内科": 65.0}
            },
            {
                "file_name": "外科_2024.csv",
                "overall_score": 45.0,
                "risk_level": "medium",
                "department_scores": {"外科": 45.0}
            }
        ]

        save_path = tmp_path / "batch.png"
        plot_batch_summary(
            batch_results,
            save_path=str(save_path)
        )

        assert save_path.exists()


class TestSaveReportFigures:
    """测试 save_report_figures 函数"""

    def test_empty_call(self, tmp_path):
        """测试空调用"""
        result = save_report_figures(str(tmp_path))
        assert isinstance(result, dict)

    def test_with_spc_result(self, tmp_path):
        """测试带 SPC 结果的保存"""
        # 创建测试数据
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=20, freq="W"),
            "indicator": ["平均住院日"] * 20,
            "value": [8.0, 8.5, 7.8, 8.2, 8.1, 7.9, 7.5, 7.3, 7.1, 7.0,
                     6.8, 6.5, 6.3, 6.1, 6.0, 5.8, 5.6, 5.5, 5.4, 5.3]
        })

        spc_result = {
            "control_limits": {
                "ucl": 9.0,
                "cl": 8.0,
                "lcl": 7.0,
                "sigma": 0.5
            },
            "anomalies": []
        }

        output_dir = str(tmp_path / "output")
        result = save_report_figures(
            output_dir=output_dir,
            spc_result=spc_result,
            df=df,
            indicator="平均住院日",
            department=None
        )

        assert isinstance(result, dict)
        assert "control_chart" in result


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
