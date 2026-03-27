"""LLM Reporter 模块单元测试"""
import os
import tempfile
from unittest.mock import patch

import pytest

from src.llm_reporter import (
    build_prompt,
    check_api_key,
    generate_department_summary,
    generate_full_report,
    generate_narrative_report,
    generate_risk_level,
    generate_template_report,
    save_report,
)


class TestCheckApiKey:
    """测试 API Key 检查功能"""

    def test_check_api_key_with_valid_key(self):
        """测试有有效 API key 的情况"""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test1234567890abcdef"}):
            result = check_api_key()
            assert result == "sk-test1234567890abcdef"

    def test_check_api_key_with_placeholder(self):
        """测试 placeholder API key 的情况"""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "your_api_key_here"}):
            result = check_api_key()
            assert result is None

    def test_check_api_key_with_empty(self):
        """测试空 API key 的情况"""
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            result = check_api_key()
            assert result is None

    def test_check_api_key_not_set(self):
        """测试未设置 API key 的情况"""
        with patch.dict(os.environ, {}, clear=True):
            if "OPENAI_API_KEY" in os.environ:
                del os.environ["OPENAI_API_KEY"]
            result = check_api_key()
            assert result is None

    def test_check_api_key_too_short(self):
        """测试 API key 太短的情况"""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "short"}):
            result = check_api_key()
            assert result is None


class TestBuildPrompt:
    """测试 Prompt 构建功能"""

    def test_build_prompt_single_indicator(self):
        """测试单指标 prompt 构建"""
        detection_result = {
            "indicator": "平均住院日",
            "department": "内科",
            "beautification_score": 75.5,
            "beautification_type": "trend",
            "is_suspected": True,
            "trend_score": 80.0,
            "threshold_score": 30.0,
            "spc_deviation_score": 60.0,
            "consecutive_improving_weeks": 5,
            "improvement_magnitude": 15.2,
            "inspection_window": {
                "start_date": "2024-05-01",
                "end_date": "2024-05-29",
                "duration_weeks": 5,
                "confidence": 0.75
            },
            "description": "检测到趋势美化模式"
        }

        prompt = build_prompt(detection_result)

        assert "平均住院日" in prompt
        assert "75.5" in prompt
        assert "trend" in prompt
        assert "是" in prompt  # 疑似美化

    def test_build_prompt_multi_indicator(self):
        """测试多指标 prompt 构建"""
        detection_result = {
            "overall_score": 65.0,
            "risk_level": "high",
            "suspected_indicators": ["平均住院日（内科）", "院内感染率（外科）"],
            "clean_indicators": ["床位周转率（ICU）"],
            "department_scores": {"内科": 75.0, "外科": 70.0, "ICU": 30.0},
            "details": [
                {
                    "indicator": "平均住院日",
                    "department": "内科",
                    "beautification_score": 75.0,
                    "beautification_type": "trend",
                    "is_suspected": True,
                    "description": "检测到趋势美化"
                }
            ]
        }

        prompt = build_prompt(detection_result)

        assert "65.0" in prompt
        assert "high" in prompt
        assert "平均住院日（内科）" in prompt
        assert "ICU" in prompt

    def test_build_prompt_without_details(self):
        """测试不包含详细信息的 prompt"""
        detection_result = {
            "overall_score": 50.0,
            "risk_level": "medium",
            "suspected_indicators": [],
            "clean_indicators": ["指标1", "指标2"],
            "department_scores": {}
        }

        prompt = build_prompt(detection_result, include_details=False)

        assert "50.0" in prompt
        assert "详细指标分析" not in prompt


class TestGenerateRiskLevel:
    """测试风险等级评估功能"""

    def test_risk_level_high(self):
        """测试高风险等级"""
        result = {"overall_score": 85.0}
        assert generate_risk_level(result) == "high"

        result = {"beautification_score": 85.0}
        assert generate_risk_level(result) == "high"

    def test_risk_level_medium(self):
        """测试中风险等级"""
        result = {"overall_score": 65.0}
        assert generate_risk_level(result) == "medium"

        result = {"beautification_score": 65.0}
        assert generate_risk_level(result) == "medium"

    def test_risk_level_low(self):
        """测试低风险等级"""
        result = {"overall_score": 20.0}
        assert generate_risk_level(result) == "low"

        result = {"beautification_score": 20.0}
        assert generate_risk_level(result) == "low"

    def test_risk_level_boundary_high(self):
        """测试高风险边界值"""
        result = {"overall_score": 80.0}
        assert generate_risk_level(result) == "high"

    def test_risk_level_boundary_medium(self):
        """测试中风险边界值"""
        result = {"overall_score": 60.0}
        assert generate_risk_level(result) == "medium"


class TestGenerateDepartmentSummary:
    """测试科室摘要生成功能"""

    def test_department_summary_single_result(self):
        """测试单指标结果的科室摘要"""
        detection_result = {
            "indicator": "平均住院日",
            "department": "内科",
            "beautification_score": 70.0,
            "beautification_type": "trend",
            "is_suspected": True
        }

        summary = generate_department_summary(detection_result, "内科")

        assert "内科" in summary
        assert "70.0" in summary
        assert "trend" in summary
        assert "是" in summary

    def test_department_summary_multi_result(self):
        """测试多指标结果的科室摘要"""
        detection_result = {
            "overall_score": 65.0,
            "risk_level": "high",
            "suspected_indicators": ["平均住院日（内科）"],
            "clean_indicators": [],
            "department_scores": {"内科": 70.0, "外科": 50.0},
            "details": [
                {
                    "indicator": "平均住院日",
                    "department": "内科",
                    "beautification_score": 70.0,
                    "is_suspected": True
                },
                {
                    "indicator": "院内感染率",
                    "department": "外科",
                    "beautification_score": 50.0,
                    "is_suspected": False
                }
            ]
        }

        summary = generate_department_summary(detection_result, "内科")

        assert "内科" in summary
        assert "70.0" in summary
        assert "平均住院日" in summary

    def test_department_summary_not_found(self):
        """测试科室不存在的情况"""
        detection_result = {
            "overall_score": 65.0,
            "details": [
                {
                    "indicator": "平均住院日",
                    "department": "内科",
                    "beautification_score": 70.0
                }
            ]
        }

        summary = generate_department_summary(detection_result, "不存在的科室")

        assert "未找到" in summary or "不存在" in summary


class TestGenerateTemplateReport:
    """测试模板报告生成功能"""

    def test_template_report_single_indicator(self):
        """测试单指标模板报告"""
        detection_result = {
            "indicator": "平均住院日",
            "department": "内科",
            "beautification_score": 75.5,
            "beautification_type": "trend",
            "is_suspected": True,
            "trend_score": 80.0,
            "threshold_score": 30.0,
            "spc_deviation_score": 60.0,
            "consecutive_improving_weeks": 5,
            "improvement_magnitude": 15.2,
            "inspection_window": {
                "start_date": "2024-05-01",
                "end_date": "2024-05-29",
                "duration_weeks": 5,
                "confidence": 0.75
            },
            "description": "检测到趋势美化模式"
        }

        report = generate_template_report(detection_result)

        assert "平均住院日" in report
        assert "75.5" in report
        assert "trend" in report
        assert "是" in report
        assert "5" in report  # 连续变好周数
        assert "15.2" in report  # 改善幅度

    def test_template_report_multi_indicator(self):
        """测试多指标模板报告"""
        detection_result = {
            "overall_score": 65.0,
            "risk_level": "high",
            "suspected_indicators": ["平均住院日（内科）", "院内感染率（外科）"],
            "clean_indicators": ["床位周转率（ICU）"],
            "department_scores": {"内科": 75.0, "外科": 70.0, "ICU": 30.0}
        }

        report = generate_template_report(detection_result)

        assert "65.0" in report
        assert "high" in report
        assert "2" in report  # 疑似美化指标数
        assert "1" in report  # 正常指标数


class TestGenerateNarrativeReport:
    """测试叙述性报告生成功能"""

    def test_narrative_report_without_api_key(self):
        """测试无 API key 时降级到模板"""
        with patch("src.llm_reporter.check_api_key", return_value=None):
            detection_result = {
                "indicator": "平均住院日",
                "department": "内科",
                "beautification_score": 75.0,
                "beautification_type": "trend",
                "is_suspected": True
            }

            report = generate_narrative_report(detection_result, use_llm=True)

            # 应该返回模板报告
            assert "平均住院日" in report
            assert "模板报告" in report or "v1.0.0" in report

    def test_narrative_report_with_llm_disabled(self):
        """测试强制使用模板"""
        detection_result = {
            "indicator": "平均住院日",
            "department": "内科",
            "beautification_score": 75.0,
            "beautification_type": "trend",
            "is_suspected": True
        }

        report = generate_narrative_report(detection_result, use_llm=False)

        assert "平均住院日" in report


class TestGenerateFullReport:
    """测试完整报告生成功能"""

    def test_generate_full_report_structure(self):
        """测试完整报告结构"""
        detection_result = {
            "overall_score": 65.0,
            "risk_level": "high",
            "suspected_indicators": ["平均住院日（内科）"],
            "clean_indicators": [],
            "department_scores": {"内科": 70.0, "外科": 50.0},
            "details": []
        }

        reports = generate_full_report(detection_result)

        assert "narrative" in reports
        assert "template" in reports
        assert "summary" in reports
        assert "department_summaries" in reports
        assert "内科" in reports["department_summaries"]
        assert "外科" in reports["department_summaries"]


class TestSaveReport:
    """测试报告保存功能"""

    def test_save_markdown_report(self):
        """测试保存 Markdown 报告"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "report.md")

            save_report("# Test Report\n\nContent", output_path, "markdown")

            assert os.path.exists(output_path)
            with open(output_path, encoding="utf-8") as f:
                content = f.read()
            assert "Test Report" in content

    def test_save_html_report(self):
        """测试保存 HTML 报告"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "report.html")

            save_report("# Test Report\n\nContent", output_path, "html")

            assert os.path.exists(output_path)
            with open(output_path, encoding="utf-8") as f:
                content = f.read()
            assert "<html>" in content
            assert "Test Report" in content

    def test_save_report_creates_parent_dirs(self):
        """测试保存报告时自动创建父目录"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "subdir", "report.md")

            save_report("# Test Report\n\nContent", output_path, "markdown")

            assert os.path.exists(output_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
