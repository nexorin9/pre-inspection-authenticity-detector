"""主分析流程整合模块

整合 data_loader → spc_engine → baseline_predictor → beautification_detector → visualizer → llm_reporter
的完整流程，实现端到端的评审前美化检测分析。
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import click
import numpy as np
import pandas as pd

from src.baseline_predictor import run_baseline_prediction
from src.beautification_detector import (
    MultiIndicatorResult,
    run_beautification_detection,
)
from src.config import DEFAULT_METHOD, MIN_PRE_INSPECTION_WEEKS, SUPPORTED_METHODS, __version__
from src.data_loader import (
    get_available_indicators,
    get_date_range,
    get_departments,
    load_and_validate,
    pivot_to_timeseries,
)
from src.llm_reporter import generate_full_report, generate_hospital_summary
from src.spc_engine import run_spc_analysis
from src.visualizer import plot_batch_summary, save_report_figures


def load_and_prepare_data(
    input_file: str,
    indicator: Optional[str] = None,
    department: Optional[str] = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """加载并准备数据

    Args:
        input_file: 输入文件路径
        indicator: 指定指标（可选）
        department: 指定科室（可选）

    Returns:
        (准备好的 DataFrame, 数据信息字典)

    Raises:
        FileNotFoundError: 文件不存在
        DataValidationError: 数据校验失败
    """
    # 加载并校验数据
    df = load_and_validate(input_file)

    # 转换为时序格式
    df = pivot_to_timeseries(df)

    # 获取数据基本信息
    indicators = get_available_indicators(df)
    departments = get_departments(df)
    date_range = get_date_range(df)

    data_info = {
        "file_path": input_file,
        "total_records": len(df),
        "indicators": indicators,
        "departments": departments,
        "date_range": date_range,
        "requested_indicator": indicator,
        "requested_department": department
    }

    # 筛选指定指标
    if indicator:
        if indicator not in indicators:
            raise ValueError(f"指标 '{indicator}' 不在数据中。可用指标: {indicators}")
        df = df[df["indicator"] == indicator]

    # 筛选指定科室
    if department:
        if "department" in df.columns:
            if department not in df["department"].values:
                raise ValueError(f"科室 '{department}' 不在数据中。可用科室: {departments}")
            df = df[df["department"] == department]

    return df, data_info


def run_spc_analysis_for_data(
    df: pd.DataFrame,
    indicator: str,
    department: Optional[str] = None,
    sigma_multiplier: float = 3.0
) -> dict[str, Any]:
    """对数据进行 SPC 分析

    Args:
        df: DataFrame
        indicator: 指标名称
        department: 科室名称
        sigma_multiplier: 控制限倍数

    Returns:
        SPC 分析结果字典
    """
    try:
        result = run_spc_analysis(
            df=df,
            indicator=indicator,
            department=department,
            sigma_multiplier=sigma_multiplier
        )
        return result
    except Exception as e:
        return {
            "indicator": indicator,
            "department": department or "全院",
            "error": str(e),
            "anomalies": [],
            "anomaly_count": 0
        }


def run_baseline_prediction_for_data(
    df: pd.DataFrame,
    indicator: str,
    department: Optional[str] = None,
    n_forecast: int = 4,
    method: str = "ets",
    confidence_level: float = 0.95
) -> dict[str, Any]:
    """对数据进行基线预测分析

    Args:
        df: DataFrame
        indicator: 指标名称
        department: 科室名称
        n_forecast: 预测步数
        method: 预测方法
        confidence_level: 置信度

    Returns:
        基线预测结果字典
    """
    try:
        result = run_baseline_prediction(
            df=df,
            indicator=indicator,
            department=department,
            n_forecast=n_forecast,
            method=method,
            confidence_level=confidence_level
        )
        return result
    except Exception as e:
        return {
            "indicator": indicator,
            "department": department or "全院",
            "error": str(e),
            "deviation": {
                "is_significant": False,
                "score": 0.0,
                "description": f"预测失败: {str(e)}"
            }
        }


def run_beautification_detection_for_data(
    df: pd.DataFrame,
    indicator: Optional[str] = None,
    department: Optional[str] = None,
    beautification_threshold: float = 50.0,
    min_consecutive_weeks: int = MIN_PRE_INSPECTION_WEEKS
) -> dict[str, Any]:
    """对数据进行美化检测

    Args:
        df: DataFrame
        indicator: 指标名称（可选）
        department: 科室名称（可选）
        beautification_threshold: 美化得分阈值
        min_consecutive_weeks: 最小连续变好周数

    Returns:
        美化检测结果字典
    """
    try:
        result = run_beautification_detection(
            df=df,
            indicator=indicator,
            department=department,
            beautification_threshold=beautification_threshold,
            min_consecutive_weeks=min_consecutive_weeks
        )
        return result
    except Exception as e:
        if indicator:
            return {
                "indicator": indicator,
                "department": department or "全院",
                "beautification_score": 0.0,
                "beautification_type": "none",
                "is_suspected": False,
                "error": str(e),
                "description": f"美化检测失败: {str(e)}"
            }
        else:
            return {
                "overall_score": 0.0,
                "risk_level": "unknown",
                "suspected_indicators": [],
                "clean_indicators": [],
                "error": str(e)
            }


def generate_visualizations(
    output_dir: str,
    df: pd.DataFrame,
    spc_results: list[dict[str, Any]],
    baseline_results: list[dict[str, Any]],
    beautification_result: dict[str, Any],
    multi_beautification_result: Optional[MultiIndicatorResult] = None
) -> dict[str, str]:
    """生成可视化图表

    Args:
        output_dir: 输出目录
        df: 原始 DataFrame
        spc_results: SPC 分析结果列表
        baseline_results: 基线预测结果列表
        beautification_result: 美化检测结果
        multi_beautification_result: 多指标美化检测结果

    Returns:
        保存的文件路径字典
    """
    saved_figures = {}

    # 获取第一个指标的结果用于图表生成
    if spc_results and beautification_result:
        first_spc = spc_results[0]
        indicator = first_spc.get("indicator")
        department = first_spc.get("department")

        try:
            saved_figures = save_report_figures(
                output_dir=output_dir,
                spc_result=first_spc,
                baseline_result=baseline_results[0] if baseline_results else None,
                beautification_result=beautification_result,
                multi_beautification_result=multi_beautification_result,
                df=df,
                indicator=indicator,
                department=department if department != "全院" else None
            )
        except Exception as e:
            saved_figures["error"] = str(e)

    return saved_figures


def generate_report_content(
    beautification_result: dict[str, Any],
    data_info: dict[str, Any],
    api_key: Optional[str] = None,
    output_format: str = "markdown",
    include_hospital_summary: bool = True
) -> dict[str, str]:
    """生成报告内容

    Args:
        beautification_result: 美化检测结果
        data_info: 数据信息
        api_key: OpenAI API key
        output_format: 输出格式
        include_hospital_summary: 是否包含医院级综合摘要

    Returns:
        报告内容字典
    """
    reports = {}

    # 计算科室和指标类型汇总（仅多指标检测时）
    dept_agg = None
    indicator_agg = None
    if include_hospital_summary and "details" in beautification_result:
        dept_agg = aggregate_by_department(beautification_result)
        indicator_agg = aggregate_by_indicator_type(beautification_result)

    # 生成医院级综合摘要
    if include_hospital_summary and "overall_score" in beautification_result:
        hospital_summary = generate_hospital_summary(
            beautification_result,
            dept_agg,
            indicator_agg
        )
        reports["hospital_summary"] = hospital_summary

    # 生成完整报告（包含 LLM 叙述和模板）
    full_reports = generate_full_report(beautification_result, api_key)

    # 根据格式选择报告
    if output_format == "markdown" or output_format == "all":
        markdown_content = full_reports.get("narrative", full_reports.get("template", ""))
        # 在 markdown 开头插入医院摘要
        if include_hospital_summary and "overall_score" in beautification_result:
            markdown_content = reports.get("hospital_summary", "") + "\n\n---\n\n" + markdown_content
        reports["markdown"] = markdown_content

    if output_format == "html" or output_format == "all":
        # 生成 HTML 格式
        md_content = full_reports.get("narrative", full_reports.get("template", ""))
        # 在 HTML 中插入医院摘要
        if include_hospital_summary and "overall_score" in beautification_result:
            summary_html = reports.get("hospital_summary", "").replace("\n", "<br>")
            md_content = summary_html + "<hr><br>" + md_content
        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>评审前数据美化检测报告</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
               max-width: 900px; margin: 0 auto; padding: 20px; line-height: 1.6; }}
        pre {{ white-space: pre-wrap; word-wrap: break-word; background: #f5f5f5; padding: 15px;
               border-radius: 5px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .highlight {{ background-color: #fff3cd; padding: 10px; border-radius: 5px; }}
        .footer {{ margin-top: 40px; padding-top: 20px; border-top: 1px solid #ccc;
                   font-size: 12px; color: #666; }}
    </style>
</head>
<body>
<pre>{md_content}</pre>
<div class="footer">
    <p>报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <p>评审前数据美化检测器 v{__version__}</p>
</div>
</body>
</html>"""
        reports["html"] = html_content

    if output_format == "json" or output_format == "all":
        # 在 JSON 结果中包含汇总信息
        result_with_agg = dict(beautification_result)
        if dept_agg:
            result_with_agg["department_aggregation"] = dept_agg
        if indicator_agg:
            result_with_agg["indicator_aggregation"] = indicator_agg
        # 转换 numpy 类型后再序列化
        reports["json"] = json.dumps(_convert_numpy_types(result_with_agg), ensure_ascii=False, indent=2)

    return reports


def export_markdown(
    output_dir: str,
    report_content: str,
    file_name: str = "detection_report.md"
) -> str:
    """导出 Markdown 格式报告

    Args:
        output_dir: 输出目录
        report_content: Markdown 报告内容
        file_name: 文件名（默认: detection_report.md）

    Returns:
        保存的文件路径
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / file_name
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    return str(file_path)


def export_html(
    output_dir: str,
    report_content: str,
    file_name: str = "detection_report.html",
    embedded_figures: Optional[dict[str, str]] = None
) -> str:
    """导出 HTML 格式报告

    Args:
        output_dir: 输出目录
        report_content: Markdown 报告内容（将转换为 HTML）
        file_name: 文件名（默认: detection_report.html）
        embedded_figures: 嵌入式图表路径字典（可选）

    Returns:
        保存的文件路径
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 将 Markdown 内容转换为 HTML
    # 简单的 Markdown 到 HTML 转换
    html_body = _markdown_to_html(report_content)

    # 如果有嵌入式图表，在 HTML 开头添加图片
    figures_html = ""
    if embedded_figures:
        figures_html = '<div class="figures">\n'
        for fig_name, fig_path in embedded_figures.items():
            if Path(fig_path).exists():
                figures_html += f'<img src="{fig_path}" alt="{fig_name}" style="max-width:100%; margin:10px 0;">\n'
        figures_html += '</div>\n<hr>\n'

    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>评审前数据美化检测报告</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            line-height: 1.6;
        }}
        pre {{
            white-space: pre-wrap;
            word-wrap: break-word;
            background: #f5f5f5;
            padding: 15px;
            border-radius: 5px;
        }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 10px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 8px;
            text-align: left;
        }}
        th {{
            background-color: #f2f2f2;
        }}
        h1 {{
            color: #333;
            border-bottom: 2px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
        }}
        .highlight {{
            background-color: #fff3cd;
            padding: 10px;
            border-radius: 5px;
        }}
        .risk-high {{
            color: #d32f2f;
            font-weight: bold;
        }}
        .risk-medium {{
            color: #f57c00;
            font-weight: bold;
        }}
        .risk-low {{
            color: #388e3c;
        }}
        .figures {{
            text-align: center;
            margin: 20px 0;
        }}
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #ccc;
            font-size: 12px;
            color: #666;
        }}
    </style>
</head>
<body>
{figures_html}
<div class="content">
{html_body}
</div>
<div class="footer">
    <p>报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <p>评审前数据美化检测器 v{__version__}</p>
</div>
</body>
</html>"""

    file_path = output_path / file_name
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return str(file_path)


def _markdown_to_html(markdown_text: str) -> str:
    """简单的 Markdown 到 HTML 转换

    Args:
        markdown_text: Markdown 格式文本

    Returns:
        HTML 格式文本
    """
    import re

    html = markdown_text

    # 转义 HTML 特殊字符（先处理代码块）
    code_blocks = []
    def replace_code(match):
        code_blocks.append(match.group(0))
        return f"__CODE_BLOCK_{len(code_blocks)-1}__"
    html = re.sub(r'```[\s\S]*?```', replace_code, html)

    # 转义 HTML 特殊字符
    html = html.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

    # 还原代码块
    for i, block in enumerate(code_blocks):
        html = html.replace(f"__CODE_BLOCK_{i}__", block)

    # 标题
    html = re.sub(r'^### (.+)$', r'<h3>\1</h3>', html, flags=re.MULTILINE)
    html = re.sub(r'^## (.+)$', r'<h2>\1</h2>', html, flags=re.MULTILINE)
    html = re.sub(r'^# (.+)$', r'<h1>\1</h1>', html, flags=re.MULTILINE)

    # 粗体和斜体
    html = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html)
    html = re.sub(r'\*(.+?)\*', r'<em>\1</em>', html)

    # 表格（简单处理）
    lines = html.split('\n')
    in_table = False
    new_lines = []
    for line in lines:
        if line.strip().startswith('|') and line.strip().endswith('|'):
            if not in_table:
                in_table = True
                new_lines.append('<table>')
            # 解析表格行
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            if all(c.replace('-', '').replace(':', '') == '' for c in cells):
                continue  # 跳过分隔行
            tag = 'th' if in_table and not line.strip().startswith('|---') else 'td'
            new_lines.append('<tr>' + ''.join(f'<{tag}>{c}</{tag}>' for c in cells) + '</tr>')
        else:
            if in_table:
                in_table = False
                new_lines.append('</table>')
            new_lines.append(line)

    if in_table:
        new_lines.append('</table>')
    html = '\n'.join(new_lines)

    # 列表
    html = re.sub(r'^- (.+)$', r'<li>\1</li>', html, flags=re.MULTILINE)
    html = re.sub(r'^(\d+)\. (.+)$', r'<li>\2</li>', html, flags=re.MULTILINE)

    # 段落
    html = re.sub(r'\n\n+', '</p><p>', html)
    html = '<p>' + html + '</p>'

    # 清理空段落
    html = html.replace('<p></p>', '').replace('<p><br>', '<p>')

    return html


def export_json(
    output_dir: str,
    beautification_result: dict[str, Any],
    spc_results: list[dict[str, Any]],
    baseline_results: list[dict[str, Any]],
    data_info: dict[str, Any],
    figure_paths: dict[str, str],
    dept_aggregation: Optional[dict[str, dict[str, Any]]] = None,
    indicator_aggregation: Optional[dict[str, dict[str, Any]]] = None,
    file_name: str = "analysis_result.json"
) -> str:
    """导出结构化 JSON 结果

    Args:
        output_dir: 输出目录
        beautification_result: 美化检测结果
        spc_results: SPC 分析结果列表
        baseline_results: 基线预测结果列表
        data_info: 数据信息
        figure_paths: 图表文件路径
        dept_aggregation: 科室汇总结果（可选）
        indicator_aggregation: 指标类型汇总结果（可选）
        file_name: 文件名（默认: analysis_result.json）

    Returns:
        保存的文件路径
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 构建完整结果（转换 numpy 类型）
    full_result = {
        "metadata": {
            "version": __version__,
            "generated_at": datetime.now().isoformat(),
            "data_info": _convert_numpy_types(data_info)
        },
        "beautification_result": _convert_numpy_types(beautification_result),
        "spc_results": _convert_numpy_types(spc_results),
        "baseline_results": _convert_numpy_types(baseline_results),
        "figure_paths": figure_paths
    }

    # 添加汇总数据（如果提供）
    if dept_aggregation:
        full_result["department_aggregation"] = dept_aggregation
    if indicator_aggregation:
        full_result["indicator_aggregation"] = indicator_aggregation

    file_path = output_path / file_name
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(full_result, f, ensure_ascii=False, indent=2)

    return str(file_path)


def _convert_numpy_types(obj: Any) -> Any:
    """将 numpy 类型转换为 Python 原生类型，以便 JSON 序列化

    Args:
        obj: 待转换的对象

    Returns:
        转换后的对象
    """
    if isinstance(obj, dict):
        return {k: _convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Series):
        return obj.tolist()
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict()
    else:
        return obj


def save_results(
    output_dir: str,
    beautification_result: dict[str, Any],
    spc_results: list[dict[str, Any]],
    baseline_results: list[dict[str, Any]],
    data_info: dict[str, Any],
    figure_paths: dict[str, str],
    report_contents: dict[str, str],
    dept_aggregation: Optional[dict[str, dict[str, Any]]] = None,
    indicator_aggregation: Optional[dict[str, dict[str, Any]]] = None
) -> dict[str, str]:
    """保存所有分析结果

    Args:
        output_dir: 输出目录
        beautification_result: 美化检测结果
        spc_results: SPC 分析结果列表
        baseline_results: 基线预测结果列表
        data_info: 数据信息
        figure_paths: 图表文件路径
        report_contents: 报告内容（包含 markdown/html/json 键）
        dept_aggregation: 科室汇总结果（可选）
        indicator_aggregation: 指标类型汇总结果（可选）

    Returns:
        保存的文件路径字典
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    saved_files = {}

    # 1. 使用 export_json() 导出结构化 JSON 结果
    json_path = export_json(
        output_dir=output_dir,
        beautification_result=beautification_result,
        spc_results=spc_results,
        baseline_results=baseline_results,
        data_info=data_info,
        figure_paths=figure_paths,
        dept_aggregation=dept_aggregation,
        indicator_aggregation=indicator_aggregation
    )
    saved_files["json"] = json_path

    # 2. 使用 export_markdown() 导出 Markdown 报告
    markdown_content = report_contents.get("markdown", "")
    if markdown_content:
        md_path = export_markdown(output_dir, markdown_content)
        saved_files["markdown"] = md_path

    # 3. 使用 export_html() 导出 HTML 报告
    html_content = report_contents.get("html", "")
    if html_content:
        html_path = export_html(
            output_dir,
            report_contents.get("markdown", ""),  # 使用 markdown 内容转换
            embedded_figures=figure_paths
        )
        saved_files["html"] = html_path

    # 4. 保存风险摘要 JSON
    summary = {
        "overall_score": beautification_result.get("overall_score", beautification_result.get("beautification_score", 0)),
        "risk_level": beautification_result.get("risk_level", "unknown"),
        "suspected_count": len(beautification_result.get("suspected_indicators", [])),
        "generated_at": datetime.now().isoformat()
    }
    summary_path = output_path / "risk_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    saved_files["summary"] = str(summary_path)

    return saved_files


def aggregate_by_department(
    beautification_result: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """按科室汇总美化得分

    Args:
        beautification_result: 美化检测结果（多指标结果）

    Returns:
        科室汇总字典，格式：{
            "科室名": {
                "avg_score": 平均美化得分,
                "suspected_count": 疑似美化指标数,
                "total_count": 指标总数,
                "suspected_indicators": [疑似美化指标列表],
                "risk_level": 风险等级
            }
        }
    """
    if "details" not in beautification_result:
        return {}

    details = beautification_result.get("details", [])
    if not details:
        return {}

    # 按科室分组
    dept_data: dict[str, list[dict[str, Any]]] = {}
    for item in details:
        dept = item.get("department", "全院")
        if dept not in dept_data:
            dept_data[dept] = []
        dept_data[dept].append(item)

    # 计算每个科室的汇总
    result = {}
    for dept, items in dept_data.items():
        scores = [item.get("beautification_score", 0) for item in items]
        avg_score = sum(scores) / len(scores) if scores else 0.0

        suspected = [item.get("indicator") for item in items if item.get("is_suspected", False)]

        # 风险等级
        if avg_score >= 60:
            risk_level = "high"
        elif avg_score >= 40:
            risk_level = "medium"
        else:
            risk_level = "low"

        result[dept] = {
            "avg_score": round(avg_score, 2),
            "suspected_count": len(suspected),
            "total_count": len(items),
            "suspected_indicators": suspected,
            "risk_level": risk_level
        }

    return result


def aggregate_by_indicator_type(
    beautification_result: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """按指标类型分组汇总

    将指标按名称分类（如"平均住院日"、"感染率"等），
    统计每类指标的美化情况。

    Args:
        beautification_result: 美化检测结果（多指标结果）

    Returns:
        指标类型汇总字典，格式：{
            "指标名": {
                "avg_score": 平均美化得分,
                "suspected_count": 疑似美化数,
                "total_count": 总数,
                "departments": [涉及科室列表],
                "risk_level": 风险等级
            }
        }
    """
    if "details" not in beautification_result:
        return {}

    details = beautification_result.get("details", [])
    if not details:
        return {}

    # 按指标名分组
    indicator_data: dict[str, list[dict[str, Any]]] = {}
    for item in details:
        indicator = item.get("indicator", "未知")
        if indicator not in indicator_data:
            indicator_data[indicator] = []
        indicator_data[indicator].append(item)

    # 计算每个指标的汇总
    result = {}
    for indicator, items in indicator_data.items():
        scores = [item.get("beautification_score", 0) for item in items]
        avg_score = sum(scores) / len(scores) if scores else 0.0

        suspected = [item.get("department") for item in items if item.get("is_suspected", False)]
        departments = list({item.get("department", "全院") for item in items})

        # 风险等级
        if avg_score >= 60:
            risk_level = "high"
        elif avg_score >= 40:
            risk_level = "medium"
        else:
            risk_level = "low"

        result[indicator] = {
            "avg_score": round(avg_score, 2),
            "suspected_count": len(suspected),
            "total_count": len(items),
            "departments": departments,
            "suspected_departments": suspected,
            "risk_level": risk_level
        }

    return result


def run_full_analysis(
    input_file: str,
    output_dir: str,
    indicator: Optional[str] = None,
    method: str = DEFAULT_METHOD,
    api_key: Optional[str] = None,
    output_format: str = "markdown"
) -> dict[str, Any]:
    """运行完整的评审前美化检测分析

    整合所有模块，实现端到端的分析流程：
    1. 数据加载与预处理
    2. SPC 控制图分析
    3. 时间序列基线预测
    4. 检前美化模式识别
    5. 可视化报告生成
    6. LLM 叙述性报告生成

    Args:
        input_file: 输入 CSV/Excel 文件路径
        output_dir: 输出目录路径
        indicator: 指定分析指标（可选，不指定则分析所有指标）
        method: 分析方法（spc 或 itsa）
        api_key: OpenAI API 密钥（可选）
        output_format: 报告格式（markdown/html/json/all）

    Returns:
        分析结果字典，包含：
        - risk_level: 风险等级
        - beautification_score: 美化得分
        - beautification_result: 美化检测详细结果
        - saved_files: 保存的文件路径

    Raises:
        FileNotFoundError: 输入文件不存在
        DataValidationError: 数据校验失败
        ValueError: 参数无效
    """
    # 验证方法参数
    if method not in SUPPORTED_METHODS:
        method = DEFAULT_METHOD

    # 1. 加载并准备数据
    df, data_info = load_and_prepare_data(input_file, indicator)

    # 2. 获取要分析的指标列表
    indicators_to_analyze = [indicator] if indicator else data_info["indicators"]
    departments_to_analyze = data_info.get("departments", [None])

    spc_results = []
    baseline_results = []

    # 3. 对每个指标进行 SPC 和基线分析
    for ind in indicators_to_analyze:
        for dept in departments_to_analyze:
            # SPC 分析
            spc_result = run_spc_analysis_for_data(df, ind, dept)
            spc_results.append(spc_result)

            # 基线预测
            baseline_result = run_baseline_prediction_for_data(df, ind, dept, method=method)
            baseline_results.append(baseline_result)

    # 4. 美化检测
    if indicator:
        # 单指标检测
        beautification_result = run_beautification_detection_for_data(
            df, indicator, beautification_threshold=50.0
        )
    else:
        # 多指标批量检测
        beautification_result = run_beautification_detection_for_data(
            df, beautification_threshold=50.0
        )

    # 5. 生成多指标结果对象（用于可视化）
    multi_beautification_result = None
    if not indicator and "details" in beautification_result:
        # 构建 MultiIndicatorResult 对象用于热力图绘制
        try:
            details_list = beautification_result.get("details", [])
            if details_list:
                multi_beautification_result = MultiIndicatorResult(
                    overall_score=beautification_result.get("overall_score", 0),
                    suspected_indicators=beautification_result.get("suspected_indicators", []),
                    clean_indicators=beautification_result.get("clean_indicators", []),
                    department_scores=beautification_result.get("department_scores", {}),
                    risk_level=beautification_result.get("risk_level", "low"),
                    details=[]
                )
        except Exception:
            pass

    # 6. 计算汇总数据（用于报告和 JSON 输出）
    dept_agg = None
    indicator_agg = None
    if not indicator and "details" in beautification_result:
        dept_agg = aggregate_by_department(beautification_result)
        indicator_agg = aggregate_by_indicator_type(beautification_result)

    # 7. 生成可视化图表
    figure_paths = generate_visualizations(
        output_dir=output_dir,
        df=df,
        spc_results=spc_results,
        baseline_results=baseline_results,
        beautification_result=beautification_result,
        multi_beautification_result=multi_beautification_result
    )

    # 8. 生成报告内容
    report_contents = generate_report_content(
        beautification_result=beautification_result,
        data_info=data_info,
        api_key=api_key,
        output_format=output_format,
        include_hospital_summary=True
    )

    # 9. 保存所有结果
    saved_files = save_results(
        output_dir=output_dir,
        beautification_result=beautification_result,
        spc_results=spc_results,
        baseline_results=baseline_results,
        data_info=data_info,
        figure_paths=figure_paths,
        report_contents=report_contents,
        dept_aggregation=dept_agg,
        indicator_aggregation=indicator_agg
    )

    # 9. 构建返回结果
    result = {
        "risk_level": beautification_result.get("risk_level", "unknown"),
        "beautification_score": beautification_result.get("overall_score",
                    beautification_result.get("beautification_score", 0)),
        "beautification_result": beautification_result,
        "data_info": data_info,
        "saved_files": saved_files,
        "figure_paths": figure_paths,
        "report_paths": {k: v for k, v in saved_files.items() if k in ["markdown", "html"]}
    }

    return result


def generate_batch_summary(
    batch_results: list[dict[str, Any]]
) -> str:
    """生成批量分析汇总报告

    Args:
        batch_results: 批量分析结果列表

    Returns:
        汇总报告文本
    """
    if not batch_results:
        return "批量分析结果为空"

    total_files = len(batch_results)
    overall_scores = [r.get("beautification_score", 0) for r in batch_results]
    avg_score = sum(overall_scores) / len(overall_scores) if overall_scores else 0

    risk_counts = {"high": 0, "medium": 0, "low": 0, "unknown": 0}
    for r in batch_results:
        level = r.get("risk_level", "unknown")
        if level in risk_counts:
            risk_counts[level] += 1
        else:
            risk_counts["unknown"] += 1

    suspected_count = sum(1 for r in batch_results if r.get("beautification_score", 0) >= 50)

    # 各文件详情
    file_details = []
    for r in batch_results:
        file_name = r.get("data_info", {}).get("file_path", "未知文件")
        file_name = Path(file_name).name if file_name else "未知文件"
        score = r.get("beautification_score", 0)
        level = r.get("risk_level", "unknown")
        file_details.append(f"- {file_name}: 得分 {score:.1f} (风险: {level})")

    summary = f"""# 批量分析汇总报告

## 统计摘要

| 指标 | 数值 |
|------|------|
| 分析文件数 | {total_files} |
| 平均美化得分 | {avg_score:.1f} |
| 疑似美化文件 | {suspected_count} |
| 高风险文件 | {risk_counts['high']} |
| 中风险文件 | {risk_counts['medium']} |
| 低风险文件 | {risk_counts['low']} |

## 风险等级分布

- 高风险: {risk_counts['high']} 个文件 ({risk_counts['high']/total_files*100:.1f}%)
- 中风险: {risk_counts['medium']} 个文件 ({risk_counts['medium']/total_files*100:.1f}%)
- 低风险: {risk_counts['low']} 个文件 ({risk_counts['low']/total_files*100:.1f}%)

## 各文件分析结果

{chr(10).join(file_details)}

---
报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    return summary


def batch_analyze(
    input_dir: str,
    output_dir: str,
    method: str = DEFAULT_METHOD,
    api_key: Optional[str] = None,
    output_format: str = "markdown"
) -> list[dict[str, Any]]:
    """批量分析目录下所有 CSV 文件

    扫描指定目录下的所有 CSV 文件，对每个文件进行完整的美化检测分析，
    生成各文件的独立报告和总览报告。

    Args:
        input_dir: 输入目录路径
        output_dir: 输出目录路径
        method: 分析方法（spc 或 itsa）
        api_key: OpenAI API 密钥（可选）
        output_format: 报告格式（markdown/html/json/all）

    Returns:
        批量分析结果列表
    """
    input_path = Path(input_dir)

    # 获取目录下所有 CSV 文件
    csv_files = list(input_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"在目录 {input_dir} 中未找到 CSV 文件")

    batch_results = []
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 对每个文件进行分析
    for csv_file in csv_files:
        click.echo(f"正在分析: {csv_file.name}")

        try:
            # 为每个文件创建独立输出目录
            file_output_dir = output_path / csv_file.stem
            file_output_dir.mkdir(parents=True, exist_ok=True)

            # 运行完整分析
            result = run_full_analysis(
                input_file=str(csv_file),
                output_dir=str(file_output_dir),
                indicator=None,  # 分析所有指标
                method=method,
                api_key=api_key,
                output_format=output_format
            )

            # 提取关键信息用于汇总
            batch_results.append({
                "file_name": csv_file.name,
                "file_path": str(csv_file),
                "output_dir": str(file_output_dir),
                "beautification_score": result.get("beautification_score", 0),
                "risk_level": result.get("risk_level", "unknown"),
                "data_info": result.get("data_info", {}),
                "beautification_result": result.get("beautification_result", {}),
                "saved_files": result.get("saved_files", {}),
                "figure_paths": result.get("figure_paths", {})
            })

        except Exception as e:
            click.echo(f"分析文件 {csv_file.name} 时出错: {e}", err=True)
            # 添加错误结果
            batch_results.append({
                "file_name": csv_file.name,
                "file_path": str(csv_file),
                "output_dir": None,
                "beautification_score": 0,
                "risk_level": "unknown",
                "error": str(e)
            })

    # 生成批量分析总览图
    if batch_results:
        try:
            # 为 batch_summary 准备数据（只包含成功的结果）
            valid_results = [r for r in batch_results if "error" not in r]
            if valid_results:
                # 构建 department_scores 字典
                for r in valid_results:
                    dept_scores = {}
                    beaut_result = r.get("beautification_result", {})
                    if "department_scores" in beaut_result:
                        dept_scores = beaut_result.get("department_scores", {})
                    elif "details" in beaut_result:
                        # 从 details 构建科室得分
                        for detail in beaut_result.get("details", []):
                            dept = detail.get("department", "全院")
                            score = detail.get("beautification_score", 0)
                            if dept not in dept_scores:
                                dept_scores[dept] = score
                    r["department_scores"] = dept_scores

                # 生成总览图
                batch_fig_path = output_path / "batch_summary.png"
                plot_batch_summary(
                    batch_results=valid_results,
                    save_path=str(batch_fig_path)
                )
        except Exception as e:
            click.echo(f"生成批量总览图时出错: {e}", err=True)

    # 保存批量分析汇总结果
    batch_summary_path = output_path / "batch_summary.json"
    batch_summary_data = {
        "generated_at": datetime.now().isoformat(),
        "total_files": len(batch_results),
        "successful_files": sum(1 for r in batch_results if "error" not in r),
        "failed_files": sum(1 for r in batch_results if "error" in r),
        "results": [
            {
                "file_name": r.get("file_name"),
                "file_path": r.get("file_path"),
                "output_dir": r.get("output_dir"),
                "beautification_score": r.get("beautification_score", 0),
                "risk_level": r.get("risk_level", "unknown"),
                "error": r.get("error")
            }
            for r in batch_results
        ]
    }
    with open(batch_summary_path, "w", encoding="utf-8") as f:
        json.dump(batch_summary_data, f, ensure_ascii=False, indent=2)

    # 保存批量分析汇总报告
    summary_content = generate_batch_summary(batch_results)
    summary_path = output_path / "batch_summary.md"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_content)

    return batch_results
