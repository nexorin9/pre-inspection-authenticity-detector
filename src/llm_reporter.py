"""LLM 报告生成模块

使用 LLM 将统计结果转换为可读性高的叙述性报告，
解释美化模式和对评审的潜在风险。
"""
import os
import time
from datetime import datetime
from typing import Any, Optional

from openai import OpenAI

from src.config import BEAUTIFICATION_SCORE_THRESHOLDS, __version__


def check_api_key() -> Optional[str]:
    """检查 .env 中是否有有效的 OpenAI API key

    Returns:
        API key 字符串，如果不存在则返回 None
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key and api_key != "your_api_key_here" and len(api_key) > 10:
        return api_key
    return None


def build_prompt(
    detection_result: dict[str, Any],
    include_details: bool = True
) -> str:
    """根据检测结果构建 LLM prompt 模板

    Args:
        detection_result: 美化检测结果（来自 beautification_detector）
        include_details: 是否包含详细指标数据

    Returns:
        格式化后的 prompt 字符串
    """
    # 提取关键信息
    if "overall_score" in detection_result:
        # 多指标检测结果
        overall_score = detection_result.get("overall_score", 0)
        risk_level = detection_result.get("risk_level", "unknown")
        suspected = detection_result.get("suspected_indicators", [])
        clean = detection_result.get("clean_indicators", [])
        dept_scores = detection_result.get("department_scores", {})
        details = detection_result.get("details", [])

        prompt = f"""# 评审前数据美化检测报告

## 概述

医院质控指标美化检测分析已完成。综合美化得分为 **{overall_score:.1f}/100**，风险等级为 **{risk_level}**。

## 疑似美化指标

{f'检测到 {len(suspected)} 个疑似美化指标：' if suspected else '未检测到疑似美化指标。'}

"""
        for indicator in suspected[:10]:  # 最多显示10个
            prompt += f"- {indicator}\n"

        prompt += "\n## 正常指标\n\n"
        if clean:
            for indicator in clean[:10]:
                prompt += f"- {indicator}\n"
        else:
            prompt += "所有指标均未发现明显美化模式。\n"

        if dept_scores:
            prompt += "\n## 科室美化得分\n\n"
            prompt += "| 科室 | 美化得分 |\n|------|----------|\n"
            for dept, score in sorted(dept_scores.items(), key=lambda x: x[1], reverse=True):
                prompt += f"| {dept} | {score:.1f} |\n"

        if include_details and details:
            prompt += "\n## 详细指标分析\n\n"
            for detail in details[:15]:  # 最多显示15个
                indicator = detail.get("indicator", "未知")
                dept = detail.get("department", "全院")
                score = detail.get("beautification_score", 0)
                btype = detail.get("beautification_type", "none")
                desc = detail.get("description", "")

                prompt += f"\n### {indicator}（{dept}）\n"
                prompt += f"- 美化得分: {score:.1f}/100\n"
                prompt += f"- 美化类型: {btype}\n"
                if desc:
                    prompt += f"- {desc}\n"

    else:
        # 单指标检测结果
        indicator = detection_result.get("indicator", "未知")
        dept = detection_result.get("department", "全院")
        score = detection_result.get("beautification_score", 0)
        btype = detection_result.get("beautification_type", "none")
        is_suspected = detection_result.get("is_suspected", False)
        trend_score = detection_result.get("trend_score", 0)
        threshold_score = detection_result.get("threshold_score", 0)
        spc_score = detection_result.get("spc_deviation_score", 0)
        consecutive_weeks = detection_result.get("consecutive_improving_weeks", 0)
        improvement = detection_result.get("improvement_magnitude", 0)
        window = detection_result.get("inspection_window")
        desc = detection_result.get("description", "")

        window_info = ""
        if window:
            start = window.get("start_date", "未知")
            end = window.get("end_date", "未知")
            confidence = window.get("confidence", 0)
            duration = window.get("duration_weeks", 0)
            window_info = f"疑似评审窗口：{start} 至 {end}，持续{duration}周，置信度 {confidence:.1%}。"

        prompt = f"""# 评审前数据美化检测报告

## 单指标分析：{indicator}（{dept}）

### 检测结论

**疑似美化：{'是' if is_suspected else '否'}**

### 美化评分

- 综合美化得分: **{score:.1f}/100**
- 美化类型: **{btype}**
- 趋势异常得分: {trend_score:.1f}/100
- 阈值异常得分: {threshold_score:.1f}/100
- SPC 偏离得分: {spc_score:.1f}/100

### 改善情况

- 连续变好周数: {consecutive_weeks} 周
- 改善幅度: {improvement:.1f}%

{window_info}

### 详细描述

{desc if desc else '无'}

"""

    # 添加分析建议
    prompt += """

## 建议

"""
    if overall_score if "overall_score" in detection_result else score >= 60:
        prompt += """根据检测结果，该指标/医院存在较高的美化嫌疑。建议：

1. **进一步核查数据来源**：确认数据录入的准确性和完整性
2. **关注评审准备期**：重点检查评审前 4-8 周的数据波动情况
3. **横向对比分析**：与其他同级医院同期数据进行对比
4. **准备合理解释**：如数据异常真实，需准备充分的业务说明

**注意**：本报告基于统计异常检测，结果仅供参考，实际情况需人工核实。
"""
    elif overall_score if "overall_score" in detection_result else score >= 40:
        prompt += """根据检测结果，该指标/医院存在一定的美化嫌疑。建议：

1. **持续关注**：在评审前保持数据监控
2. **业务核实**：确认近期是否有真实的业务改进措施
3. **数据质量检查**：确保数据录入流程规范

"""
    else:
        prompt += """根据检测结果，该指标/医院数据表现正常，美化嫌疑较低。建议：

1. **保持现有流程**：继续规范数据管理
2. **定期监测**：定期进行美化检测，及早发现异常

"""

    prompt += f"""
---
本报告由评审前数据美化检测器 v{__version__} 自动生成。
生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

    return prompt


def generate_risk_level(
    detection_result: dict[str, Any]
) -> str:
    """评估整体风险等级

    Args:
        detection_result: 美化检测结果

    Returns:
        风险等级：low / medium / high
    """
    if "overall_score" in detection_result:
        score = detection_result.get("overall_score", 0)
    else:
        score = detection_result.get("beautification_score", 0)

    if score >= BEAUTIFICATION_SCORE_THRESHOLDS["high"]:
        return "high"
    elif score >= BEAUTIFICATION_SCORE_THRESHOLDS["medium"]:
        return "medium"
    else:
        return "low"


def generate_department_summary(
    detection_result: dict[str, Any],
    department: str
) -> str:
    """为指定科室生成独立摘要

    Args:
        detection_result: 美化检测结果
        department: 科室名称

    Returns:
        科室摘要字符串
    """
    # 如果是多指标结果，筛选出该科室的数据
    if "overall_score" in detection_result:
        details = detection_result.get("details", [])
        dept_details = [d for d in details if d.get("department") == department]

        if not dept_details:
            return f"未找到科室 {department} 的数据。"

        dept_scores = [d.get("beautification_score", 0) for d in dept_details]
        avg_score = sum(dept_scores) / len(dept_scores) if dept_scores else 0

        suspected = [d.get("indicator") for d in dept_details if d.get("is_suspected")]
        clean = [d.get("indicator") for d in dept_details if not d.get("is_suspected")]

        summary = f"# {department} 美化检测摘要\n\n"
        summary += f"## 综合评分\n\n平均美化得分：{avg_score:.1f}/100\n\n"

        if suspected:
            summary += f"## 疑似美化指标（{len(suspected)}个）\n\n"
            for ind in suspected:
                summary += f"- {ind}\n"
            summary += "\n"

        if clean:
            summary += f"## 正常指标（{len(clean)}个）\n\n"
            for ind in clean:
                summary += f"- {ind}\n"

        return summary

    else:
        # 单指标结果，直接使用
        dept = detection_result.get("department", "")
        if dept != department:
            return f"指定科室 {department} 与结果中的科室 {dept} 不匹配。"

        indicator = detection_result.get("indicator", "未知")
        score = detection_result.get("beautification_score", 0)
        btype = detection_result.get("beautification_type", "none")
        is_suspected = detection_result.get("is_suspected", False)

        summary = f"# {department} - {indicator} 美化检测摘要\n\n"
        summary += f"- 美化得分: {score:.1f}/100\n"
        summary += f"- 美化类型: {btype}\n"
        summary += f"- 疑似美化: {'是' if is_suspected else '否'}\n"

        return summary


def generate_template_report(
    detection_result: dict[str, Any]
) -> str:
    """生成模板报告（当无法调用 LLM 时使用）

    Args:
        detection_result: 美化检测结果

    Returns:
        模板报告字符串
    """
    report = "# 评审前数据美化检测报告\n\n"
    report += f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    report += "---\n\n"

    if "overall_score" in detection_result:
        # 多指标结果
        overall_score = detection_result.get("overall_score", 0)
        risk_level = detection_result.get("risk_level", "unknown")
        suspected = detection_result.get("suspected_indicators", [])
        clean = detection_result.get("clean_indicators", [])
        dept_scores = detection_result.get("department_scores", {})

        report += "## 概述\n\n"
        report += f"- 综合美化得分：{overall_score:.1f}/100\n"
        report += f"- 风险等级：{risk_level}\n"
        report += f"- 疑似美化指标数：{len(suspected)}\n"
        report += f"- 正常指标数：{len(clean)}\n\n"

        if suspected:
            report += "## 疑似美化指标\n\n"
            for indicator in suspected:
                report += f"- {indicator}\n"
            report += "\n"

        if dept_scores:
            report += "## 科室美化得分\n\n"
            report += "| 科室 | 得分 |\n|------|------|\n"
            for dept, score in sorted(dept_scores.items(), key=lambda x: x[1], reverse=True):
                report += f"| {dept} | {score:.1f} |\n"
            report += "\n"

        report += "---\n\n"
        report += "**提示**：此为模板报告。要生成更详细的叙述性报告，请配置有效的 OPENAI_API_KEY。\n"

    else:
        # 单指标结果
        indicator = detection_result.get("indicator", "未知")
        dept = detection_result.get("department", "全院")
        score = detection_result.get("beautification_score", 0)
        btype = detection_result.get("beautification_type", "none")
        is_suspected = detection_result.get("is_suspected", False)
        trend_score = detection_result.get("trend_score", 0)
        threshold_score = detection_result.get("threshold_score", 0)
        spc_score = detection_result.get("spc_deviation_score", 0)
        consecutive_weeks = detection_result.get("consecutive_improving_weeks", 0)
        improvement = detection_result.get("improvement_magnitude", 0)
        window = detection_result.get("inspection_window")
        desc = detection_result.get("description", "")

        report += f"## 指标：{indicator}\n\n"
        report += f"- 科室：{dept}\n"
        report += f"- 美化得分：{score:.1f}/100\n"
        report += f"- 美化类型：{btype}\n"
        report += f"- 疑似美化：{'是' if is_suspected else '否'}\n"
        report += f"- 趋势得分：{trend_score:.1f}/100\n"
        report += f"- 阈值得分：{threshold_score:.1f}/100\n"
        report += f"- SPC偏离得分：{spc_score:.1f}/100\n"
        report += f"- 连续变好周数：{consecutive_weeks}\n"
        report += f"- 改善幅度：{improvement:.1f}%\n"

        if window:
            start = window.get("start_date", "未知")
            end = window.get("end_date", "未知")
            duration = window.get("duration_weeks", 0)
            confidence = window.get("confidence", 0)
            report += f"- 疑似窗口：{start} 至 {end}（{duration}周，置信度{confidence:.1%}）\n"

        if desc:
            report += f"\n{desc}\n"

        report += "\n---\n\n"
        report += "**提示**：此为模板报告。要生成更详细的叙述性报告，请配置有效的 OPENAI_API_KEY。\n"

    report += f"\n报告生成器版本：v{__version__}\n"

    return report


def retry_with_backoff(
    func,
    max_retries: int = 3,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0
):
    """API 调用失败时自动重试（指数退避）

    Args:
        func: 要调用的函数
        max_retries: 最大重试次数
        initial_delay: 初始延迟秒数
        backoff_factor: 退避因子

    Returns:
        函数执行结果

    Raises:
        最后一次执行的异常
    """
    last_exception = None
    delay = initial_delay

    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            last_exception = e
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= backoff_factor

    # 所有重试都失败，抛出最后一个异常
    raise last_exception


def call_llm_with_fallback(
    prompt: str,
    api_key: Optional[str] = None,
    model: str = "gpt-4o-mini"
) -> str:
    """调用 LLM API，失败时降级到模板报告

    Args:
        prompt: 发送给 LLM 的 prompt
        api_key: OpenAI API key（如果为 None，从环境变量读取）
        model: 使用的模型

    Returns:
        LLM 生成的报告或模板报告
    """
    if api_key is None:
        api_key = check_api_key()

    if not api_key:
        return None  # 返回 None 表示使用模板

    client = OpenAI(api_key=api_key)

    def call_api():
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一位医院质控数据分析专家，擅长解读统计过程控制（SPC）数据和异常检测结果。
你的任务是根据提供的检测数据，生成清晰、准确、可操作的叙述性报告。
请使用中文输出报告，语言专业但易懂，适合医院管理层阅读。
禁止使用"法庭"、"审判"、"有罪"、"定罪"等不符合国内医院合规沟通习惯的比喻。"""
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            max_tokens=2000
        )
        return response.choices[0].message.content

    try:
        result = retry_with_backoff(call_api, max_retries=3)
        return result
    except Exception as e:
        print(f"LLM API 调用失败: {e}")
        return None


def generate_narrative_report(
    detection_result: dict[str, Any],
    api_key: Optional[str] = None,
    use_llm: bool = True
) -> str:
    """生成叙述性报告

    Args:
        detection_result: 美化检测结果
        api_key: OpenAI API key（可选）
        use_llm: 是否优先使用 LLM（False 则强制使用模板）

    Returns:
        叙述性报告字符串
    """
    # 检查是否使用 LLM
    if use_llm:
        actual_api_key = api_key or check_api_key()
        if actual_api_key:
            prompt = build_prompt(detection_result)
            llm_result = call_llm_with_fallback(prompt, actual_api_key)
            if llm_result:
                return llm_result

    # 降级到模板报告
    return generate_template_report(detection_result)


def generate_full_report(
    detection_result: dict[str, Any],
    api_key: Optional[str] = None
) -> dict[str, str]:
    """生成完整报告（包含多个部分）

    Args:
        detection_result: 美化检测结果
        api_key: OpenAI API key

    Returns:
        包含不同部分的报告字典：
        - narrative: 叙述性报告
        - template: 模板报告
        - summary: 摘要
        - department_summaries: 各科室摘要（如果适用）
    """
    reports = {
        "narrative": generate_narrative_report(detection_result, api_key),
        "template": generate_template_report(detection_result),
        "summary": build_prompt(detection_result, include_details=False)
    }

    # 生成科室摘要
    if "overall_score" in detection_result:
        dept_scores = detection_result.get("department_scores", {})
        if dept_scores:
            reports["department_summaries"] = {}
            for dept in dept_scores.keys():
                reports["department_summaries"][dept] = generate_department_summary(
                    detection_result, dept
                )

    return reports


def generate_hospital_summary(
    beautification_result: dict[str, Any],
    dept_aggregation: Optional[dict[str, dict[str, Any]]] = None,
    indicator_aggregation: Optional[dict[str, dict[str, Any]]] = None
) -> str:
    """生成医院级综合美化评估摘要

    Args:
        beautification_result: 美化检测结果
        dept_aggregation: 科室汇总结果（可选）
        indicator_aggregation: 指标类型汇总结果（可选）

    Returns:
        医院级综合摘要字符串
    """
    overall_score = beautification_result.get("overall_score", 0)
    risk_level = beautification_result.get("risk_level", "unknown")
    suspected = beautification_result.get("suspected_indicators", [])
    clean = beautification_result.get("clean_indicators", [])

    summary = "# 医院级美化检测综合摘要\n\n"

    # 总体评分
    summary += "## 总体评分\n\n"
    summary += f"- 综合美化得分：**{overall_score:.1f}/100**\n"
    summary += f"- 风险等级：**{risk_level.upper()}**\n"
    summary += f"- 疑似美化指标数：{len(suspected)}\n"
    summary += f"- 正常指标数：{len(clean)}\n\n"

    # 风险解读
    if risk_level == "high":
        summary += "### 风险解读\n\n"
        summary += "⚠️ 该医院存在较高的数据美化嫌疑，建议重点关注评审前4-8周的数据异常。\n\n"
    elif risk_level == "medium":
        summary += "### 风险解读\n\n"
        summary += "⚡ 该医院存在一定的美化嫌疑，建议持续关注数据变化。\n\n"
    else:
        summary += "### 风险解读\n\n"
        summary += "✅ 该医院数据表现正常，美化嫌疑较低。\n\n"

    # 科室汇总
    if dept_aggregation:
        summary += "## 科室汇总\n\n"
        summary += "| 科室 | 平均得分 | 疑似数 | 风险等级 |\n"
        summary += "|------|---------|-------|----------|\n"
        for dept, data in sorted(dept_aggregation.items(), key=lambda x: x[1]["avg_score"], reverse=True):
            summary += f"| {dept} | {data['avg_score']:.1f} | {data['suspected_count']}/{data['total_count']} | {data['risk_level']} |\n"
        summary += "\n"

    # 指标类型汇总
    if indicator_aggregation:
        summary += "## 指标类型汇总\n\n"
        summary += "| 指标 | 平均得分 | 疑似数 | 风险等级 |\n"
        summary += "|------|---------|-------|----------|\n"
        for indicator, data in sorted(indicator_aggregation.items(), key=lambda x: x[1]["avg_score"], reverse=True):
            summary += f"| {indicator} | {data['avg_score']:.1f} | {data['suspected_count']}/{data['total_count']} | {data['risk_level']} |\n"
        summary += "\n"

    # 高风险指标列表
    if suspected:
        summary += "## 疑似美化指标清单\n\n"
        for item in suspected[:10]:
            summary += f"- {item}\n"
        if len(suspected) > 10:
            summary += f"- ...及其他 {len(suspected) - 10} 个指标\n"
        summary += "\n"

    # 建议
    summary += "## 建议\n\n"
    if risk_level == "high":
        summary += """1. **重点核查**：建议对疑似美化指标进行重点核查
2. **数据追溯**：追溯评审前4-8周的原始数据
3. **业务核实**：确认数据异常是否有真实业务原因
4. **准备说明**：如数据异常真实，需准备充分的业务说明材料
"""
    elif risk_level == "medium":
        summary += """1. **持续监测**：保持对关键指标的持续监测
2. **关注趋势**：密切关注数据变化趋势
3. **数据质量**：确保数据录入流程规范
"""
    else:
        summary += """1. **保持规范**：继续保持现有规范的数据管理流程
2. **定期检测**：建议定期进行美化检测，及早发现异常
"""

    summary += f"\n---\n报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    summary += f"评审前数据美化检测器 v{__version__}\n"

    return summary


def save_report(
    report_content: str,
    output_path: str,
    format: str = "markdown"
) -> None:
    """保存报告到文件

    Args:
        report_content: 报告内容
        output_path: 输出文件路径
        format: 格式（markdown/html/json）
    """
    from pathlib import Path

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "html":
        # 简单的 HTML 包装
        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>评审前数据美化检测报告</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
               max-width: 900px; margin: 0 auto; padding: 20px; }}
        pre {{ white-space: pre-wrap; word-wrap: break-word; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
    </style>
</head>
<body>
<pre>{report_content}</pre>
</body>
</html>"""
        output_path.write_text(html_content, encoding="utf-8")
    else:
        # Markdown 或 JSON
        output_path.write_text(report_content, encoding="utf-8")
