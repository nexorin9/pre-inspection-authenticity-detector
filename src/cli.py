"""CLI 入口模块 - 命令行参数解析"""
import os
from pathlib import Path

import click
from dotenv import load_dotenv

from src.config import (
    COMMON_INDICATORS,
    DEFAULT_METHOD,
    DEFAULT_OUTPUT_DIR,
    PROJECT_ROOT,
    SUPPORTED_INPUT_EXTENSIONS,
    SUPPORTED_METHODS,
    __version__,
)


def validate_input_file(ctx, param, value):
    """验证输入文件是否存在且格式正确"""
    if value is None:
        return None

    path = Path(value)
    if not path.exists():
        raise click.BadParameter(f"输入文件不存在: {value}")
    if not path.is_file():
        raise click.BadParameter(f"输入路径不是文件: {value}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_INPUT_EXTENSIONS:
        raise click.BadParameter(
            f"不支持的文件格式: {suffix}，支持的格式: {', '.join(SUPPORTED_INPUT_EXTENSIONS)}"
        )
    return str(path.resolve())


def validate_output_dir(ctx, param, value):
    """验证输出目录可写"""
    if value is None:
        return str(DEFAULT_OUTPUT_DIR)

    path = Path(value)
    if path.exists() and not path.is_dir():
        raise click.BadParameter(f"输出路径不是目录: {value}")

    # 尝试创建目录
    path.mkdir(parents=True, exist_ok=True)
    return str(path.resolve())


def validate_method(ctx, param, value):
    """验证分析方法"""
    if value is None:
        return DEFAULT_METHOD

    value = value.lower()
    if value not in SUPPORTED_METHODS:
        raise click.BadParameter(
            f"不支持的分析方法: {value}，支持的方法: {', '.join(SUPPORTED_METHODS)}"
        )
    return value


@click.command()
@click.version_option(version=__version__, prog_name="评审前数据美化检测器")
@click.option(
    "--input", "-i",
    "input_file",
    required=False,
    help="输入CSV/Excel文件路径（批量模式时为目录路径）",
    type=str
)
@click.option(
    "--output", "-o",
    "output_dir",
    default=None,
    callback=validate_output_dir,
    help=f"输出目录（默认: {DEFAULT_OUTPUT_DIR}）",
    type=str
)
@click.option(
    "--indicator", "-n",
    "indicator",
    default=None,
    help="指定分析指标名称（可选，不指定则分析所有指标）",
    type=str
)
@click.option(
    "--method", "-m",
    "method",
    default=None,
    callback=validate_method,
    help=f"分析方法: spc（统计过程控制）或 itsa（中断时间序列），默认: {DEFAULT_METHOD}",
    type=str
)
@click.option(
    "--api-key", "-k",
    "api_key",
    default=None,
    help="OpenAI API密钥（可选，也可通过.env配置）",
    type=str
)
@click.option(
    "--demo", "-d",
    "is_demo",
    is_flag=True,
    default=False,
    help="使用内置示例数据运行演示"
)
@click.option(
    "--list-indicators", "-l",
    "list_indicators",
    is_flag=True,
    default=False,
    help="显示数据中所有可用指标并退出"
)
@click.option(
    "--format", "-f",
    "output_format",
    default="markdown",
    type=click.Choice(["markdown", "html", "json", "all"], case_sensitive=False),
    help="报告输出格式，默认: markdown",
    is_eager=True
)
@click.option(
    "--batch", "-b",
    "is_batch",
    is_flag=True,
    default=False,
    help="批量分析模式：输入目录而非单个文件，目录下所有CSV文件将被分析"
)
def cli(input_file, output_dir, indicator, method, api_key, is_demo, list_indicators, output_format, is_batch):
    """
    评审前数据美化检测器 (Pre-Inspection Data Authenticity Detector)

    用统计过程控制（SPC）+ 时间序列异常检测，自动识别医院质控指标
    在等级评审/飞行检查前的统计异常美化模式。
    """
    # 加载 .env 文件中的环境变量
    load_dotenv()

    # 批量模式和单文件模式互斥
    if is_batch and is_demo:
        click.echo("错误: --batch 和 --demo 不能同时使用", err=True)
        click.echo("使用 --help 查看更多帮助信息", err=True)
        raise click.Abort()

    # 验证输入文件：--demo 或 --list-indicators 或 --batch 可以不需要 --input
    if not input_file and not is_demo and not list_indicators and not is_batch:
        click.echo("错误: 需要提供 --input 参数指定输入文件，或使用 --demo 运行演示，或使用 --batch 批量分析", err=True)
        click.echo("使用 --help 查看更多帮助信息", err=True)
        raise click.Abort()

    # 处理 --batch 模式
    if is_batch:
        if not input_file:
            click.echo("错误: --batch 模式需要指定输入目录（使用 --input）", err=True)
            raise click.Abort()

        input_path = Path(input_file)
        if not input_path.exists():
            click.echo(f"错误: 输入目录不存在: {input_file}", err=True)
            raise click.Abort()
        if not input_path.is_dir():
            click.echo(f"错误: --batch 模式需要指定目录而非文件: {input_file}", err=True)
            raise click.Abort()

        output_dir = output_dir or str(DEFAULT_OUTPUT_DIR)
        click.echo(f"批量分析模式: 扫描目录 {input_file} 中的所有 CSV 文件")

        # 调用批量分析
        try:
            from src.analyzer import batch_analyze

            batch_results = batch_analyze(
                input_dir=input_file,
                output_dir=output_dir,
                method=method,
                api_key=api_key,
                output_format=output_format
            )

            click.echo("-" * 60)
            click.echo(f"批量分析完成！共分析 {len(batch_results)} 个文件")
            click.echo(f"结果已保存到: {output_dir}")

            # 打印汇总信息
            high_risk = sum(1 for r in batch_results if r.get('risk_level') == 'high')
            medium_risk = sum(1 for r in batch_results if r.get('risk_level') == 'medium')
            low_risk = sum(1 for r in batch_results if r.get('risk_level') == 'low')
            click.echo(f"高风险: {high_risk}, 中风险: {medium_risk}, 低风险: {low_risk}")

        except FileNotFoundError as e:
            click.echo(f"错误: {e}", err=True)
            raise click.Abort()
        except Exception as e:
            click.echo(f"批量分析过程出错: {e}", err=True)
            if os.getenv("DEBUG"):
                import traceback
                traceback.print_exc()
            raise click.Abort()
        return

    # 处理 --demo（优先处理，因为它可能设置 input_file）
    if is_demo:
        demo_data_path = PROJECT_ROOT / "data" / "sample_data.csv"
        if not demo_data_path.exists():
            click.echo(f"错误: 演示数据不存在: {demo_data_path}", err=True)
            click.echo("请先运行 Task 5 生成示例数据，或使用 --input 指定数据文件。", err=True)
            raise click.Abort()
        input_file = str(demo_data_path)
        output_dir = output_dir or str(DEFAULT_OUTPUT_DIR)
        click.echo(f"使用演示数据: {demo_data_path}")

    # 非批量模式需要验证输入文件
    if not is_batch and not is_demo and not list_indicators and input_file:
        input_path = Path(input_file)
        if not input_path.exists():
            click.echo(f"错误: 输入文件不存在: {input_file}", err=True)
            raise click.Abort()
        if not input_path.is_file():
            click.echo(f"错误: 输入路径不是文件: {input_file}", err=True)
            raise click.Abort()
        suffix = input_path.suffix.lower()
        if suffix not in SUPPORTED_INPUT_EXTENSIONS:
            click.echo(
                f"错误: 不支持的文件格式: {suffix}，支持的格式: {', '.join(SUPPORTED_INPUT_EXTENSIONS)}",
                err=True
            )
            raise click.Abort()
        input_file = str(input_path.resolve())

    # 处理 --list-indicators
    if list_indicators:
        if input_file:
            from src.data_loader import load_csv, load_excel
            path = Path(input_file)
            if path.suffix.lower() == ".csv":
                df = load_csv(input_file)
            else:
                df = load_excel(input_file)
            indicators = df["indicator"].unique().tolist()
            click.echo("数据中可用的指标:")
            for ind in indicators:
                click.echo(f"  - {ind}")
            return
        else:
            click.echo("可用指标列表:")
            for ind in COMMON_INDICATORS:
                click.echo(f"  - {ind}")
            return

    # 检查 API Key
    if not api_key:
        api_key = os.getenv("OPENAI_API_KEY")

    # 打印配置信息
    click.echo("=" * 60)
    click.echo("评审前数据美化检测器 v" + __version__)
    click.echo("=" * 60)
    click.echo(f"输入文件: {input_file}")
    click.echo(f"输出目录: {output_dir}")
    click.echo(f"分析方法: {method}")

    if indicator:
        click.echo(f"指定指标: {indicator}")

    if api_key:
        click.echo("OpenAI API: 已配置")
    else:
        click.echo("OpenAI API: 未配置（将使用模板报告）")

    click.echo("-" * 60)

    # 调用分析流程
    try:
        from src.analyzer import run_full_analysis

        result = run_full_analysis(
            input_file=input_file,
            output_dir=output_dir,
            indicator=indicator,
            method=method,
            api_key=api_key,
            output_format=output_format
        )

        click.echo("-" * 60)
        click.echo(f"分析完成！结果已保存到: {output_dir}")
        click.echo(f"风险等级: {result.get('risk_level', '未知')}")
        click.echo(f"美化得分: {result.get('beautification_score', 'N/A')}")

    except FileNotFoundError as e:
        click.echo(f"错误: {e}", err=True)
        raise click.Abort()
    except OSError as e:
        click.echo(f"文件操作错误: {e}", err=True)
        raise click.Abort()
    except (ValueError, TypeError) as e:
        click.echo(f"数据格式错误: {e}", err=True)
        raise click.Abort()
    except Exception as e:
        error_msg = str(e).lower()
        # 检查是否是 LLM 相关错误
        if any(keyword in error_msg for keyword in ['openai', 'api', 'llm', 'gpt', 'rate limit', 'timeout', 'connection', 'authentication', 'quota']):
            click.echo(f"LLM API 调用出错: {e}", err=True)
            click.echo("程序将继续运行并使用模板报告生成结果。", err=True)
            click.echo("提示: 要生成更详细的叙述性报告，请配置有效的 OPENAI_API_KEY。", err=True)
            click.echo("详细错误信息: 取消 LLM 报告生成，使用模板报告替代。", err=True)
            if os.getenv("DEBUG"):
                import traceback
                traceback.print_exc()
            # LLM 错误不导致程序退出，返回成功
            return
        click.echo(f"分析过程出错: {e}", err=True)
        if os.getenv("DEBUG"):
            import traceback
            traceback.print_exc()
        raise click.Abort()


# CLI 帮助信息
CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
    "token_normalize_func": lambda x: x.lower()
}


if __name__ == "__main__":
    cli()
