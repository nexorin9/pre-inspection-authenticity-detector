"""Python 主入口 - 评审前数据美化检测器"""
import sys
import os
from pathlib import Path

# 添加项目根目录到 Python 路径
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

# 设置工作目录为项目根目录
os.chdir(PROJECT_ROOT)

from src.cli import cli
from src.config import __version__


def main():
    """主入口函数"""
    try:
        cli()
    except KeyboardInterrupt:
        print("\n操作已取消")
        sys.exit(0)
    except (IOError, OSError) as e:
        print(f"文件操作错误: {e}")
        sys.exit(1)
    except (ValueError, TypeError) as e:
        print(f"数据格式错误: {e}")
        sys.exit(1)
    except Exception as e:
        # 检查是否是 LLM 相关错误
        error_msg = str(e).lower()
        if any(keyword in error_msg for keyword in ['openai', 'api', 'llm', 'gpt', 'rate limit', 'timeout', 'connection']):
            print(f"LLM API 调用出错: {e}")
            print("程序将继续运行并使用模板报告生成结果。")
            sys.exit(0)  # LLM 错误不视为致命错误
        print(f"未知错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
