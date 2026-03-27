"""项目配置模块"""
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# 默认输出目录
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

# 默认数据目录
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

# 支持的分析方法
SUPPORTED_METHODS = ["spc", "itsa"]

# 默认分析参数
DEFAULT_METHOD = "spc"

# 控制限倍数（默认3σ）
DEFAULT_CONTROL_LIMITSigma = 3

# 置信区间
DEFAULT_CONFIDENCE_LEVEL = 0.95

# 评分阈值
BEAUTIFICATION_SCORE_THRESHOLDS = {
    "low": 30,
    "medium": 60,
    "high": 80
}

# 检前美化窗口检测最小周数
MIN_PRE_INSPECTION_WEEKS = 3

# 常用指标列表
COMMON_INDICATORS = [
    "平均住院日",
    "院内感染率",
    "药占比",
    "床位周转率",
    "手术并发症发生率",
    "再入院率",
    "危重患者抢救成功率",
    "入出院诊断符合率",
    "临床路径完成率"
]

# 支持的文件扩展名
SUPPORTED_INPUT_EXTENSIONS = [".csv", ".xlsx", ".xls"]

# 必要字段
REQUIRED_COLUMNS = ["date", "indicator", "value"]
OPTIONAL_COLUMNS = ["department", "dept"]

# 版本信息
__version__ = "1.0.0"
