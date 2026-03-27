"""数据导入与格式校验模块

支持导入 CSV/Excel 格式的质控指标时序数据，
自动校验必要字段（日期、科室/全院、指标名称、数值），
并将宽表格式转换为指标×日期时序格式。
"""
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import (
    REQUIRED_COLUMNS,
)


class DataValidationError(Exception):
    """数据校验异常"""
    pass


class DataLoadError(Exception):
    """数据加载异常"""
    pass


# 日期格式匹配模式（按优先级排序）
DATE_FORMATS = [
    "%Y-%m-%d",      # 2024-01-15
    "%Y/%m/%d",      # 2024/01/15
    "%Y%m%d",        # 20240115
    "%d/%m/%Y",      # 15/01/2024
    "%m/%d/%Y",      # 01/15/2024
    "%Y年%m月%d日",  # 2024年01月15日
    "%Y-%m",         # 2024-01
    "%Y/%m",         # 2024/01
]


def parse_date(date_str: Any) -> Optional[pd.Timestamp]:
    """尝试解析日期字符串为 pandas Timestamp"""
    if pd.isna(date_str):
        return None

    if isinstance(date_str, (datetime, pd.Timestamp)):
        return pd.Timestamp(date_str)

    if isinstance(date_str, (int, float)):
        # 尝试作为日期序列号处理
        try:
            return pd.Timestamp.fromordinal(int(date_str))
        except (ValueError, OSError):
            return None

    date_str = str(date_str).strip()

    for fmt in DATE_FORMATS:
        try:
            return pd.to_datetime(date_str, format=fmt)
        except (ValueError, TypeError):
            continue

    # 最后尝试 pandas 自动解析
    try:
        return pd.to_datetime(date_str)
    except Exception:
        return None


def normalize_unit(value: Any, indicator: str = "") -> float:
    """统一数值单位

    处理常见的百分比和千分比混用问题：
    - 感染率等指标：有些数据是 0.05 (5%)，有些是 5 (5%)
    - 住院天数：保持原样
    """
    if pd.isna(value):
        return np.nan

    try:
        val = float(value)
    except (ValueError, TypeError):
        return np.nan

    # 如果指标名包含"率"且值大于1，认为是百分比形式（如 5 表示 5%）
    if "率" in str(indicator) and abs(val) > 1:
        val = val / 100

    return val


def detect_pii_columns(df: pd.DataFrame) -> list[str]:
    """检测可能的 PII（个人身份信息）列

    检查列名是否包含敏感关键词：
    - 姓名、身份证、手机、电话、地址、出生等
    """
    pii_keywords = [
        "姓名", "name", "patient_name",
        "身份证", "id_card", "idnumber", "身份证号",
        "手机", "phone", "mobile", "tel", "telephone",
        "地址", "address",
        "出生", "birth",
    ]

    pii_columns = []
    for col in df.columns:
        col_lower = str(col).lower()
        for keyword in pii_keywords:
            if keyword.lower() in col_lower:
                pii_columns.append(col)
                break

    return pii_columns


# PII 数据内容检测正则表达式
PII_PATTERNS = {
    "身份证号": r"\b\d{17}[\dXx]\b",
    "手机号": r"\b1[3-9]\d{9}\b",
    "固话": r"\b0\d{2,3}-?\d{7,8}\b",
    "邮箱": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "地址": r".*(?:街道|路|号|弄|巷|楼|室|村|镇|县|市|省).*",
}


def detect_pii_content(df: pd.DataFrame) -> list[str]:
    """检测数据内容中可能的 PII（个人身份信息）

    检查 DataFrame 的字符串列中是否包含常见 PII 模式：
    - 身份证号（18位）
    - 手机号（11位，1开头）
    - 固话号码
    - 邮箱地址
    - 详细地址

    Returns:
        发现 PII 时的错误信息列表
    """
    import re

    errors = []

    # 对所有 object/string 类型列进行检测
    for col in df.columns:
        if df[col].dtype == "object" or str(df[col].dtype).startswith("string"):
            col_values = df[col].astype(str).dropna()

            for pii_type, pattern in PII_PATTERNS.items():
                for idx, value in col_values.items():
                    if re.search(pattern, value):
                        errors.append(
                            f"列 '{col}' (行 {idx}) 包含疑似 {pii_type}: {value[:20]}{'...' if len(str(value)) > 20 else ''}"
                        )

    return errors


def validate_no_pii(df: pd.DataFrame) -> None:
    """校验数据中不包含 PII，若发现则抛出异常

    这是一个安全检查，确保输入数据不会泄露个人隐私信息。
    医院质控数据应为汇总统计数据，不应包含个人身份信息。

    Raises:
        DataValidationError: 当检测到 PII 内容时抛出
    """
    errors = detect_pii_content(df)
    if errors:
        raise DataValidationError(
            "检测到可能的个人身份信息（PII），数据处理终止：\n" + "\n".join(errors[:10])
            + (f"\n... 共 {len(errors)} 处" if len(errors) > 10 else "")
        )


def load_csv(file_path: str, encoding: str = "utf-8-sig") -> pd.DataFrame:
    """加载 CSV 文件

    Args:
        file_path: CSV 文件路径
        encoding: 文件编码，默认 utf-8-sig（支持带 BOM 的 UTF-8）

    Returns:
        pandas DataFrame

    Raises:
        DataLoadError: 文件加载失败时抛出
    """
    path = Path(file_path)
    if not path.exists():
        raise DataLoadError(f"文件不存在: {file_path}")

    try:
        # 尝试不同编码
        for enc in [encoding, "utf-8", "gbk", "gb2312"]:
            try:
                df = pd.read_csv(file_path, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise DataLoadError(f"无法解码文件，请检查编码格式: {file_path}")
    except pd.errors.EmptyDataError:
        raise DataLoadError(f"文件为空: {file_path}")
    except pd.errors.ParserError as e:
        raise DataLoadError(f"CSV 解析错误: {e}")

    return df


def load_excel(file_path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
    """加载 Excel 文件

    Args:
        file_path: Excel 文件路径
        sheet_name: 工作表名称，默认读取第一个工作表

    Returns:
        pandas DataFrame

    Raises:
        DataLoadError: 文件加载失败时抛出
    """
    path = Path(file_path)
    if not path.exists():
        raise DataLoadError(f"文件不存在: {file_path}")

    try:
        if sheet_name:
            df = pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")
        else:
            # 读取第一个工作表
            df = pd.read_excel(file_path, sheet_name=0, engine="openpyxl")
    except Exception as e:
        raise DataLoadError(f"Excel 解析错误: {e}")

    return df


def validate_schema(
    df: pd.DataFrame,
    required_cols: Optional[list[str]] = None,
    allow_extra: bool = True
) -> tuple[bool, list[str]]:
    """校验数据模式（Schema）

    Args:
        df: 待校验的 DataFrame
        required_cols: 必需列列表，默认使用 config.REQUIRED_COLUMNS
        allow_extra: 是否允许存在额外列

    Returns:
        (是否通过校验, 错误信息列表)

    Raises:
        DataValidationError: 校验失败时抛出
    """
    errors = []

    if required_cols is None:
        required_cols = REQUIRED_COLUMNS

    # 检查必需列
    missing_cols = []
    for col in required_cols:
        # 尝试精确匹配或忽略大小写/空格匹配
        if col not in df.columns:
            # 查找类似列名
            similar_found = False
            for existing_col in df.columns:
                if col.lower() == existing_col.lower() or col.strip() == existing_col.strip():
                    similar_found = True
                    break
            if not similar_found:
                missing_cols.append(col)

    if missing_cols:
        errors.append(f"缺少必需列: {', '.join(missing_cols)}")

    # 检查空数据
    if df.empty:
        errors.append("数据文件为空")

    # 检查 PII 列
    pii_cols = detect_pii_columns(df)
    if pii_cols:
        errors.append(f"检测到可能的个人身份信息列: {', '.join(pii_cols)}")

    # 检查 PII 数据内容
    pii_content_errors = detect_pii_content(df)
    if pii_content_errors:
        errors.append(f"检测到数据内容包含 PII: {', '.join(pii_content_errors[:5])}")

    if errors:
        raise DataValidationError("; ".join(errors))

    return True, []


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """标准化列名：统一列名中的大小写、空格、常见别名

    支持的别名映射：
    - date: 日期, 时间, 统计日期, 报送日期
    - indicator: 指标, 指标名称, 指标名
    - value: 数值, 值, 指标值, 实际值
    - department: 科室, 部门, 科室名称, 科室名
    - dept: 科室, 部门（同 department 的别名）
    """
    alias_map = {
        "date": ["日期", "时间", "统计日期", "报送日期", "统计时间", "data_date"],
        "indicator": ["指标", "指标名称", "指标名", "指标代码", "ind_name"],
        "value": ["数值", "值", "指标值", "实际值", "result", "actual_value"],
        "department": ["科室", "部门", "科室名称", "科室名", "dept_name", "dept_name"],
        "dept": ["科室", "部门", "科室名称", "科室名", "dept_name"],
    }

    rename_dict = {}
    for standard_name, aliases in alias_map.items():
        for col in df.columns:
            col_str = str(col).strip()
            if col_str.lower() == standard_name.lower():
                rename_dict[col] = standard_name
                break
            for alias in aliases:
                if col_str.lower() == alias.lower():
                    rename_dict[col] = standard_name
                    break

    if rename_dict:
        df = df.rename(columns=rename_dict)

    return df


def preprocess_dates(df: pd.DataFrame) -> pd.DataFrame:
    """预处理日期列

    - 尝试解析各种格式的日期
    - 统一转换为 YYYY-MM-DD 格式
    - 移除无效日期行
    """
    if "date" not in df.columns:
        return df

    # 解析日期
    df["date"] = df["date"].apply(parse_date)

    # 移除无法解析的行
    invalid_count = df["date"].isna().sum()
    if invalid_count > 0:
        df = df.dropna(subset=["date"])

    # 确保日期格式统一
    if not df.empty and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    return df


def preprocess_values(df: pd.DataFrame) -> pd.DataFrame:
    """预处理数值列

    - 统一单位
    - 处理缺失值
    - 确保数值类型正确
    """
    if "value" not in df.columns:
        return df

    # 获取指标名用于单位统一
    indicator = df.get("indicator", [""] * len(df))
    if isinstance(indicator, str):
        indicator = [indicator] * len(df)

    # 统一单位
    df["value"] = df.apply(
        lambda row: normalize_unit(row["value"], indicator[row.name] if row.name < len(indicator) else ""),
        axis=1
    )

    return df


def handle_missing_values(df: pd.DataFrame, strategy: str = "interpolate") -> pd.DataFrame:
    """处理缺失值

    Args:
        df: DataFrame
        strategy: 填充策略
            - "interpolate": 使用线性插值
            - "forward": 前向填充
            - "backward": 后向填充
            - "drop": 删除含缺失值的行
            - "zero": 用0填充
    """
    if df.empty:
        return df

    # 按指标分组处理缺失值
    if "indicator" in df.columns:
        df = df.groupby("indicator", group_keys=False).apply(
            lambda g: _fill_missing_in_group(g, strategy)
        )
    else:
        df = _fill_missing_in_group(df, strategy)

    return df.reset_index(drop=True)


def _fill_missing_in_group(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """在分组内处理缺失值"""
    if "value" not in df.columns:
        return df

    if strategy == "interpolate":
        # 按日期排序后插值
        if "date" in df.columns:
            df = df.sort_values("date")
        df["value"] = df["value"].interpolate(method="linear")
        # 头尾的缺失值用前向/后向填充
        df["value"] = df["value"].fillna(method="ffill").fillna(method="bfill")
    elif strategy == "forward":
        df["value"] = df["value"].ffill()
    elif strategy == "backward":
        df["value"] = df["value"].bfill()
    elif strategy == "zero":
        df["value"] = df["value"].fillna(0)
    elif strategy == "drop":
        df = df.dropna(subset=["value"])

    return df


def pivot_to_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    """将宽表格式转换为指标×日期时序格式

    输入格式（宽表）：
    | 日期       | 平均住院日 | 院内感染率 | ...
    | 2024-01-01 | 7.5        | 0.03       | ...

    输出格式（长表）：
    | date       | indicator    | value | department |
    | 2024-01-01 | 平均住院日    | 7.5   | 全院       |
    | 2024-01-01 | 院内感染率   | 0.03  | 全院       |

    也支持长表输入，直接返回标准化后的数据。
    """
    # 如果已经是长表格式（包含 indicator 列），直接返回
    if "indicator" in df.columns and "value" in df.columns:
        return df.copy()

    # 检查是否是宽表格式（多个指标列）
    indicator_cols = []
    for col in df.columns:
        if col.lower() not in ["date", "科室", "部门", "department", "dept"]:
            indicator_cols.append(col)

    if len(indicator_cols) == 0:
        raise DataValidationError("无法识别数据格式，请提供 indicator 列或宽表格式数据")

    # 宽表转长表
    id_vars = ["date"]
    # 尝试添加科室列
    for dept_col in ["department", "dept", "科室", "部门"]:
        if dept_col in df.columns:
            id_vars.append(dept_col)
            break

    df_long = df.melt(
        id_vars=id_vars,
        value_vars=indicator_cols,
        var_name="indicator",
        value_name="value"
    )

    # 添加默认科室（全院）
    if "department" not in df_long.columns and "dept" not in df_long.columns:
        df_long["department"] = "全院"

    return df_long


def load_and_validate(
    file_path: str,
    required_cols: Optional[list[str]] = None,
    allow_extra: bool = True
) -> pd.DataFrame:
    """加载并校验数据文件的完整流程

    Args:
        file_path: 文件路径
        required_cols: 必需列
        allow_extra: 是否允许额外列

    Returns:
        校验通过且预处理后的 DataFrame
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    # 加载数据
    if suffix == ".csv":
        df = load_csv(file_path)
    elif suffix in [".xlsx", ".xls"]:
        df = load_excel(file_path)
    else:
        raise DataLoadError(f"不支持的文件格式: {suffix}")

    # 标准化列名
    df = standardize_column_names(df)

    # 校验 schema
    validate_schema(df, required_cols, allow_extra)

    # 预处理
    df = preprocess_dates(df)
    df = preprocess_values(df)
    df = handle_missing_values(df)

    return df


def get_available_indicators(df: pd.DataFrame) -> list[str]:
    """获取数据中所有可用的指标列表"""
    if "indicator" in df.columns:
        return df["indicator"].unique().tolist()
    return []


def get_departments(df: pd.DataFrame) -> list[str]:
    """获取数据中所有科室列表"""
    dept_col = None
    for col in ["department", "dept"]:
        if col in df.columns:
            dept_col = col
            break

    if dept_col:
        return df[dept_col].dropna().unique().tolist()
    return []


def get_date_range(df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    """获取数据的日期范围"""
    if "date" not in df.columns or df.empty:
        return None, None

    dates = df["date"].dropna()
    if dates.empty:
        return None, None

    return dates.min(), dates.max()


def load_timeseries_data(
    file_path: str,
    indicator: Optional[str] = None,
    department: Optional[str] = None
) -> pd.DataFrame:
    """加载时序数据（支持筛选指标和科室）

    Args:
        file_path: 数据文件路径
        indicator: 指定指标名称（可选）
        department: 指定科室名称（可选）

    Returns:
        筛选后的时序 DataFrame，包含 date, indicator, value, department 列
    """
    df = load_and_validate(file_path)
    df = pivot_to_timeseries(df)

    # 筛选指标
    if indicator:
        df = df[df["indicator"] == indicator]

    # 筛选科室
    if department:
        df = df[df.get("department", "全院") == department]

    # 确保按日期排序
    if "date" in df.columns:
        df = df.sort_values("date")

    return df.reset_index(drop=True)
