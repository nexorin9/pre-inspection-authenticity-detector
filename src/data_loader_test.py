"""数据加载器单元测试"""
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    DataLoadError,
    DataValidationError,
    detect_pii_columns,
    get_available_indicators,
    get_date_range,
    get_departments,
    handle_missing_values,
    load_csv,
    load_timeseries_data,
    normalize_unit,
    parse_date,
    pivot_to_timeseries,
    preprocess_dates,
    standardize_column_names,
    validate_schema,
)


class TestParseDate:
    """日期解析测试"""

    def test_parse_standard_date(self):
        assert parse_date("2024-01-15") == pd.Timestamp("2024-01-15")

    def test_parse_chinese_date(self):
        assert parse_date("2024年01月15日") == pd.Timestamp("2024-01-15")

    def test_parse_invalid_date(self):
        assert parse_date("invalid") is None

    def test_parse_none(self):
        assert parse_date(None) is None

    def test_parse_timestamp(self):
        ts = pd.Timestamp("2024-01-15")
        assert parse_date(ts) == pd.Timestamp("2024-01-15")


class TestNormalizeUnit:
    """单位统一测试"""

    def test_normalize_rate_over_1(self):
        # 5% 的两种表示形式
        assert normalize_unit(5, "感染率") == pytest.approx(0.05)
        assert normalize_unit(0.05, "感染率") == pytest.approx(0.05)

    def test_normalize_days(self):
        # 住院日数不应被转换
        assert normalize_unit(7.5, "平均住院日") == 7.5
        assert normalize_unit(7.5, "住院天数") == 7.5

    def test_normalize_nan(self):
        assert np.isnan(normalize_unit(np.nan, "感染率"))
        assert np.isnan(normalize_unit(None, "感染率"))


class TestDetectPiiColumns:
    """PII 列检测测试"""

    def test_detect_name_column(self):
        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "indicator": ["平均住院日"],
            "value": [7.5],
            "patient_name": ["张三"]
        })
        pii = detect_pii_columns(df)
        assert "patient_name" in pii

    def test_detect_id_card_column(self):
        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "indicator": ["平均住院日"],
            "value": [7.5],
            "身份证号": ["110101199001011234"]
        })
        pii = detect_pii_columns(df)
        assert "身份证号" in pii

    def test_no_pii_columns(self):
        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "indicator": ["平均住院日"],
            "value": [7.5],
            "department": ["内科"]
        })
        pii = detect_pii_columns(df)
        assert len(pii) == 0


class TestLoadCsv:
    """CSV 加载测试"""

    def test_load_valid_csv(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8-sig") as f:
            f.write("date,indicator,value,department\n")
            f.write("2024-01-01,平均住院日,7.5,内科\n")
            f.write("2024-01-08,平均住院日,7.2,内科\n")
            temp_path = f.name
        try:
            df = load_csv(temp_path)
            assert len(df) == 2
            assert "date" in df.columns
            assert "indicator" in df.columns
            assert "value" in df.columns
        finally:
            os.unlink(temp_path)

    def test_load_nonexistent_file(self):
        with pytest.raises(DataLoadError):
            load_csv("/nonexistent/path/file.csv")

    def test_load_empty_csv(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("")
            temp_path = f.name
        try:
            with pytest.raises(DataLoadError):
                load_csv(temp_path)
        finally:
            try:
                os.unlink(temp_path)
            except PermissionError:
                pass


class TestValidateSchema:
    """Schema 校验测试"""

    def test_validate_valid_schema(self):
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-08"],
            "indicator": ["平均住院日", "平均住院日"],
            "value": [7.5, 7.2]
        })
        # 不应该抛出异常
        validate_schema(df)

    def test_validate_missing_required_column(self):
        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "value": [7.5]
            # 缺少 indicator 列
        })
        with pytest.raises(DataValidationError) as exc_info:
            validate_schema(df)
        assert "缺少必需列" in str(exc_info.value)

    def test_validate_empty_dataframe(self):
        df = pd.DataFrame()
        with pytest.raises(DataValidationError) as exc_info:
            validate_schema(df)
        assert "空" in str(exc_info.value)

    def test_validate_pii_detected(self):
        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "indicator": ["平均住院日"],
            "value": [7.5],
            "姓名": ["张三"]
        })
        with pytest.raises(DataValidationError) as exc_info:
            validate_schema(df)
        assert "个人身份信息" in str(exc_info.value)


class TestStandardizeColumnNames:
    """列名标准化测试"""

    def test_rename_chinese_to_standard(self):
        df = pd.DataFrame({
            "日期": ["2024-01-01"],
            "指标名称": ["平均住院日"],
            "数值": [7.5]
        })
        df = standardize_column_names(df)
        assert "date" in df.columns
        assert "indicator" in df.columns
        assert "value" in df.columns


class TestPreprocessDates:
    """日期预处理测试"""

    def test_parse_various_date_formats(self):
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024/01/08", "2024年01月15日"],
            "indicator": ["A", "A", "A"],
            "value": [1, 2, 3]
        })
        df = preprocess_dates(df)
        assert df["date"].iloc[0] == "2024-01-01"
        assert df["date"].iloc[1] == "2024-01-08"
        assert df["date"].iloc[2] == "2024-01-15"

    def test_remove_invalid_dates(self):
        df = pd.DataFrame({
            "date": ["2024-01-01", "invalid", "2024-01-08"],
            "indicator": ["A", "A", "A"],
            "value": [1, 2, 3]
        })
        df = preprocess_dates(df)
        assert len(df) == 2  # 无效日期行被移除


class TestHandleMissingValues:
    """缺失值处理测试"""

    def test_interpolate(self):
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-08", "2024-01-15", "2024-01-22"],
            "indicator": ["A", "A", "A", "A"],
            "value": [7.0, np.nan, 7.4, 7.6]
        })
        df = handle_missing_values(df, strategy="interpolate")
        assert not pd.isna(df["value"].iloc[1])

    def test_forward_fill(self):
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-08", "2024-01-15"],
            "indicator": ["A", "A", "A"],
            "value": [7.0, np.nan, 7.4]
        })
        df = handle_missing_values(df, strategy="forward")
        assert df["value"].iloc[1] == 7.0

    def test_zero_fill(self):
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-08"],
            "indicator": ["A", "A"],
            "value": [7.0, np.nan]
        })
        df = handle_missing_values(df, strategy="zero")
        assert df["value"].iloc[1] == 0


class TestPivotToTimeseries:
    """宽表转长表测试"""

    def test_wide_to_long(self):
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-08"],
            "平均住院日": [7.5, 7.2],
            "院内感染率": [0.03, 0.025]
        })
        df_long = pivot_to_timeseries(df)
        assert "indicator" in df_long.columns
        assert "value" in df_long.columns
        assert len(df_long) == 4  # 2 dates × 2 indicators

    def test_already_long_format(self):
        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "indicator": ["平均住院日"],
            "value": [7.5]
        })
        df_long = pivot_to_timeseries(df)
        assert len(df_long) == 1


class TestGetAvailableIndicators:
    """指标列表获取测试"""

    def test_get_indicators(self):
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01"],
            "indicator": ["平均住院日", "院内感染率"],
            "value": [7.5, 0.03]
        })
        indicators = get_available_indicators(df)
        assert "平均住院日" in indicators
        assert "院内感染率" in indicators


class TestGetDepartments:
    """科室列表获取测试"""

    def test_get_departments(self):
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01"],
            "indicator": ["平均住院日", "院内感染率"],
            "value": [7.5, 0.03],
            "department": ["内科", "外科"]
        })
        depts = get_departments(df)
        assert "内科" in depts
        assert "外科" in depts


class TestGetDateRange:
    """日期范围获取测试"""

    def test_get_date_range(self):
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-15", "2024-01-08"],
            "indicator": ["A", "A", "A"],
            "value": [1, 2, 3]
        })
        min_date, max_date = get_date_range(df)
        assert min_date == "2024-01-01"
        assert max_date == "2024-01-15"


class TestLoadTimeseriesData:
    """时序数据加载测试"""

    def test_load_with_indicator_filter(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8-sig") as f:
            f.write("date,indicator,value,department\n")
            f.write("2024-01-01,平均住院日,7.5,内科\n")
            f.write("2024-01-01,院内感染率,0.03,内科\n")
            f.write("2024-01-08,平均住院日,7.2,内科\n")
            temp_path = f.name
        try:
            df = load_timeseries_data(temp_path, indicator="平均住院日")
            assert len(df) == 2
            assert all(df["indicator"] == "平均住院日")
        finally:
            try:
                os.unlink(temp_path)
            except PermissionError:
                pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
