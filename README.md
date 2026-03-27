# 评审前数据美化检测器

**Pre-Inspection Data Authenticity Detector**

用统计过程控制（SPC）+ 时间序列异常检测，自动识别医院质控指标在等级评审/飞行检查前的统计异常美化模式，区分真实改进和数据化妆，生成可读性报告帮助医院自查。

本工具帮质控科、医务科在评审前主动发现问题，避免现场被专家当场揭穿。

## 功能特性

- **SPC 控制图分析**：基于统计过程控制方法，构建指标基准线和控制限
- **时间序列异常检测**：使用指数平滑和 ARIMA 识别数据异常模式
- **美化模式识别**：自动识别检前 4-8 周内的系统性美化模式
- **多指标综合评估**：支持按科室、按指标类型分组分析
- **LLM 叙述性报告**：将统计结果转换为可读性高的报告
- **可视化图表**：生成控制图、趋势对比图、美化热力图等

## 技术栈

- **Python**：数据处理、SPC 引擎、时间序列分析、LLM 报告生成
- **TypeScript/Node.js**：CLI 交互界面
- **统计方法**：SPC 控制图、Western Electric Rules、指数平滑、ARIMA

## 目录结构

```
pre-inspection-authenticity-detector/
├── README.md              # 本文档
├── buymeacoffee.png       # 打赏图片
├── .gitignore             # Git 忽略配置
├── requirements.txt       # Python 依赖
├── package.json           # Node.js 配置
├── .env.example            # 环境变量示例
├── run.py                 # Python 主入口
├── src/                   # Python 源代码
│   ├── __init__.py
│   ├── cli.py             # CLI 入口
│   ├── config.py          # 配置
│   ├── data_loader.py     # 数据加载
│   ├── spc_engine.py      # SPC 引擎
│   ├── baseline_predictor.py  # 基线预测
│   ├── beautification_detector.py  # 美化检测
│   ├── visualizer.py      # 可视化
│   ├── llm_reporter.py    # LLM 报告
│   └── analyzer.py        # 主分析流程
├── data/                  # 示例数据
│   └── sample_data.csv    # 示例数据集
└── bin/
    └── cli.js             # Node.js CLI
```

## 前置要求

- **Python**: ≥ 3.9
- **Node.js**: ≥ 18（可选，用于 CLI 包装层）
- **OpenAI API Key**: 可选，无 Key 时自动降级为模板报告

## 安装

### Python 环境

```bash
# 克隆项目
cd pre-inspection-authenticity-detector

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 填入您的 OpenAI API Key
```

### Node.js 环境（可选）

```bash
npm install
```

## 使用方法

### Python CLI

```bash
# 使用示例数据分析
python run.py --demo

# 指定输入文件
python run.py --input data/sample_data.csv --output output/

# 指定分析指标
python run.py --input data/sample_data.csv --indicator "平均住院日"

# 选择分析方法
python run.py --input data/sample_data.csv --method spc  # 或 itsa

# 批量分析模式
python run.py --batch --input data/
```

### Node.js CLI

```bash
# 使用示例数据分析
npm run analyze -- --demo

# 指定输入文件
npm run analyze -- --input data/sample_data.csv --output output/

# 查看所有可用指标
npm run analyze -- --list-indicators

# 查看版本信息
npm run analyze -- --version
```

### 命令行参数

| 参数 | 说明 | 必选 |
|------|------|------|
| `--input` | 输入 CSV/Excel 文件路径 | 是 |
| `--output` | 输出目录路径 | 否 |
| `--indicator` | 指定分析指标名称 | 否 |
| `--method` | 分析方法：spc 或 itsa | 否 |
| `--api-key` | OpenAI API Key | 否 |
| `--demo` | 使用内置示例数据运行 | 否 |
| `--list-indicators` | 显示数据中所有可用指标 | 否 |
| `--batch` | 批量分析模式 | 否 |
| `--format` | 报告格式：md, html, json | 否 |
| `--version` | 显示版本信息 | 否 |

## 示例数据格式

输入数据支持 CSV 或 Excel 格式，必须包含以下列：

| 列名 | 说明 | 必选 |
|------|------|------|
| date | 日期（YYYY-MM-DD 格式） | 是 |
| indicator | 指标名称 | 是 |
| department | 科室名称 | 否 |
| value | 指标数值 | 是 |

示例：

```csv
date,indicator,department,value
2025-01-01,平均住院日,内科,5.2
2025-01-01,平均住院日,外科,4.8
2025-01-01,院内感染率,ICU,1.2
```

## 输出文件

分析完成后会在指定输出目录生成以下文件：

- `analysis_result.json`：结构化分析结果（含科室汇总和指标类型汇总）
- `control_chart.png`：SPC 控制图
- `trend_comparison.png`：趋势对比图
- `beautification_heatmap.png`：美化程度热力图
- `inspection_window.png`：检前时间窗口标注图
- `department_ranking.png`：科室美化程度排名图
- `report.md`：叙述性分析报告（含医院级综合摘要）

## 多指标分析说明

当分析包含多个科室和指标的完整数据集时，系统会自动生成综合分析报告：

### 医院级综合摘要

Markdown 报告开头会自动包含医院级综合摘要，包含：

- **总体评分**：综合美化得分和风险等级
- **科室汇总**：各科室平均得分、疑似美化数、风险等级
- **指标类型汇总**：各指标平均得分、疑似美化数、风险等级
- **疑似美化清单**：所有疑似美化指标列表
- **改进建议**：根据风险等级提供的建议

### JSON 输出扩展

`analysis_result.json` 中包含以下额外字段：

```json
{
  "department_aggregation": {
    "科室名": {
      "avg_score": 45.2,
      "suspected_count": 2,
      "total_count": 4,
      "suspected_indicators": ["指标A", "指标B"],
      "risk_level": "medium"
    }
  },
  "indicator_aggregation": {
    "指标名": {
      "avg_score": 50.1,
      "suspected_count": 1,
      "total_count": 3,
      "departments": ["内科", "外科", "ICU"],
      "risk_level": "medium"
    }
  }
}
```

### 科室排名图

系统会生成 `department_ranking.png`，展示各科室美化程度排名，便于快速识别高风险科室。

## 批量分析说明

批量分析模式允许用户一次性分析多个 CSV 文件，非常适合医院对多个科室或多个时期的数据进行集中分析。

### 使用方法

```bash
# 批量分析 data/ 目录下的所有 CSV 文件
python run.py --batch --input data/

# 指定输出目录
python run.py --batch --input data/ --output batch_output/

# 指定分析方法
python run.py --batch --input data/ --method spc

# 指定报告格式
python run.py --batch --input data/ --format json
```

### 输出文件

批量分析完成后会在指定输出目录生成：

- `batch_summary.md`：批量分析汇总报告，包含统计摘要、风险等级分布、各文件分析结果
- `batch_summary.json`：批量分析汇总的 JSON 格式数据
- `batch_summary.png`：批量分析总览图（4 个子图：得分排名、风险分布、科室热力图、摘要统计）
- `{文件名}/`：每个文件一个独立目录，包含该文件的完整分析结果
  - `analysis_result.json`：该文件的结构化分析结果
  - `detection_report.md`：该文件的叙述性分析报告
  - `control_chart.png`、`trend_comparison.png` 等图表

### 汇总报告内容

`batch_summary.md` 包含：

- **统计摘要**：分析文件数、平均美化得分、疑似美化文件数、高/中/低风险文件数
- **风险等级分布**：高、中、低风险文件的数量和百分比
- **各文件分析结果**：每个文件的名称、得分和风险等级

## 数据隐私说明

本工具使用的示例数据均为完全虚构的数据，不包含任何真实患者信息。在使用真实数据时，请确保：

- 已移除所有患者个人身份信息（PII）
- 已获得数据使用授权
- 遵守相关数据保护法规

## 常见问题

**Q: 支持哪些指标类型的分析？**
A: 支持所有数值型质控指标，如平均住院日、院内感染率、药占比、床位周转率、床位使用率等。

**Q: 如何识别检前美化模式？**
A: 系统通过以下方式综合判断：
1. 检测数据在检前 4-8 周是否出现系统性变好
2. 分析数据是否超出 SPC 控制限
3. 对比时间序列预测基准线
4. 综合计算美化得分（0-100）

**Q: 没有 OpenAI API Key 还能使用吗？**
A: 可以。系统内置了模板报告生成功能，在没有 API Key 时会自动降级使用模板报告，保证基本功能可用。

**Q: LLM API 调用失败后程序会崩溃吗？**
A: 不会。系统设计了完善的降级机制：
- 当 API Key 不存在、API 调用超时、rate limit 或连接错误时，程序会自动降级使用模板报告
- 不会因 LLM 调用失败而导致程序崩溃
- 所有统计分析、可视化图表均正常生成，仅叙述性报告使用模板版本

## API Key 配置说明

### 获取 OpenAI API Key

1. 访问 [OpenAI API Keys 页面](https://platform.openai.com/api-keys)
2. 登录或注册 OpenAI 账号
3. 点击 "Create new secret key" 生成 API Key
4. 复制生成的密钥

### 配置方式

**方式一：环境变量文件（推荐）**

```bash
# 复制示例配置
cp .env.example .env

# 编辑 .env 文件，填入您的 API Key
# OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

**方式二：命令行参数**

```bash
python run.py --input data/sample_data.csv --api-key "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

### 降级行为说明

| 场景 | 行为 |
|------|------|
| 无 API Key | 使用模板报告，程序正常运行 |
| API Key 无效 | 使用模板报告，提示配置错误 |
| API 调用超时 | 自动重试 3 次，仍失败则使用模板报告 |
| Rate Limit | 自动重试 3 次，仍失败则使用模板报告 |
| 网络连接错误 | 使用模板报告，提示检查网络 |

**注意**：
- 请妥善保管您的 API Key，不要泄露给他人
- 建议在 OpenAI 平台设置使用限额以控制费用
- 支持 `gpt-4o-mini`（默认）和 `gpt-4o` 模型

## 代码质量

本项目使用 Ruff 进行代码质量检查，确保代码风格一致、无明显错误。

### 运行检查

```bash
# 安装 ruff
pip install ruff

# 检查代码质量
ruff check src/

# 自动修复可修复的问题
ruff check src/ --fix
```

### 测试

本项目使用 pytest 进行单元测试，确保核心模块的功能正确性。

#### 运行测试

```bash
# 运行所有单元测试
pytest src/ -v

# 运行带覆盖率报告的测试
pytest src/ --cov=src --cov-report=term-missing
```

#### 测试覆盖

| 模块 | 测试用例数 | 覆盖率 |
|------|-----------|--------|
| data_loader.py | 30 | 81% |
| spc_engine.py | 25 | 94% |
| baseline_predictor.py | 24 | 77% |
| beautification_detector.py | 34 | 91% |
| llm_reporter.py | 24 | 70% |
| visualizer.py | 13 | 74% |
| **总计** | **150** | **72%** |

#### 测试内容

- **data_loader_test.py**：日期解析、列名标准化、缺失值处理、单位转换、PII 检测
- **spc_engine_test.py**：控制限计算、Western Electric Rules、过程能力指数、异常检测
- **baseline_predictor_test.py**：指数平滑预测、ARIMA 预测、置信区间、偏离检测
- **beautification_detector_test.py**：美化模式识别、趋势评分、阈值评分、SPC 偏离评分
- **llm_reporter_test.py**：API Key 检查、Prompt 构建、降级逻辑、报告生成
- **visualizer_test.py**：控制图、趋势对比图、热力图、批量汇总图

#### 测试报告

运行 `pytest src/ -v` 查看详细测试结果。全部 150 个测试用例应通过。

## 技术架构

### 模块关系

```
data_loader.py       →  数据加载与格式校验
       ↓
spc_engine.py        →  SPC 控制图基准线
       ↓
baseline_predictor.py →  时间序列基线预测
       ↓
beautification_detector.py →  美化模式识别（核心引擎）
       ↓
visualizer.py         →  可视化图表生成
       ↓
llm_reporter.py      →  LLM 叙述性报告
       ↓
analyzer.py          →  端到端流程整合
```

### SPC 方法论背景

**统计过程控制（SPC）** 通过构建控制图来区分正常波动和异常信号：

- **UCL/LCL（控制限）**：基于 3σ 原则计算，通常取均值 ± 3 倍标准差
- **Western Electric Rules**：8 条经典规则，检测超出控制限、连续趋势、连续偏移等异常模式
- **Cp/Cpk**：过程能力指数，衡量指标稳定性和一致性

### 时间序列方法说明

本工具支持两种时间序列预测方法：

- **指数平滑（ETS/Holt-Winters）**：适用于有明显趋势和季节性的数据，计算效率高
- **ARIMA**：适用于更复杂的自相关结构，当 ARIMA 失败时自动降级到指数平滑

方法选择策略：优先使用指数平滑（默认），ARIMA 作为增强选项。

### LLM 报告生成流程

1. 统计分析模块输出结构化 JSON 结果
2. `build_prompt()` 将结果模板化为 prompt
3. 调用 OpenAI API（如配置了 Key）生成叙述性报告
4. 无 API Key 或调用失败时，`template_fallback_report()` 生成模板报告作为降级

## 许可证

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
