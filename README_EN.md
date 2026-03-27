# Pre-Inspection Data Authenticity Detector

**Pre-Inspection Data Authenticity Detector**

Uses Statistical Process Control (SPC) and time series anomaly detection to automatically identify statistical anomaly beautification patterns in hospital quality control indicators before grade evaluations or unannounced inspections, distinguishing genuine improvements from data manipulation, and generating readable reports to help hospitals self-inspect.

This tool helps the Quality Control Department and Medical Affairs Department proactively identify issues before evaluations, avoiding being publicly exposed by experts on site.

## Features

- **SPC Control Chart Analysis**: Build indicator baseline and control limits based on Statistical Process Control methods
- **Time Series Anomaly Detection**: Use exponential smoothing and ARIMA to identify data anomaly patterns
- **Beautification Pattern Recognition**: Automatically identify systematic beautification patterns within 4-8 weeks before inspection
- **Multi-Indicator Comprehensive Evaluation**: Support analysis by department and indicator type groupings
- **LLM Narrative Reports**: Convert statistical results into highly readable reports
- **Visualization Charts**: Generate control charts, trend comparison charts, beautification heatmaps, etc.

## Tech Stack

- **Python**: Data processing, SPC engine, time series analysis, LLM report generation
- **TypeScript/Node.js**: CLI interactive interface
- **Statistical Methods**: SPC control charts, Western Electric Rules, exponential smoothing, ARIMA

## Directory Structure

```
pre-inspection-authenticity-detector/
├── README.md              # This document
├── buymeacoffee.png       # Donation image
├── .gitignore             # Git ignore configuration
├── requirements.txt       # Python dependencies
├── package.json           # Node.js configuration
├── .env.example            # Environment variable example
├── run.py                 # Python main entry
├── src/                   # Python source code
│   ├── __init__.py
│   ├── cli.py             # CLI entry
│   ├── config.py          # Configuration
│   ├── data_loader.py     # Data loader
│   ├── spc_engine.py      # SPC engine
│   ├── baseline_predictor.py  # Baseline predictor
│   ├── beautification_detector.py  # Beautification detector
│   ├── visualizer.py      # Visualizer
│   ├── llm_reporter.py    # LLM reporter
│   └── analyzer.py        # Main analysis flow
├── data/                  # Sample data
│   └── sample_data.csv    # Sample dataset
└── bin/
    └── cli.js             # Node.js CLI
```

## Prerequisites

- **Python**: ≥ 3.9
- **Node.js**: ≥ 18 (optional, for CLI wrapper layer)
- **OpenAI API Key**: Optional, automatically falls back to template reports when no key is provided

## Installation

### Python Environment

```bash
# Clone the project
cd pre-inspection-authenticity-detector

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Edit .env and fill in your OpenAI API Key
```

### Node.js Environment (Optional)

```bash
npm install
```

## Usage

### Python CLI

```bash
# Analyze using sample data
python run.py --demo

# Specify input file
python run.py --input data/sample_data.csv --output output/

# Specify analysis indicator
python run.py --input data/sample_data.csv --indicator "平均住院日"

# Choose analysis method
python run.py --input data/sample_data.csv --method spc  # or itsa

# Batch analysis mode
python run.py --batch --input data/
```

### Node.js CLI

```bash
# Analyze using sample data
npm run analyze -- --demo

# Specify input file
npm run analyze -- --input data/sample_data.csv --output output/

# View all available indicators
npm run analyze -- --list-indicators

# View version information
npm run analyze -- --version
```

### Command Line Arguments

| Argument | Description | Required |
|----------|-------------|----------|
| `--input` | Input CSV/Excel file path | Yes |
| `--output` | Output directory path | No |
| `--indicator` | Specify analysis indicator name | No |
| `--method` | Analysis method: spc or itsa | No |
| `--api-key` | OpenAI API Key | No |
| `--demo` | Run with built-in sample data | No |
| `--list-indicators` | Display all available indicators in data | No |
| `--batch` | Batch analysis mode | No |
| `--format` | Report format: md, html, json | No |
| `--version` | Display version information | No |

## Sample Data Format

Input data supports CSV or Excel format and must contain the following columns:

| Column | Description | Required |
|--------|-------------|----------|
| date | Date (YYYY-MM-DD format) | Yes |
| indicator | Indicator name | Yes |
| department | Department name | No |
| value | Indicator value | Yes |

Example:

```csv
date,indicator,department,value
2025-01-01,平均住院日,内科,5.2
2025-01-01,平均住院日,外科,4.8
2025-01-01,院内感染率,ICU,1.2
```

## Output Files

After analysis, the following files will be generated in the specified output directory:

- `analysis_result.json`: Structured analysis results (including department summary and indicator type summary)
- `control_chart.png`: SPC control chart
- `trend_comparison.png`: Trend comparison chart
- `beautification_heatmap.png`: Beautification heatmap
- `inspection_window.png`: Pre-inspection time window annotation chart
- `department_ranking.png`: Department beautification ranking chart
- `report.md`: Narrative analysis report (including hospital-level comprehensive summary)

## Multi-Indicator Analysis Description

When analyzing a complete dataset containing multiple departments and indicators, the system automatically generates a comprehensive analysis report:

### Hospital-Level Comprehensive Summary

The beginning of the Markdown report automatically includes a hospital-level comprehensive summary containing:

- **Overall Score**: Comprehensive beautification score and risk level
- **Department Summary**: Average score, suspected beautification count, and risk level for each department
- **Indicator Type Summary**: Average score, suspected beautification count, and risk level for each indicator
- **Suspected Beautification List**: List of all suspected beautification indicators
- **Improvement Suggestions**: Suggestions based on risk level

### JSON Output Extension

`analysis_result.json` contains the following additional fields:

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

### Department Ranking Chart

The system generates `department_ranking.png`, showing beautification rankings by department for quick identification of high-risk departments.

## Batch Analysis Description

Batch analysis mode allows users to analyze multiple CSV files at once, ideal for hospitals to perform centralized analysis on multiple departments or time periods.

### Usage

```bash
# Batch analyze all CSV files in data/ directory
python run.py --batch --input data/

# Specify output directory
python run.py --batch --input data/ --output batch_output/

# Specify analysis method
python run.py --batch --input data/ --method spc

# Specify report format
python run.py --batch --input data/ --format json
```

### Output Files

After batch analysis, the following files are generated in the specified output directory:

- `batch_summary.md`: Batch analysis summary report, containing statistical summary, risk level distribution, and analysis results for each file
- `batch_summary.json`: JSON format data for batch analysis summary
- `batch_summary.png`: Batch analysis overview (4 subplots: score ranking, risk distribution, department heatmap, summary statistics)
- `{filename}/`: Independent directory for each file, containing complete analysis results for that file
  - `analysis_result.json`: Structured analysis results for that file
  - `detection_report.md`: Narrative analysis report for that file
  - `control_chart.png`, `trend_comparison.png`, and other charts

### Summary Report Content

`batch_summary.md` contains:

- **Statistical Summary**: Number of files analyzed, average beautification score, number of suspected beautification files, high/medium/low risk file counts
- **Risk Level Distribution**: Count and percentage of high, medium, and low risk files
- **Analysis Results for Each File**: Name, score, and risk level of each file

## Data Privacy Statement

The sample data used by this tool is entirely fictional and does not contain any real patient information. When using real data, please ensure:

- All patient personally identifiable information (PII) has been removed
- Data usage authorization has been obtained
- Relevant data protection regulations are complied with

## FAQ

**Q: What indicator types are supported for analysis?**
A: All numeric quality control indicators are supported, such as average length of stay, in-hospital infection rate, medication proportion, bed turnover rate, bed utilization rate, etc.

**Q: How does the system identify pre-inspection beautification patterns?**
A: The system makes comprehensive judgments through:
1. Detecting whether data shows systematic improvement in the 4-8 weeks before inspection
2. Analyzing whether data exceeds SPC control limits
3. Comparing time series prediction baseline
4. Calculating comprehensive beautification score (0-100)

**Q: Can I use it without an OpenAI API Key?**
A: Yes. The system has built-in template report generation. When no API Key is available, it automatically falls back to template reports to ensure basic functionality remains available.

**Q: Will the program crash if LLM API calls fail?**
A: No. The system has a well-designed fallback mechanism:
- When API Key is missing, API call times out, rate limit is hit, or connection error occurs, the program automatically falls back to template reports
- Program will not crash due to LLM call failures
- All statistical analysis and visualization charts are generated normally; only narrative reports use the template version

## API Key Configuration

### Obtain OpenAI API Key

1. Visit [OpenAI API Keys page](https://platform.openai.com/api-keys)
2. Log in or register for an OpenAI account
3. Click "Create new secret key" to generate an API Key
4. Copy the generated key

### Configuration Methods

**Method 1: Environment variable file (Recommended)**

```bash
# Copy example configuration
cp .env.example .env

# Edit .env file and fill in your API Key
# OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

**Method 2: Command line argument**

```bash
python run.py --input data/sample_data.csv --api-key "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

### Fallback Behavior

| Scenario | Behavior |
|----------|----------|
| No API Key | Use template report, program runs normally |
| Invalid API Key | Use template report, prompt configuration error |
| API call timeout | Auto-retry 3 times, fall back to template report if still failing |
| Rate Limit | Auto-retry 3 times, fall back to template report if still failing |
| Network connection error | Use template report, prompt to check network |

**Note**:
- Please keep your API Key secure and do not share it with others
- It is recommended to set usage limits on the OpenAI platform to control costs
- Supports `gpt-4o-mini` (default) and `gpt-4o` models

## Code Quality

This project uses Ruff for code quality checks to ensure consistent code style and no obvious errors.

### Running Checks

```bash
# Install ruff
pip install ruff

# Check code quality
ruff check src/

# Auto-fix fixable issues
ruff check src/ --fix
```

### Testing

This project uses pytest for unit testing to ensure core module functionality is correct.

#### Running Tests

```bash
# Run all unit tests
pytest src/ -v

# Run tests with coverage report
pytest src/ --cov=src --cov-report=term-missing
```

#### Test Coverage

| Module | Test Cases | Coverage |
|--------|------------|----------|
| data_loader.py | 30 | 81% |
| spc_engine.py | 25 | 94% |
| baseline_predictor.py | 24 | 77% |
| beautification_detector.py | 34 | 91% |
| llm_reporter.py | 24 | 70% |
| visualizer.py | 13 | 74% |
| **Total** | **150** | **72%** |

#### Test Content

- **data_loader_test.py**: Date parsing, column name standardization, missing value handling, unit conversion, PII detection
- **spc_engine_test.py**: Control limit calculation, Western Electric Rules, process capability indices, anomaly detection
- **baseline_predictor_test.py**: Exponential smoothing prediction, ARIMA prediction, confidence intervals, deviation detection
- **beautification_detector_test.py**: Beautification pattern recognition, trend scoring, threshold scoring, SPC deviation scoring
- **llm_reporter_test.py**: API Key checking, prompt building, fallback logic, report generation
- **visualizer_test.py**: Control charts, trend comparison charts, heatmaps, batch summary charts

#### Test Report

Run `pytest src/ -v` to view detailed test results. All 150 test cases should pass.

## Technical Architecture

### Module Relationships

```
data_loader.py       →  Data loading and format validation
       ↓
spc_engine.py        →  SPC control chart baseline
       ↓
baseline_predictor.py →  Time series baseline prediction
       ↓
beautification_detector.py →  Beautification pattern recognition (core engine)
       ↓
visualizer.py         →  Visualization chart generation
       ↓
llm_reporter.py      →  LLM narrative report
       ↓
analyzer.py          →  End-to-end workflow integration
```

### SPC Methodology Background

**Statistical Process Control (SPC)** distinguishes normal fluctuations from abnormal signals through control charts:

- **UCL/LCL (Control Limits)**: Calculated based on 3σ principle, typically mean ± 3 times standard deviation
- **Western Electric Rules**: 8 classic rules for detecting abnormal patterns such as exceeding control limits, continuous trends, and continuous shifts
- **Cp/Cpk**: Process capability indices measuring indicator stability and consistency

### Time Series Methods

This tool supports two time series prediction methods:

- **Exponential Smoothing (ETS/Holt-Winters)**: Suitable for data with obvious trends and seasonality, high computational efficiency
- **ARIMA**: Suitable for more complex autocorrelation structures, automatically falls back to exponential smoothing when ARIMA fails

Method selection strategy: Exponential smoothing is preferred by default, ARIMA as an enhanced option.

### LLM Report Generation Flow

1. Statistical analysis module outputs structured JSON results
2. `build_prompt()` templates results into prompt
3. Call OpenAI API (if Key is configured) to generate narrative report
4. When no API Key or call fails, `template_fallback_report()` generates template report as fallback

## License

MIT License
