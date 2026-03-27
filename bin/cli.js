#!/usr/bin/env node

/**
 * Node.js CLI 包装层 - 评审前数据美化检测器
 * 包装 Python 后端，提供更友好的交互界面
 */

const { Command } = require('commander');
const { spawn } = require('child_process');
const path = require('path');

// 项目根目录
const PROJECT_ROOT = path.resolve(__dirname, '..');
const PYTHON_RUNNER = process.platform === 'win32' ? 'python' : 'python3';
const RUN_PY_PATH = path.join(PROJECT_ROOT, 'run.py');

const program = new Command();

// 读取 package.json 获取版本
const packageJson = require('../package.json');

program
  .name('pre-inspection-detector')
  .description('评审前数据美化检测器 - 用SPC+时间序列异常检测识别医院质控指标美化模式')
  .version(packageJson.version)
  .option('-i, --input <file>', '输入CSV或Excel文件路径')
  .option('-o, --output <dir>', '输出目录')
  .option('-n, --indicator <name>', '指定分析指标名称')
  .option('-m, --method <method>', '分析方法: spc 或 itsa')
  .option('-k, --api-key <key>', 'OpenAI API密钥')
  .option('-d, --demo', '使用内置示例数据运行演示')
  .option('-l, --list-indicators', '显示数据中所有可用指标')
  .option('-f, --format <format>', '报告格式: markdown/html/json/all', 'markdown');

/**
 * 调用 Python 后端
 */
function runPython(args) {
  return new Promise((resolve, reject) => {
    const proc = spawn(PYTHON_RUNNER, [RUN_PY_PATH, ...args], {
      cwd: PROJECT_ROOT,
      stdio: 'inherit',
      shell: true
    });

    proc.on('close', (code) => {
      if (code === 0) {
        resolve(code);
      } else {
        reject(new Error(`Python process exited with code ${code}`));
      }
    });

    proc.on('error', (err) => {
      reject(err);
    });
  });
}

async function main() {
  // 解析命令行参数
  program.parse();

  const opts = program.opts();

  // 构建参数
  const args = [];

  if (opts.input) {
    args.push('--input', opts.input);
  }

  if (opts.output) {
    args.push('--output', opts.output);
  }

  if (opts.indicator) {
    args.push('--indicator', opts.indicator);
  }

  if (opts.method) {
    args.push('--method', opts.method);
  }

  if (opts.apiKey) {
    args.push('--api-key', opts.apiKey);
  }

  if (opts.demo) {
    args.push('--demo');
  }

  if (opts.listIndicators) {
    args.push('--list-indicators');
  }

  if (opts.format) {
    args.push('--format', opts.format);
  }

  // 调用 Python 后端（错误会直接显示给用户）
  try {
    await runPython(args);
  } catch (err) {
    console.error('执行失败:', err.message);
    process.exit(1);
  }
}

main();
