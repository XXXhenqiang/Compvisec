#!/usr/bin/env python3
"""
Compvisec 项目状态检查脚本
用法: python check_status.py
输出: Markdown 格式项目状态报告，直接粘贴给 Mentor 做进度对齐
"""

import os
import re
import ast
import sys
from pathlib import Path
from datetime import datetime

# Windows PowerShell 默认 GBK，强制 UTF-8 输出 emoji
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# ============ 配置 ============
PROJECT_ROOT = Path(".")

# 结构化文件清单，与目标架构对齐（忽略 archive/）
FILE_MANIFEST = {
    "core_engine": [
        ("engine/__init__.py", "PIIType / RiskLevel / ActionType / PIIEntity / PipelineResult / 注册表初始化"),
        ("engine/base.py", "BaseDetector 抽象基类与全局注册表"),
        ("engine/decoder.py", "BIOViterbiDecoder（BIO 标签合法性约束，字符级偏移输出）"),
        ("engine/ner.py", "SpacyNERDetector + CombinedExplicitDetector（旧 L1，已注册 spacy）"),
        ("engine/onnx_ner.py", "ONNXNER + ONNXDetector（predict 为 MOCK）"),
        ("engine/ner_bridge.py", "CombinedDetector 骨架（Explicit + Neural，Neural 为 MOCK）"),
        ("engine/risk_estimator.py", "LeakageRiskEstimator + UnifiedRiskScorer"),
        ("engine/compliance_engine.py", "ComplianceRuleEngine（YAML 法域规则）"),
        ("engine/audit_logger.py", "AuditLogger（SHA-256 哈希链 TODO）"),
        ("engine/suggestion_gen.py", "RuleBasedSuggestionGenerator"),
        ("engine/context_collector.py", "ContextCollector（L0 语言检测/法域推断/历史缓冲）"),
    ],
    "pipeline_api": [
        ("pipeline.py", "RosiePipeline CLI 主编排"),
        ("api_server.py", "FastAPI 服务入口（127.0.0.1:8848）"),
    ],
    "benchmark": [
        ("benchmark/eval_pii_masking_300k.py", "PII-Masking-300k 评估骨架"),
        ("benchmark/latency.py", "单 sentence p50/p95/p99 延迟测试骨架"),
        ("benchmark/jurisdiction_eval.py", "法域推断准确率测试（仅注释）"),
    ],
    "extension": [
        ("extension/manifest.json", "Chrome Extension Manifest V3"),
        ("extension/cnotent.js", "Content Script 基础框架（注意文件名拼写 cnotent.js）"),
        ("extension/background.js", "Service Worker（空文件）"),
        ("extension/popup.html", "弹窗 HTML（空文件）"),
        ("extension/popup.js", "弹窗逻辑（缺失）"),
        ("extension/styles.css", "Grammarly 式样式（空文件）"),
        ("extension/rules/explicit_rules.js", "插件层纯 JS 规则库（空文件）"),
    ],
    "config_scripts": [
        ("config.yaml", "全局配置（空文件）"),
        ("requirements.txt", "Python 依赖列表"),
        ("scripts/convert_onnx.py", "HF→ONNX→INT8 转换脚本（空文件）"),
    ],
    "data_model": [
        ("data/audit_log.jsonl", "审计日志（目录不存在）"),
        ("models/distilbert-ner-int8/model.onnx", "ONNX 模型权重（缺失）"),
    ],
    "docs": [
        ("README.md", "项目说明"),
        ("AGENTS.md", "Agent 工作指南"),
        (".gitignore", "Git 忽略规则（缺失）"),
    ],
}

# ============ 工具函数 ============
def check_file(path: Path) -> dict:
    """检查单个文件状态并提取元数据"""
    status = {"exists": False, "size_bytes": 0, "mtime": None, "classes": [], "functions": []}
    
    if not path.exists():
        return status
    
    status["exists"] = True
    status["size_bytes"] = path.stat().st_size
    status["mtime"] = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    
    # 对 Python 文件提取类名和函数名
    if path.suffix == ".py":
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    status["classes"].append(node.name)
                elif isinstance(node, ast.FunctionDef):
                    status["functions"].append(node.name)
        except Exception as e:
            status["parse_error"] = str(e)
    
    return status

def format_size(size: int) -> str:
    if size < 1024:
        return f"{size}B"
    elif size < 1024 * 1024:
        return f"{size/1024:.1f}KB"
    else:
        return f"{size/(1024*1024):.1f}MB"

# ============ 主逻辑 ============
def main():
    print("# Compvisec 项目状态检查报告\n")
    print(f"**检查时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"**项目根目录**: {PROJECT_ROOT.resolve()}\n")
    
    # 1. 文件清单扫描
    for category, items in FILE_MANIFEST.items():
        print(f"## {category.upper().replace('_', ' ')}\n")
        for rel_path, description in items:
            path = PROJECT_ROOT / rel_path
            st = check_file(path)
            exist_mark = "✅" if st["exists"] else "❌ MISSING"
            size_str = format_size(st["size_bytes"]) if st["exists"] else "-"
            mtime_str = st["mtime"] if st["mtime"] else "-"
            status_icon = ""
            if st["exists"]:
                if st["size_bytes"] == 0:
                    status_icon = "🔴 空文件"
                elif st["size_bytes"] < 2048 and category not in ["docs"]:
                    status_icon = "🟡 骨架/待完善"
                else:
                    status_icon = "🟢 有内容"
            print(f"- `{rel_path}` {exist_mark} | {size_str} | {mtime_str} | {status_icon}")
            print(f"  - {description}")
            if st.get("classes"):
                print(f"  - Classes: {', '.join(st['classes'])}")
            if st.get("functions"):
                funcs = st["functions"][:8]
                suffix = " ..." if len(st["functions"]) > 8 else ""
                print(f"  - Functions: {', '.join(funcs)}{suffix}")
            if "parse_error" in st:
                print(f"  - ⚠️ Parse Error: {st['parse_error']}")
        print()
    
    # 2. 目录级检查
    print("## 目录结构检查\n")
    required_dirs = ["data", "engine/detectors", "extension/rules"]
    for d in required_dirs:
        path = PROJECT_ROOT / d
        exists = path.exists() and path.is_dir()
        mark = "✅" if exists else "❌"
        print(f"- `{d}/` {mark}")
    print()
    
    # 3. 阻塞点 / 已知 Bug 扫描
    print("## 阻塞点与已知问题扫描\n")
    
    issues = []
    
    # 3.1 pipeline.py 导入路径错位
    pipeline_path = PROJECT_ROOT / "pipeline.py"
    if pipeline_path.exists():
        content = pipeline_path.read_text(encoding="utf-8")
        if "engine.risk_scorer" in content:
            issues.append("🔴 `pipeline.py` 导入 `engine.risk_scorer`，实际文件名为 `engine/risk_estimator.py`")
        if "engine.suggestion_generator" in content:
            issues.append("🔴 `pipeline.py` 导入 `engine.suggestion_generator`，实际文件名为 `engine/suggestion_gen.py`")
    
    # 3.2 PIIEntity 字段名不匹配（.label vs .type）
    pii_label_files = []
    for py_file in PROJECT_ROOT.rglob("*.py"):
        rel = py_file.relative_to(PROJECT_ROOT).as_posix()
        if "__pycache__" in rel:
            continue
        content = py_file.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"e\.label\b|entity\.label\b", content):
            pii_label_files.append(rel)
    if pii_label_files:
        issues.append(f"🟡 以下文件使用 `entity.label` / `e.label`，但 `PIIEntity` 字段为 `type`: {', '.join(pii_label_files)}")
    
    # 3.3 RiskAssessment 字段名不匹配
    ra_path = PROJECT_ROOT / "engine/risk_estimator.py"
    if ra_path.exists():
        content = ra_path.read_text(encoding="utf-8")
        if "risk_assessment.level" in content:
            issues.append("🟡 `engine/risk_estimator.py` 使用 `risk_assessment.level`，但 `RiskAssessment` 字段为 `risk_level`")
    
    # 3.4 compliance_engine rules_dir
    ce_path = PROJECT_ROOT / "engine/compliance_engine.py"
    if ce_path.exists():
        content = ce_path.read_text(encoding="utf-8")
        if 'rules_dir: str = "rules/"' in content:
            issues.append('🟡 `engine/compliance_engine.py` 默认 `rules_dir="rules/"`，实际规则在 `shared/regulations/`')
    
    # 3.5 config.yaml
    cfg_path = PROJECT_ROOT / "config.yaml"
    if not cfg_path.exists() or cfg_path.stat().st_size == 0:
        issues.append("🔴 `config.yaml` 为空或缺失，全局配置未定义")
    
    # 3.6 data 目录
    data_dir = PROJECT_ROOT / "data"
    if not data_dir.exists():
        issues.append("🔴 `data/` 目录缺失，审计日志无法写入")
    
    # 3.7 model
    model_path = PROJECT_ROOT / "models/distilbert-ner-int8/model.onnx"
    if not model_path.exists():
        issues.append("🔴 ONNX 模型 `models/distilbert-ner-int8/model.onnx` 缺失")
    
    # 3.8 .gitignore
    gitignore_path = PROJECT_ROOT / ".gitignore"
    if not gitignore_path.exists():
        issues.append("🟡 `.gitignore` 缺失，建议添加 data/ / models/*.onnx / __pycache__")
    
    # 3.9 extension popup.js
    popup_js_path = PROJECT_ROOT / "extension/popup.js"
    if not popup_js_path.exists():
        issues.append("🔴 `extension/popup.js` 缺失")
    
    if not issues:
        print("- ✅ 未发现明显阻塞点")
    else:
        for issue in issues:
            print(f"- {issue}")
    print()
    
    # 4. 统计摘要
    print("## 统计摘要\n")
    total_py = list(PROJECT_ROOT.rglob("*.py"))
    total_py = [f for f in total_py if "__pycache__" not in f.as_posix()]
    print(f"- Python 文件总数: {len(total_py)}")
    total_lines = sum(len(f.read_text(encoding="utf-8", errors="ignore").splitlines()) for f in total_py)
    print(f"- Python 代码总行数: {total_lines}")
    empty_files = [f for f in total_py if f.stat().st_size == 0]
    print(f"- 空 Python 文件: {len(empty_files)}")
    js_files = list(PROJECT_ROOT.rglob("*.js"))
    js_files = [f for f in js_files if "node_modules" not in f.as_posix()]
    empty_js = [f for f in js_files if f.stat().st_size == 0]
    print(f"- JS 文件总数: {len(js_files)}，其中空文件: {len(empty_js)}")
    print()
    
    print("---")
    print("\n**提示**: 运行 `python pipeline.py --text \"test\" --jurisdiction us-ccpa` 进行端到端验证。")

if __name__ == "__main__":
    main()
