#!/usr/bin/env python3
"""
ROSIE 项目状态检查脚本
用法: python check_rosie_status.py
输出: Markdown 格式项目状态报告，直接粘贴给 Mentor 做进度对齐
"""

import os
import json
import ast
from pathlib import Path
from datetime import datetime

# ============ 配置 ============
PROJECT_ROOT = Path(".")
KEY_FILES = {
    "core_engine": [
        "engine/__init__.py",
        "engine/decoder.py",
        "engine/ner_bridge.py",
        "engine/onnx_ner.py",
        "engine/risk_estimator.py",
        "engine/compliance_engine.py",
        "engine/audit_logger.py",
        "pipeline.py",
    ],
    "api": ["api_server.py"],
    "benchmark": [
        "benchmark/eval_pii_masking_300k.py",
        "benchmark/latency.py",
    ],
    "scripts": ["scripts/convert_onnx.py"],
    "model": ["models/distilbert-ner-int8/model.onnx"],
    "config": ["config.yaml", "requirements.txt"],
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
    print("# ROSIE 项目状态检查报告\n")
    print(f"**检查时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"**项目根目录**: {PROJECT_ROOT.resolve()}\n")
    
    all_files_status = {}
    
    for category, files in KEY_FILES.items():
        print(f"## {category.upper()}\n")
        for rel_path in files:
            path = PROJECT_ROOT / rel_path
            st = check_file(path)
            all_files_status[rel_path] = st
            
            exist_mark = "✅" if st["exists"] else "❌ MISSING"
            size_str = format_size(st["size_bytes"]) if st["exists"] else "-"
            mtime_str = st["mtime"] if st["mtime"] else "-"
            
            print(f"- `{rel_path}` {exist_mark} | {size_str} | {mtime_str}")
            
            if st["exists"] and (st["classes"] or st["functions"]):
                if st["classes"]:
                    print(f"  - Classes: {', '.join(st['classes'])}")
                if st["functions"]:
                    # 只展示前 10 个函数，避免过长
                    funcs = st["functions"][:10]
                    suffix = " ..." if len(st["functions"]) > 10 else ""
                    print(f"  - Functions: {', '.join(funcs)}{suffix}")
            if "parse_error" in st:
                print(f"  - ⚠️ Parse Error: {st['parse_error']}")
        print()
    
    # 扫描其他可能存在的 Python 文件（未被 KEY_FILES 覆盖的）
    print("## 其他发现的 Python 文件\n")
    found_extra = False
    for py_file in sorted(PROJECT_ROOT.rglob("*.py")):
        rel = py_file.relative_to(PROJECT_ROOT).as_posix()
        if rel not in [f for files in KEY_FILES.values() for f in files]:
            # 排除常见虚拟环境目录
            if any(x in rel for x in [".venv", "venv", "__pycache__", "site-packages"]):
                continue
            found_extra = True
            st = check_file(py_file)
            print(f"- `{rel}` ({format_size(st['size_bytes'])})")
            if st["classes"]:
                print(f"  - Classes: {', '.join(st['classes'])}")
            if st["functions"]:
                funcs = st["functions"][:5]
                suffix = " ..." if len(st["functions"]) > 5 else ""
                print(f"  - Functions: {', '.join(funcs)}{suffix}")
    if not found_extra:
        print("- （无）")
    print()
    
    # 模型文件特殊检查
    print("## 模型文件检查\n")
    model_path = PROJECT_ROOT / "models/distilbert-ner-int8/model.onnx"
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"- `model.onnx` 大小: {size_mb:.2f} MB (目标: <100MB)")
        print(f"  - 状态: {'✅ 符合' if size_mb < 100 else '⚠️ 超标'}")
    else:
        print("- ❌ `model.onnx` 未找到")
    print()
    
    # 阻塞点快速检查
    print("## 阻塞点快速检查\n")
    checks = [
        ("精确字符偏移对齐", "engine/onnx_ner.py", "offset"),
        ("CombinedDetector 联调", "engine/ner_bridge.py", "CombinedDetector|merge|dedup"),
        ("延迟验证脚本", "benchmark/latency.py", None),
        ("评估脚本完整度", "benchmark/eval_pii_masking_300k.py", "convert_to_bioes|f1|span"),
        ("迎合性检测", "engine/risk_estimator.py", "sycophancy|Agarwal|迎合"),
        ("哈希链审计", "engine/audit_logger.py", "sha256|prev_hash|hash_chain"),
    ]
    
    for name, file, keywords in checks:
        path = PROJECT_ROOT / file
        if not path.exists():
            print(f"- ❌ {name}: 文件 `{file}` 不存在")
            continue
        
        content = path.read_text(encoding="utf-8", errors="ignore")
        if keywords:
            import re
            pattern = re.compile(keywords, re.IGNORECASE)
            found = bool(pattern.search(content))
            mark = "🔶 疑似未实现（关键词未命中）" if not found else "✅ 已发现相关代码"
            print(f"- {mark} {name}: `{file}`")
        else:
            print(f"- ✅ {name}: `{file}` 存在（需人工确认逻辑完整性）")
    
    print("\n---")
    print("\n**请复制以上完整输出粘贴给 Mentor 做进度对齐。**")

if __name__ == "__main__":
    main()