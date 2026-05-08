<!-- From: f:\CCC\Compvisec\AGENTS.md -->
# Compvisec — Agent 工作指南

> 本项目是 **Compvisec**：一个端侧隐私合规风险检测引擎（ROSIE Pipeline），附带浏览器插件前端。
> 标语：Visualize your compliance risks.

---

## 1. 项目架构

### 1.1 真实目录结构（截至 2026-05-08）

```
├── .github/workflows/            # CI/CD（当前为空框架）
├── .vscode/
│   └── settings.json             # ✅ 135 B
├── benchmark/
│   ├── eval_pii_masking_300k.py  # 🟡 1.3 KB，评估骨架（偏移对齐与 F1 计算 TODO）
│   ├── latency.py                # 🟡 0.5 KB，延迟测试骨架（NotImplementedError）
│   └── jurisdiction_eval.py      # 🔴 39 B，仅文件头注释
├── data/                         # ❌ 缺失（运行时数据目录未创建）
├── engine/
│   ├── __init__.py               # ✅ 5.0 KB，PIIType / RiskLevel / PIIEntity / PipelineResult / 注册表初始化
│   ├── base.py                   # ✅ 2.8 KB，BaseDetector 抽象基类与全局注册表
│   ├── decoder.py                # ✅ 7.9 KB，BIOViterbiDecoder（BIO 标签合法性约束，字符级偏移输出）
│   ├── ner.py                    # ✅ 10.3 KB，SpacyNERDetector + CombinedExplicitDetector（旧 L1，已注册 "spacy"）
│   ├── onnx_ner.py               # 🟡 8.1 KB，ONNXNER + ONNXDetector（predict 为 MOCK，待接入真实推理）
│   ├── ner_bridge.py             # 🟡 4.8 KB，CombinedDetector 骨架（Explicit + Neural，Neural 为 MOCK）
│   ├── risk_estimator.py         # 🟡 9.1 KB，LeakageRiskEstimator + UnifiedRiskScorer
│   ├── compliance_engine.py      # 🟡 7.5 KB，ComplianceRuleEngine（YAML 法域规则）
│   ├── audit_logger.py           # 🟡 0.8 KB，AuditLogger（SHA-256 哈希链 TODO）
│   ├── suggestion_gen.py         # ✅ 4.2 KB，RuleBasedSuggestionGenerator
│   ├── context_collector.py      # ✅ 7.2 KB，ContextCollector（L0 语言检测 / 法域推断 / 历史缓冲）
│   └── detectors/                # ❌ 目录缺失（目标架构中的可插拔 L1 封装层）
├── extension/
│   ├── manifest.json             # ✅ 293 B，Manifest V3（已含 host_permissions: localhost:8848）
│   ├── cnotent.js                # 🟡 1.4 KB，基础 input 监听框架（注：文件名拼写为 cnotent.js）
│   ├── background.js             # 🔴 0 B，Service Worker（空）
│   ├── popup.html                # 🔴 0 B，弹窗 HTML（空）
│   ├── popup.js                  # ❌ 缺失
│   ├── styles.css                # 🔴 0 B，样式表（空）
│   └── rules/
│       └── explicit_rules.js     # 🔴 0 B，插件层纯 JS 规则库（空）
├── models/
│   └── distilbert-ner-int8/
│       └── model.onnx            # ❌ 缺失（需 scripts/convert_onnx.py 生成）
├── scripts/
│   └── convert_onnx.py           # 🔴 0 B，转换脚本（空）
├── shared/
│   ├── data/
│   │   ├── detection_eval.json   # 379 B
│   │   ├── enron_subset.jsonl    # 36.8 KB
│   │   ├── enron_subset.py       # 2.9 KB
│   │   ├── pii_dataset.py        # 19.9 KB
│   │   └── pii_test.jsonl        # 121.5 KB
│   └── regulations/
│       ├── cn.yaml               # ✅ 1.9 KB
│       ├── eu.yaml               # ✅ 1.9 KB
│       ├── us.yaml               # ✅ 2.1 KB
│       ├── jp.yaml               # ✅ 1.7 KB
│       ├── kor.yaml              # ✅ 2.0 KB
│       └── sing.yaml             # ✅ 1.6 KB
├── config.yaml                   # 🔴 0 B，全局配置（空）
├── requirements.txt              # ✅ 145 B，Python 依赖
├── pipeline.py                   # 🟡 8.2 KB，RosiePipeline CLI 主编排（存在导入路径错位）
├── api_server.py                 # 🟡 2.2 KB，FastAPI 入口（/api/analyze / /health）
├── check_status.py               # ✅ 10.2 KB，项目状态检查脚本
├── AGENTS.md                     # 本文档
├── README.md                     # ✅ 2.1 KB
└── .gitignore                    # ❌ 缺失
```

### 1.2 ROSIE Pipeline 层级（L0–L7）

| 层级 | 模块 | 职责 | 状态 |
|------|------|------|------|
| L0 | `ContextCollector` | 推断用户辖区（语言→法域映射），管理对话历史缓冲区（默认 10 条） | ✅ 完整 |
| L1 | `SpacyDetector` (`engine/ner.py`) / `ONNXDetector` (`engine/onnx_ner.py`) / `CombinedDetector` (`engine/ner_bridge.py`) | 显式 PII 实体识别 | 🟡 ONNX 为 MOCK；SpacyDetector 完整；ner_bridge.py 为独立骨架 |
| L1-注册表 | `BaseDetector` + `register_detector` (`engine/base.py`) | 可插拔检测器注册表 | ✅ 完整 |
| L2 | （当前未独立实现） | 话题分类 + 风格异常检测 | ⚪ 未实现 |
| L3 | `LeakageRiskEstimator` (`engine/risk_estimator.py`) | 基于规则/统计的泄露风险估计 | 🟡 含多轮累积逻辑，待精简为单轮密度 + 具体程度 |
| L4 | `ComplianceRuleEngine` (`engine/compliance_engine.py`) | 加载 `shared/regulations/*.yaml`，执行法域特定合规规则 | 🟡 默认 `rules_dir="rules/"`，需通过参数覆盖为 `"shared/regulations/"` |
| L5 | `UnifiedRiskScorer` (`engine/risk_estimator.py`) | 综合 PII、语义、泄露、策略分数输出统一风险评分与等级 | 🟡 字段名 `.level` 与 `RiskAssessment.risk_level` 不匹配，需修复 |
| L6 | `RuleBasedSuggestionGenerator` (`engine/suggestion_gen.py`) | 生成改写建议与摘要 | ✅ 完整 |
| L7 | `AuditLogger` (`engine/audit_logger.py`) | 输出脱敏审计记录到 `data/audit_log.jsonl`（不记录原始文本） | 🟡 SHA-256 哈希链 TODO |
| CLI/API | `pipeline.py` / `api_server.py` | CLI 入口与 FastAPI 服务 | 🟡 `pipeline.py` 存在导入路径错位，修复前无法直接运行 |

### 1.3 核心数据类型（`engine/__init__.py`）

- **`PIIType`**（枚举）：`email`, `phone`, `ssn`, `credit_card`, `person`, `address`, `date_of_birth`, `ip_address`, `passport`, `health_condition`, `organization`, `other`
- **`RiskLevel`**（枚举）：`SAFE=0`, `LOW=1`, `MEDIUM=2`, `HIGH=3`
- **`ActionType`**（枚举）：`pass`, `auto_redact`, `warn_user`, `block`
- **`PIIEntity`**：文本(`text`)、类型(`type`)、起止位置(`start`/`end`)、置信度(`confidence`)、来源(`source`)
- **`TopicResult`**：标签 + 置信度
- **`RiskAssessment`**：风险等级(`risk_level`)、动作(`action`)、风险分数(`risk_score`)、原因列表(`reasons`)、命中规则列表(`hit_rules`)、建议列表(`suggestions`)
- **`PipelineResult`** / **`FullPipelineResult`**：完整输出结构

> ⚠️ **注意**：`PIIEntity` 的字段名为 `type`（不是 `label`），`RiskAssessment` 的字段名为 `risk_level`（不是 `level`）。多处旧代码尚未同步此命名，详见第 2 节。

---

## 2. 当前已知问题与阻塞点（关键）

> 以下问题由 `check_status.py` 自动扫描发现，修复前 Pipeline 可能无法端到端运行。

### 2.1 导入路径错位
- **位置**：`pipeline.py`
- **问题**：导入 `engine.risk_scorer` 与 `engine.suggestion_generator`，但实际文件名为 `engine/risk_estimator.py` 与 `engine/suggestion_gen.py`。
- **影响**：直接运行 `python pipeline.py` 会触发 `ModuleNotFoundError`。
- **修复**：将 `pipeline.py` 中的导入语句改为：
  ```python
  from engine.risk_estimator import UnifiedRiskScorer
  from engine.suggestion_gen import RuleBasedSuggestionGenerator
  ```

### 2.2 PIIEntity 字段名不一致
- **位置**：`engine/compliance_engine.py`、`engine/risk_estimator.py`、`engine/suggestion_gen.py`
- **问题**：大量使用了 `entity.label` / `e.label`，但 `PIIEntity` 的数据字段为 `type: PIIType`。
- **影响**：运行时会抛出 `AttributeError: 'PIIEntity' object has no attribute 'label'`。
- **修复**：将所有业务代码中的 `entity.label` 替换为 `entity.type`，并相应调整属性访问方式（如 `entity.label.value` → `entity.type.value`）。

### 2.3 RiskAssessment 字段名不一致
- **位置**：`engine/risk_estimator.py` 中的 `UnifiedRiskScorer._compute_policy_score()`
- **问题**：使用了 `risk_assessment.level`，但 `RiskAssessment` 的字段为 `risk_level`。
- **影响**：调用该方法时会抛出 `AttributeError`。
- **修复**：改为 `risk_assessment.risk_level`。

### 2.4 ComplianceRuleEngine 默认规则目录
- **位置**：`engine/compliance_engine.py`
- **问题**：`__init__` 默认 `rules_dir="rules/"`，而实际规则文件存放在 `shared/regulations/`。
- **影响**：若单独实例化 `ComplianceRuleEngine()` 而不传参，会找不到规则文件。
- **修复**：`RosiePipeline` 已正确传入 `rules_dir="shared/regulations/"`，但建议将 `ComplianceRuleEngine` 的默认值也改为 `"shared/regulations/"` 以保持一致性。

### 2.5 缺失目录与文件
| 路径 | 状态 | 说明 |
|------|------|------|
| `data/` | ❌ 缺失 | 审计日志无法写入，需 `mkdir data` |
| `engine/detectors/` | ❌ 缺失 | 目标架构中的可插拔 L1 封装层尚未创建 |
| `.gitignore` | ❌ 缺失 | 需添加 `data/`、`models/*.onnx`、`__pycache__`、`.venv` 等 |
| `config.yaml` | 🔴 0 B | 全局配置未定义 |
| `models/distilbert-ner-int8/model.onnx` | ❌ 缺失 | ONNX 推理路径无法加载真实模型 |
| `extension/popup.js` | ❌ 缺失 | 弹窗逻辑缺失 |
| `extension/background.js` | 🔴 0 B | Service Worker 空文件 |
| `extension/styles.css` | 🔴 0 B | 样式表空文件 |
| `extension/rules/explicit_rules.js` | 🔴 0 B | 插件层规则库空文件 |
| `scripts/convert_onnx.py` | 🔴 0 B | 模型转换脚本空文件 |

---

## 3. 开发规范

### 3.1 Python 环境

- 使用 **Python 3.10+**
- 关键依赖：`spacy`（NER）、`pyyaml`（规则配置）、`langdetect`（语言检测）、`onnxruntime`（ONNX 推理）、`fastapi`（API 服务）
- 安装依赖：`pip install -r requirements.txt`
- 运行主 Pipeline（需先修复 2.1 导入错位）：`python pipeline.py --text "your prompt" --jurisdiction eu-gdpr`

### 3.2 Git 工作流

- **`main`**：稳定版本，仅合并通过审查的功能分支，成熟后打 Tag
- **`develop/*`**：开发集成分支，整合所有功能/实验成果
- **`feature/模块-功能`**：功能开发分支，基于 `develop` 切出
- **`bugfix/*`**：Bug 修复分支
- **`exp/实验名-日期ID`**：实验性分支，不影响主分支

标准开发流程：
1. `git checkout develop && git pull origin develop`
2. 基于 `develop` 新建分支
3. 小步频繁提交
4. 推送到远程并发起 PR，经 Code Review 后合并到 `develop`
5. 版本成熟时，`develop` → `main`，打 Tag 发布

### 3.3 Commit 信息规范

格式：`<type>(<scope>): <description>`

| Type | 含义 |
|------|------|
| `feat` | 新功能，例：`feat(engine): 新增多法域风险检测` |
| `fix` | 修复 bug |
| `docs` | 文档变更 |
| `style` | 代码格式（不影响功能） |
| `refactor` | 代码重构（不影响功能） |
| `test` | 添加测试 |
| `chore` | 其他变更（构建过程或辅助工具） |

### 3.4 大文件管理

- 使用 **Git LFS** 管理大文件（`.bin`, `.pt`, `.onnx` 等）
- 安装：`git lfs install`
- 跟踪：`git lfs track "*.bin"`
- 提交后需一并提交 `.gitattributes`

---

## 4. 代码风格与约定

- **注释语言**：核心模块使用中文注释（项目现状），保持风格一致。
- **类型注解**：函数参数与返回值尽量使用 `typing` 注解。
- **数据类**：配置与结果对象优先使用 `@dataclass`。
- **路径引用**：规则目录默认 `"shared/regulations/"`，审计日志默认 `"data/audit_log.jsonl"`。
- **隐私保护**：审计日志**禁止**记录原始文本，仅记录哈希与元数据。

---

## 5. 测试与验证

- **状态检查**：运行根目录 `python check_status.py` 可自动生成 Markdown 状态报告。
- **端到端验证**：修改 `engine/` 内任何模块后，建议运行根目录 `pipeline.py` 进行端到端验证（需先修复第 2 节中的导入与字段名错位）：
  ```bash
  python pipeline.py --text "测试文本包含 email@example.com 和 123-45-6789" --jurisdiction us-ccpa
  ```
- **新增法域规则验证**：如果有新增法域规则，需验证 YAML 格式正确且 `ComplianceRuleEngine` 能正常加载。

---

## 6. 扩展指南

### 6.1 新增法域规则

1. 在 `shared/regulations/` 新增 `{jurisdiction}.yaml`
2. 文件需包含 `jurisdiction` 字段与规则列表
3. `ComplianceRuleEngine` 会自动加载（需传入正确的 `rules_dir`）

### 6.2 新增 PII 类型

1. 在 `engine/__init__.py` 的 `PIIType` 枚举中新增类型
2. 在 `engine/ner.py` 的 `SPACY_LABEL_MAP` 或检测逻辑中补充映射
3. 在 `engine/risk_estimator.py` 的 `SENSITIVITY_WEIGHTS` 中补充敏感权重
4. 在 `engine/suggestion_gen.py` 的 `PLACEHOLDER_MAP` 中补充占位符

### 6.3 修改 Pipeline 流程

- 主编排逻辑在 `pipeline.py` 的 `RosiePipeline.process_sentence()` 中
- 保持 L0→L1→L3→L4→L5→L6→L7 的调用顺序，除非有明确的架构调整需求
- 修改后同步更新本文档的"层级职责"表

---

## 7. 常见问题

- **`rules/` 与 `shared/regulations/` 的区别？**
  - `engine/compliance_engine.py` 的默认参数为 `rules_dir="rules/"`，但项目实际规则存放在 `shared/regulations/`。`RosiePipeline` 在初始化时已正确传入 `"shared/regulations/"`。建议后续将 `ComplianceRuleEngine` 的默认值也统一为 `"shared/regulations/"`。
- **为什么 `pipeline.py` 在根目录？**
  - 它是 CLI 入口与端到端演示脚本，直接导入 `engine` 包运行。
- **`engine/ner.py` 与 `engine/ner_bridge.py` 的区别？**
  - `engine/ner.py` 是旧版 L1 实现（SpacyNERDetector + CombinedExplicitDetector + SpacyDetector），已注册到全局注册表（`"spacy"`）。
  - `engine/ner_bridge.py` 是新版重构骨架（ExplicitDetector + NeuralNER + CombinedDetector），NeuralNER 的 `predict()` 仍为 MOCK，尚未替代旧版。
- **为什么 `extension/cnotent.js` 文件名拼写奇怪？**
  - 当前文件系统上的实际文件名即为 `cnotent.js`（非 `content.js`）。Extension 的 `manifest.json` 中引用的也是 `content_scripts` 配置，但文件实体名需与 manifest 中的 `js` 字段保持一致。若后续重命名，需同步修改 manifest。
- **Extension 前端进度？**
  - `manifest.json` 与 `cnotent.js` 已有基础框架，但 `background.js`、`popup.html`、`popup.js`、`styles.css` 及 `rules/explicit_rules.js` 均为空或缺失，尚未具备完整功能。

---

> 最后更新：2026-05-08
