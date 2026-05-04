# Compvisec — Agent 工作指南

> 本项目是 **Compvisec**：一个端侧隐私合规风险检测引擎（ROSIE Pipeline），附带浏览器插件前端。
> 标语：Visualize your compliance risks.

---

## 1. 项目架构

### 1.1 目录结构

```
├── extension/          # 浏览器插件（前端交互，当前为空框架）
├── engine/             # 合规风险检测引擎（核心 Python 代码）
│   ├── __init__.py     # 核心数据类型定义（PIIEntity、RiskAssessment、PipelineResult 等）
│   ├── ner.py          # L1: 显式 PII 检测（spaCy NER + regex）
│   ├── topic.py        # L2: 话题分类器
│   ├── stylometric.py  # L2: 风格编码器 / 异常检测
│   ├── risk_assessor.py# L3+L5: 泄露风险估计 + 统一风险评分
│   ├── assessor.py     # L4: 地域合规规则引擎（加载 YAML 规则）
│   ├── suggestion_gen.py # L6: 基于规则的改写建议生成
│   └── rule_based.py   # 辅助规则逻辑
├── shared/             # 共享资源：类型定义、协议、法规规则、数据集、实验配置
│   ├── regulations/    # YAML 格式的多法域合规规则
│   ├── data/           # 数据集（Enron 子集、PII 测试集等）
│   ├── proto/          # 通信协议定义
│   └── experiment/     # 实验配置与归档
├── data/               # 运行时数据（审计日志 audit_log.jsonl）
├── docs/               # 项目文档：ADR、周报、设计文档
├── pipeline.py         # 根目录主入口：ROSIE Pipeline（L0→L7 完整编排）
└── README.md           # 人类可读的项目说明与 Git 工作流
```

### 1.2 ROSIE Pipeline 层级（L0–L7）

| 层级 | 模块 | 职责 |
|------|------|------|
| L0 | `ContextCollector` | 推断用户辖区（语言→法域映射），管理对话历史缓冲区（默认 10 条） |
| L1 | `CombinedExplicitDetector` / `SpacyNERDetector` | 显式 PII 实体识别（邮箱、电话、SSN、信用卡、人名、地址等） |
| L2 | `TopicClassifier` + `StyleEncoder` | 话题分类 + 风格异常检测 |
| L3 | `LeakageRiskEstimator` | 基于规则/统计的泄露风险估计（无 LLM） |
| L4 | `ComplianceRuleEngine` | 加载 `shared/regulations/*.yaml`，执行法域特定合规规则 |
| L5 | `UnifiedRiskScorer` | 综合 PII、语义、泄露、策略分数输出统一风险评分与等级 |
| L6 | `RuleBasedSuggestionGenerator` | 生成改写建议与摘要 |
| L7 | `AuditLogger` | 输出脱敏审计记录到 `data/audit_log.jsonl`（不记录原始文本） |

### 1.3 核心数据类型（`engine/__init__.py`）

- **`PIIType`**（枚举）：`email`, `phone`, `ssn`, `credit_card`, `person`, `address`, `date_of_birth`, `ip_address`, `passport`, `health_condition`, `other`
- **`RiskLevel`**（枚举）：`LOW=1`, `MEDIUM=2`, `HIGH=3`
- **`ActionType`**（枚举）：`pass`, `auto_redact`, `warn_user`, `block`
- **`PIIEntity`**：文本、类型、起止位置、置信度、来源
- **`TopicResult`**：标签 + 置信度
- **`RiskAssessment`**：风险等级、动作、原因列表、命中规则列表
- **`PipelineResult`** / **`FullPipelineResult`**：完整输出结构

---

## 2. 开发规范

### 2.1 Python 环境

- 使用 **Python 3.10+**
- 关键依赖：`spacy`（NER）、`pyyaml`（规则配置）、`langdetect`（语言检测）
- 运行主 Pipeline：`python pipeline.py --text "your prompt" --jurisdiction eu-gdpr`

### 2.2 Git 工作流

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

### 2.3 Commit 信息规范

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

### 2.4 大文件管理

- 使用 **Git LFS** 管理大文件（`.bin`, `.pt`, `.onnx` 等）
- 安装：`git lfs install`
- 跟踪：`git lfs track "*.bin"`
- 提交后需一并提交 `.gitattributes`

---

## 3. 代码风格与约定

- **注释语言**：核心模块使用中文注释（项目现状），保持风格一致。
- **类型注解**：函数参数与返回值尽量使用 `typing` 注解。
- **数据类**：配置与结果对象优先使用 `@dataclass`。
- **路径引用**：规则目录默认 `"shared/regulations/"`，审计日志默认 `"data/audit_log.jsonl"`。
- **隐私保护**：审计日志**禁止**记录原始文本，仅记录哈希与元数据。

---

## 4. 测试与验证

- 修改 `engine/` 内任何模块后，建议运行根目录 `pipeline.py` 进行端到端验证：
  ```bash
  python pipeline.py --text "测试文本包含 email@example.com 和 123-45-6789" --jurisdiction us-ccpa
  ```
- 如果有新增法域规则，需验证 YAML 格式正确且 `ComplianceRuleEngine` 能正常加载。

---

## 5. 扩展指南

### 5.1 新增法域规则

1. 在 `shared/regulations/` 新增 `{jurisdiction}.yaml`
2. 文件需包含 `jurisdiction` 字段与规则列表
3. `ComplianceRuleEngine` 会自动加载

### 5.2 新增 PII 类型

1. 在 `engine/__init__.py` 的 `PIIType` 枚举中新增类型
2. 在 `engine/ner.py` 的 `SPACY_LABEL_MAP` 或检测逻辑中补充映射
3. 在 `engine/risk_assessor.py` 的 `SENSITIVITY_WEIGHTS` 中补充敏感权重

### 5.3 修改 Pipeline 流程

- 主编排逻辑在 `pipeline.py` 的 `RosiePipeline.process()` 中
- 保持 L0→L7 的调用顺序，除非有明确的架构调整需求
- 修改后同步更新本文档的“层级职责”表

---

## 6. 常见问题

- **`rules/` 与 `shared/regulations/` 的区别？**
  - `README.md` 中提到的 `rules/` 是概念目录；实际代码中 `ComplianceRuleEngine` 默认加载的是 `shared/regulations/`（可在初始化时通过 `rules_dir` 参数覆盖）。
- **为什么 `pipeline.py` 在根目录？**
  - 它是 CLI 入口与端到端演示脚本，直接导入 `engine` 包运行。
- **extension/ 为空？**
  - 浏览器插件前端目前为空框架，后续迭代中填充。

---

> 最后更新：2026-05-01
