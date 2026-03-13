# Compvisec

Visualize your compliance risks

## 项目目录结构

- extension/ # 浏览器插件（用于前端交互）
- engine/ # 合规风险检测引擎（端侧推理/模型量化）
- rules/ # 多法域风险合规检测配置
- datasets/ # 实验数据集（训练/测试样本，Git LFS管理）
- experiments/ # 实验代码与结果（按日期/实验ID归档）
- docs/ # 项目文档（设计文档，会议记录，周报，ADR）
- scripts/ # 训练/数据处理/部署脚本
- shared/ # 共享类型定义、通信协议、公共工具
- tests/ # 单元测试/集成测试

## Git 工作模式

- 主分支（main）：稳定版本，仅合并通过的功能分支。
- 功能分支（develop/*）：开发集成分支，整合所有功能/实验成果。
- 功能开发分支（feature/*）：用于开发新功能，命名规范`feature/模块-功能`。
- 修复分支（bugfix/*）：用于修复bug。
- 实验分支（exp/*）：用于实验性开发，命名规范`exp/实验名-日期ID`，不影响主分支。

## 开发流程

1. 同步代码：每次开发前从`develop`拉取最新代码，`git checkout develop && git pull origin develop`；
2. 创建分支：基于`develop`新建功能/实验分支；
3. 开发提交：按规范提交代码，频繁小步提交；
4. 推送合并：推送到远程后发起PR，经代码审查后合并到`develop`分支;
5. 当版本成熟时，将`develop`分支合并到`main`分支，发布新的稳定版本打Tag。

## Commit信息规范

- 格式：`<type>(<scope>): <description>`
- 类型：
  - `feat`：新功能,例`feat(engine): 新增多法域风险检测`
  - `fix`：修复bug
  - `docs`：文档变更,例`docs: add architecture design`
  - `style`：代码格式（不影响功能）
  - `refactor`：代码重构（不影响功能）
  - `test`：添加测试
  - `chore`：其他变更（构建过程或辅助工具）
- 使用Git LFS管理大文件（.bin,.pt,.onnx等）
  - 安装Git LFS：`git lfs install`
  - 跟踪大文件：`git lfs track "*.bin"`
  - 提交大文件：`git add .gitattributes`
