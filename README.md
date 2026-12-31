# Adaptive Writing Tutor · 自适应英语写作辅导系统

**TutorAgent v0.38** 面向初高中英语写作。学生从审题、起草走到独立重写，系统在每次修改后核对原文，选择一个值得练习的问题，按学生当前需要给出提示。

[界面示例](#一次修改如何发生) · [技术架构](docs/ARCHITECTURE.md) · [离线体验](#离线体验) · [本地启动与测试](docs/SETUP.md)

## 一次修改如何发生

> My friend **bring** a notebook to record how much each plant has grown.

在引导模式下，系统可以先标出 `bring`，再问学生「带笔记本的是一个人还是两个人？一般现在时里，动词要怎样和主语搭配？」学生提交新稿后，系统重新定位并核验这处修改。**这一次改对了，能否独立掌握还需要下一次作答来验证。**

![语法修改工作区，左侧是写作阶段，中间高亮原文并给出提示，右侧展示主谓一致在语法图谱中的位置](docs/assets/tutor-v038-workspace.png)

*当前 React 工作区截图，使用自编作文和模拟接口响应。独立写作模式会隐藏教学提示。*

## 核心设计

| 工程问题 | 实现方式 | 代码入口 |
| --- | --- | --- |
| 改一句话，需要重新检查哪些内容？ | 为草稿保存不可变快照。语法按受影响的句子重检，内容、结构和语言表达在正文变化时保留全文上下文。 | [差异对齐](backend/app/tutor/alignment.py) · [诊断图](backend/app/tutor/diagnosis_graph.py) |
| 如何避免模型引用错误的原文？ | 校验草稿版本、引文和偏移。无法定位的建议保留为待核实，分支失败时界面显示覆盖情况。 | [语法校验](backend/app/tutor/grammar_corrections.py) · [评分量表](backend/app/tutor/writing_rubric.py) |
| 如何把诊断变成可执行的提示？ | 规则选择当前问题和提示等级。教学 Agent 在预算内查阅材料或反馈案例，审核器检查提示是否过强、是否代写。 | [教学策略](backend/app/services/pedagogy/policy.py) · [检索](backend/app/tutor/retrieval.py) · [审核](backend/app/agents/evaluator.py) |
| 如何区分本次表现与长期能力？ | 只采纳可核验的独立作答证据。用 BKT 跟踪技能掌握度，用 EMA 汇总可比较的能力观测。撤销误判后可重算。 | [证据与重放](backend/app/tutor/evidence.py) · [先修路径](backend/app/services/knowledge_graph/path.py) |
| 刷新页面或后台任务中断怎么办？ | FastAPI 返回任务 ID，PostgreSQL 保存进度和调用预算。工作进程用租约接管过期任务，重复提交按请求 ID 去重。 | [任务队列](backend/app/tutor/jobs.py) · [前端恢复](frontend/src/App.tsx) |

**技术栈**　Python · FastAPI · LangGraph · SQLAlchemy · PostgreSQL / pgvector · Redis · React · TypeScript

## 离线体验

用 Python 3.12+ 在仓库根目录运行。安装依赖后，以下示例和 47 项测试无需模型密钥、数据库或外部语料。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q tests/test_grammar_corrections.py tests/test_diagnosis_benchmark.py tests/test_prompt_matching.py
```

下面的命令用规则检查 [17 条自编样例](tests/fixtures/diagnosis-controls-v1.jsonl)，再逐条核对诊断位置。首例 `She go to school.` 的报告应定位到 `go`，字符区间为 `[4, 6)`，问题类型为 `subject_verb_agreement`。

```bash
python scripts/experiments/diagnosis_rule_baseline.py \
  --cases tests/fixtures/diagnosis-controls-v1.jsonl --output reports/demo/reports.jsonl
python scripts/evaluate_diagnosis.py --cases tests/fixtures/diagnosis-controls-v1.jsonl \
  --reports reports/demo/reports.jsonl --output reports/demo/summary.json
head -n 1 reports/demo/reports.jsonl
```

这组样例中，规则基线精确定位了 9 处标注中的 6 处。它只检查基础语法规则。要体验四维诊断、引导修改和二稿复查，请按[部署与验证指南](docs/SETUP.md)启动完整应用。

## 验证范围

本次发布在隔离的 PostgreSQL + pgvector 环境中连续两轮通过 **471 项后端测试**，前端 **81 项测试**和生产构建通过。重点覆盖[修改范围与旧问题复核](tests/test_sentence_incremental.py)、[越权、重试与证据撤销](tests/test_v038.py)、[检索版本隔离](tests/test_v038_retrieval.py)和[页面状态恢复](frontend/src/App.test.tsx)。

模型调用使用测试替身，检索测试包含合成向量。教师评分校准、真实作文诊断准确率和长期学习效果仍需单独验证。

## 数据与许可

项目代码和自编示例采用 [MIT 许可证](LICENSE)。仓库中的 [Tatoeba 句子](data/processed/tatoeba_sample.jsonl)逐条署名并沿用 CC BY 2.0 FR，[MRBench / MathDial 样例](data/processed/MRBENCH_LICENSE.md)沿用各自许可。LEAF 案例库与 Write & Improve 语料需自行取得使用授权，仓库不分发这些原文、学生记录或模型凭据。
