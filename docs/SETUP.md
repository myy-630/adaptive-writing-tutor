# 本地启动与验证

[项目首页](../README.md) · [技术架构](ARCHITECTURE.md)

只想试一下诊断规则时，按[离线体验](../README.md#离线体验)运行即可。完整应用需要 PostgreSQL、pgvector 和可用的模型服务。下面的命令适用于 macOS 或 Linux，假设当前目录是仓库根目录。

## 启动应用

本次验证环境使用 Python 3.14、Node.js 24、PostgreSQL 18 和 pgvector。Python 最低版本为 3.12。先启动 PostgreSQL，确认服务器已安装 pgvector，并为应用准备能在目标库创建扩展的数据库角色。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp -n .env.example .env
createdb adaptive_writing_tutor
```

如果目标数据库已存在，跳过建库命令。在本机 `.env` 中配置以下选项。

| 选项 | 用途 |
| --- | --- |
| `DATABASE_URL` | 指向应用专用 PostgreSQL 数据库。默认连接本机 5432 端口，使用当前用户。 |
| `MODEL_PROVIDER` | 默认 `deepseek`，需设置 `DEEPSEEK_API_KEY` 和账号可用的 `DEEPSEEK_MODEL`。也可选 `openai`、`bailian` 或 `n5k`。各自的密钥、模型和端点变量见[配置模板](../.env.example)。 |
| `TEACHING_MODE` | 初次体验可用 `evidence_guided`，直接依据当前稿件生成引导。默认 `case_rag` 可使用另行发布的反馈案例。 |
| `REDIS_URL` | 选填。也可用 `RETRIEVAL_CACHE_ENABLED=false` 关闭缓存。 |
| `GENERATION_TOKENIZER_PATH` | 选填。提供与生成模型匹配的 tokenizer JSON。缺省时使用保守的 UTF-8 字节上界估算输入预算。 |

在线诊断会将相关题目与作文内容交给所配置的模型服务，也可能产生费用。试用时请使用自编文本。密钥只放在服务端，避免写入前端变量或提交到 Git。

### 后端

```bash
alembic upgrade head
python scripts/seed_grammar_graph.py
python scripts/seed_pilot_exercises.py
python scripts/import_tatoeba_sample.py
python scripts/seed_demo_resources.py
python scripts/publish_tutor_corpus.py publish-resources --version resources-v038-1 --download-model
uvicorn app.api.main:app --reload
```

首次发布会下载 BGE-base，生成 768 维向量并写入 pgvector。已缓存模型时可省略 `--download-model`。语料版本不可变，更新内容时请换用新版本名。演示素材入库后仍须满足发布审核条件。

打开 [API 文档](http://127.0.0.1:8000/docs) 查看接口。[进程检查](http://127.0.0.1:8000/health/live)和[数据库检查](http://127.0.0.1:8000/health/ready)分别验证进程和数据库连接。模型凭据与语料可用性需要单独确认。

### 前端

在另一个终端中运行以下命令。

```bash
cd frontend
npm ci
npm run dev
```

打开 [写作工作区](http://127.0.0.1:5173/)，选择引导模式，填写年级与题目，提交审题和初稿。可用下面的自编示例观察主谓一致问题。具体提示取决于模型和教学策略。

> **题目**　Describe a weekly activity and a memorable moment.
>
> **初稿**　Every Friday, my friend bring a notebook to our school garden. Last week we found a tiny green shoot in a pot that we thought was empty.

Vite 默认代理到本机 8000 端口。部署构建可设置 `VITE_API_BASE_URL`。注册时签发学生凭据，浏览器按学生保存，切换浏览器不会自动迁移。试点环境尚未提供学校单点登录或自助找回功能。

## 可选功能

- **后台任务**　API 默认启动工作进程和维护循环。分开部署时，给 HTTP 进程设置 `BACKGROUND_WORKER_ENABLED=false`，另行运行 `python scripts/run_tutor_worker.py`。
- **教师审核**　管理接口通过 `ADMIN_API_KEY` 和请求头 `X-Admin-API-Key` 鉴权。30 道试点练习默认为未审核状态。教师核对题目、知识点、答案与解释后，分别通过 `POST /admin/exercise-items/{item_id}/review` 和 `POST /admin/tasks/{task_id}/review` 审核练习与写作任务。
- **相似题练习**　完成最终评估后可按原题推荐至多三道练习。非商业开发环境可运行 `python scripts/install_practice_preview.py` 并设置 `PRACTICE_PREVIEW_ENABLED=true`，重启服务后在正式题库缺少写作题时使用原创示例。
- **LEAF 反馈案例**　仅用于非商业研究。需自行准备授权数据，固定来源版本和 SHA-256，导入后再审核。正式发布只接受可核对原文的已审核训练集案例。未发布时案例检索返回不可用。默认关闭研究预览，仓库不附带预览原文和清单。
- **研究脚本**　`scripts/experiments/` 中的部分实验依赖单独获取的语料、模型、冻结清单或中间结果。运行完整应用和下列回归测试无需这些研究数据。

```bash
python scripts/publish_tutor_corpus.py import-leaf --file /path/leaf.jsonl \
  --revision SOURCE_REVISION --sha256 SOURCE_SHA256
python scripts/prepare_leaf_review.py --help
# 逐条审核并完成隐私检查后再发布
python scripts/publish_tutor_corpus.py publish-leaf \
  --file /path/reviewed-cases.jsonl --version leaf-v038-1
```

## 回归测试

后端测试会写入合成记录。请在独立终端使用全新的 `awt_v038_test` 测试库，保留应用数据库和在线认证设置。下列命令把旧版检索测试的 384 维索引写入单独路径。测试使用模拟生成模型，首次准备向量模型需要联网。

```bash
source .venv/bin/activate
createdb awt_v038_test
export DATABASE_URL=postgresql+psycopg://localhost:5432/awt_v038_test
export RETRIEVAL_INDEX_PATH=data/indexes/test/resources.npz
alembic upgrade head
python scripts/seed_grammar_graph.py
python scripts/seed_pilot_exercises.py
python scripts/import_tatoeba_sample.py
python scripts/seed_demo_resources.py
python scripts/publish_tutor_corpus.py publish-resources --version resources-v038-1 --download-model
alembic check
export EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
python scripts/download_embedding_model.py
python scripts/build_retrieval_index.py
TUTOR_AUTH_REQUIRED=false BACKGROUND_WORKER_ENABLED=false pytest -q
ruff check backend tests scripts
mypy backend/app --ignore-missing-imports
```

旧版 API 兼容测试只在本次 pytest 命令中关闭认证。v0.38 集成测试会单独开启认证，验证跨学生访问、重复请求、过期租约和证据撤销。若改动了测试库中的资源，需要重新构建测试索引。

```bash
cd frontend
npm ci
npm test
npm run build
```
