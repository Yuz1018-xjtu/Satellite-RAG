# Satellite RAG

卫星通信领域的轻量级 RAG 问答与评测实践项目。使用本地多语言 MiniLM Embedding、NumPy 余弦相似度和 DeepSeek API，实现从文档切分、Top-K 检索到问答、评测与错误分析的完整流程。本项目是学习型实验，不是生产级系统，也没有训练模型参数。

## 项目结构

```text
Satellite-RAG/
├── data/                 # 知识库与20/10题开发集/测试集
├── results/              # 原始实验记录（保留，不覆盖）
├── retrieval.py          # 文本切分、向量检索、本地模型加载
├── generation.py         # Prompt、模型生成、RAG问答
├── evaluation.py         # 证据命中、召回和关键词评测
├── experiments.py        # 参数对比和有无RAG实验
├── bad_case.py           # 离线案例分析
├── main.py               # 运行入口
├── tests/test_core.py    # 离线测试
├── requirements.txt
└── .gitignore
```

## 运行方法

建议使用原实验的 Python 3.12 环境。已具备依赖时可复用原项目虚拟环境。若需新建环境，在项目根目录执行：

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

原始依赖的具体版本未提供，因此 requirements.txt 仅列出直接依赖，未声称精确锁定实验环境。

### 无需 API 或模型权重的操作

```bash
python main.py
python -m unittest discover -s tests -v
python bad_case.py --split dev --id D19
python bad_case.py --split test --id T09
python bad_case.py --split test --all
```

默认运行 main.py 仅汇总已保存的实验结果，不调用 API。bad_case.py 默认只显示 RAG 关键词未通过的样本；--all 用于完整核验，--id 用于查看特定题目（也能检查关键词误判）。

### 运行真实检索和问答

将原 `test-learning/models/minilm` 文件夹复制至本项目 `models/minilm`。模型为原实验使用的本地 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`，CPU 推理，384维向量。代码只读取本地权重，不自动下载。若尚无权重，需自行取得对应模型文件；权重不随仓库分发。

```bash
python main.py chunk-size
python main.py top-k
```

上述两项仅在开发集上执行检索实验，不调用 DeepSeek。生成实验需先通过 PyCharm Run Configuration 的环境变量或 PowerShell 设置 `DEEPSEEK_API_KEY`（不要提交密钥）。例如在 PowerShell 临时设置：

```powershell
$env:DEEPSEEK_API_KEY = "<your-api-key>"
```

```bash
python main.py ask "卫星通信时延与什么有关？"
python main.py dev
python main.py test
```

`ask` 调用1次生成函数；`dev` 和 `test` 分别执行40和20次生成函数（正常无重试时），可能产生API费用。生成使用原实验的 `deepseek-flash`、temperature=0、thinking disabled。重新运行仍可能产生不同回答，API模型可用性和计费以实际服务为准。两组 Prompt 保留原样，有RAG组额外带有参考知识约束。生成实验的新结果带时间戳保存，不覆盖原始文件。测试集不再用于调参。

## 数据与评测

- 自行整理的中文卫星通信教学知识库，3584字符（Python 统一换行后计数），25个主题；30道自行构建的题目（20道开发集、10道测试集），包含单知识点、多知识点和计算题。不是公开 benchmark 或企业业务数据，原始文档的逐条引用及版本尚未整理。
- Hit@K：至少命中一条标注证据的问题比例。Recall@K：每题完整出现在任一返回 Chunk 中的标注证据比例，再对题目取平均。不是通用文档级召回率。跨 Chunk 的完整证据可能被漏判。
- Keyword pass rate：回答包含全部预设关键词的比例，不等于语义正确率。

### 1. 开发集 Chunk Size 对比（Overlap=10字符，K=2）

| Chunk Size | Chunks | Hit@2 | Recall@2 |
|---:|---:|---:|---:|
|40|120|50.00%|44.17%|
|80|52|80.00%|75.83%|
|120|33|75.00%|72.50%|

### 2. 开发集 Top-K 对比（Size=80，Overlap=10）

| K | Hit@K | Recall@K |
|---:|---:|---:|
|1|60.00%|50.83%|
|2|80.00%|75.83%|
|3|80.00%|77.50%|
|5|85.00%|82.50%|

以上检索参数对比数字来自原实验控制台记录，未保存各配置的逐题记录；最终配置的指标可用随附 JSON 重新统计。按开发集检索效果选定 Size=80、Overlap=10、K=5，非全局最优保证。

### 3. 有无 RAG 对比

| 指标 | 开发集 (20题) | 独立测试集 (10题) |
|---|---:|---:|
|Hit@5|85%|70%|
|证据 Recall@5|82.50%|70%|
|无RAG关键词通过率|75%|60%|
|有RAG关键词通过率|90%|80%|
|无RAG核心答案通过率（辅助语义核验）|100%|100%|
|有RAG核心答案通过率（辅助语义核验）|95%|80%|

关键词得分和证据召回可由 `results/` 中原始实验记录离线复算。核心答案通过率来自此前 ChatGPT 辅助逐题核验，允许等价表达，不代表独立人工评审或全文事实准确率；采用较严格完整性要求时 T03 未通过，宽松接受该题时有RAG测试集通过率为90%。D02 两组回答、D09 和 D11 基线存在不够完整或不够严谨之处。结果样本较小，不能推广至全部问题。

### 4. Bad Case

- D06、D17：公式空格、同义表达导致正确回答被关键词规则漏判。
- D19：模型答错多普勒频移的两个物理量，但回答其他位置出现两个关键词，导致误判；标注证据未召回。
- D04：相关原文跨越两个 Chunk，单 Chunk 精确匹配的 Recall 为零，但回答正确。
- T09：无RAG正确算出480 ms，有RAG错误算为240毫秒；无RAG的单位英文缩写也被关键词规则漏判。检索不充分可能干扰模型，但未完成因果对照验证。

## 结论与局限

本实验中从初始配置 Size=40、K=2 到 Size=80、K=5，开发集 Hit 由50%提高到85%，证据 Recall 由44.17%提高到82.50%。引入 RAG 后关键词匹配率上升，但辅助语义核验的核心答案通过率下降，未证明 RAG 提升真实问答正确率。基础知识基线较高、证据截断、样本量小和关键词评测缺陷均限制结论。潜在改进包括更具知识缺口的领域数据、结构化切分、检索排序及独立语义评审；本版本未实施这些改进，也未在测试集上继续调参。

代码由学习阶段单文件版本整理而来，保留原始核心函数与 Prompt，并增加独立入口、结果保护和离线测试。离线测试不等价于真实模型/API端到端复验。
