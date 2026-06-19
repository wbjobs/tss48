# 混合检索 RAG 问答系统

基于 **Python + LangChain + ChromaDB + Ollama + BM25 + BGE Reranker** 的本地知识库问答系统。

## ✨ 功能特性

- 📄 **多格式支持**: PDF、Word (.docx)、TXT 文档上传
- 🔪 **智能分块**: 基于 LangChain RecursiveCharacterTextSplitter 的中文优化分块
- 🗄️ **向量存储**: ChromaDB + Ollama nomic-embed-text 本地 Embedding
- 🔑 **关键词检索**: BM25 倒排索引 + jieba 中文分词
- 🔀 **混合检索**: 并行执行向量搜索 + 关键词搜索，加权融合
- 🎯 **智能重排序**: BGE-Reranker-v2-m3 对候选结果精细化排序
- 🤖 **本地生成**: 通过 Ollama 调用本地大模型（Qwen / Llama 3 等）
- 🎨 **Web 界面**: Gradio 极简 UI，展示检索来源和文档片段
- ⚡ **流式输出**: 支持大模型流式生成回答

## 📁 项目结构

```
tss48/
├── config.py              # 全局配置
├── document_processor.py  # 文档加载与分块
├── vector_store.py        # ChromaDB 向量存储
├── bm25_index.py          # BM25 关键词索引
├── hybrid_retriever.py    # 混合检索 + 重排序
├── rag_generator.py       # 大模型问答生成
├── rag_system.py          # 系统整合入口
├── app.py                 # Gradio Web 界面
├── requirements.txt       # 依赖包
└── data/                  # 数据存储（自动创建）
    ├── chroma/            # ChromaDB 持久化
    ├── bm25/              # BM25 索引
    └── uploads/           # 上传文件临时目录
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.10+
- [Ollama](https://ollama.com/) 已安装并运行

### 2. 安装 Ollama 模型

```bash
# 安装 Embedding 模型
ollama pull nomic-embed-text

# 安装大模型（任选其一或多个）
ollama pull qwen2.5:7b
# 或
ollama pull llama3.1:8b
```

### 3. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 4. 启动服务

```bash
python app.py
```

浏览器会自动打开 `http://localhost:7860` 访问 Web 界面。

## ⚙️ 配置说明

可通过环境变量或直接修改 [config.py](file:///e:/trae66/tss48/config.py) 调整参数：

| 配置项 | 环境变量 | 默认值 | 说明 |
|--------|----------|--------|------|
| OLLAMA_BASE_URL | `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama 服务地址 |
| EMBEDDING_MODEL | `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding 模型 |
| LLM_MODEL | `LLM_MODEL` | `qwen2.5:7b` | 大语言模型 |
| CHUNK_SIZE | - | `512` | 文本分块大小 |
| CHUNK_OVERLAP | - | `64` | 分块重叠字符数 |
| VECTOR_TOP_K | - | `20` | 向量检索候选数 |
| BM25_TOP_K | - | `20` | BM25 检索候选数 |
| RERANK_TOP_K | - | `5` | 重排序候选数 |
| FINAL_TOP_K | - | `5` | 最终送入 LLM 的文档数 |

### 切换模型示例

```bash
# 使用 Llama 3 替代 Qwen
set LLM_MODEL=llama3.1:8b
python app.py
```

## 📖 使用流程

### 1. 上传文档
1. 在左侧 **文档管理** 区域点击上传按钮
2. 选择一个或多个 PDF / Word / TXT 文件
3. 点击「📤 上传并索引」等待处理完成

### 2. 提问问答
1. 在右侧 **智能问答** 区域输入问题
2. 调整「返回参考文档数量」滑块（默认 5）
3. 勾选「流式输出」体验逐字生成
4. 点击「🚀 生成回答」或按 Enter 提交

### 3. 查看结果
- **回答区域**: 大模型生成的完整回答
- **参考来源**: 检索到的 Top-K 文档片段，包含：
  - 来源文件名和页码
  - 相关度评分（融合分数）
  - 文档内容预览（前 300 字符）

## 🔧 技术架构

### 数据流水线
```
用户上传文档
    ↓
文档解析 (PyPDF / python-docx)
    ↓
文本分块 (RecursiveCharacterTextSplitter)
    ↓
    ├──→ Embedding 向量化 (nomic-embed-text) → ChromaDB
    └──→ 中文分词 (jieba) → BM25 倒排索引
```

### 查询流水线
```
用户问题
    ↓
并行检索 ──┬──→ 向量相似度搜索 (ChromaDB, Top-K=20)
           └──→ BM25 关键词搜索 (Top-K=20)
    ↓
结果合并 + 加权融合 (Vector: 60%, BM25: 40%)
    ↓
BGE-Reranker 智能重排序
    ↓
取 Top-5 送入本地大模型
    ↓
生成回答 + 文档引用展示
```

## 🛠️ 常用命令

```bash
# 查看 Ollama 已安装模型
ollama list

# 启动 Ollama 服务（如未自动启动）
ollama serve

# 测试 Ollama API
curl http://localhost:11434/api/tags
```

## ⚠️ 注意事项

1. **首次运行**: 下载 BGE-Reranker 模型需要联网，约几百 MB
2. **内存占用**: 7B 模型建议 8GB+ 显存，16GB+ 内存
3. **中文优化**: 分块器已针对中文标点符号优化，BM25 使用 jieba 分词
4. **数据持久化**: 所有索引保存在 `data/` 目录下，重启不丢失

## 📄 License

MIT
