# 📄 PDF 学术论文翻译工具

将英文 PDF 学术论文翻译为中文，**保留原始排版**（图片、表格、公式、双栏布局完整保留）。

## 特性

- **原位翻译**：直接在 PDF 上替换文本，保留原始布局、图片、表格
- **公式保留**：数学公式以矢量方式原样渲染，不会变成图片
- **智能跳过**：自动跳过表格数据、参考文献、行号、页眉页脚
- **并行翻译**：多线程并发调用 API，翻译速度快
- **双格式输出**：同时输出翻译后的 PDF 和中英对照 Markdown
- **图表提取**：自动提取论文中的 Figure/Table 为高清 PNG
- **API 灵活**：支持 OpenAI、DeepSeek 等任何兼容接口

## 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/XUHIT/awesome-pdf-translator.git
cd awesome-pdf-translator
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置 API

```bash
cp .env.example .env
```

编辑 `.env` 填入你的 API 配置：

```env
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://api.deepseek.com   # 或 https://api.openai.com/v1
OPENAI_MODEL=deepseek-chat                  # 或 gpt-4o
TARGET_LANG=中文
```

### 3. 翻译论文

将 PDF 放入 `raw_doc/` 目录，然后：

```bash
# 方式一：直接指定文件名（含空格无需引号）
./run.sh My Paper (ICLR 2026).pdf

# 方式二：交互式选择
./run.sh

# 方式三：临时指定 API 配置
./run.sh --key sk-xxx --url https://api.openai.com/v1 --model gpt-4o paper.pdf
```

翻译结果保存在 `translate_doc/<论文名>/` 目录下：
- `trans_<论文名>.pdf` — 翻译后的 PDF（保留原始排版）
- `trans_<论文名>.md` — 中英对照 Markdown
- `fig1.png`, `table1.png` ... — 提取的高清图表

### 命令行参数

```
./run.sh [选项] [PDF文件名]

选项:
  --key,  -k <key>    API Key（覆盖 .env）
  --url,  -u <url>    API Base URL（覆盖 .env）
  --model,-m <model>  模型名称（覆盖 .env）
  --lang, -l <lang>   目标语言（默认: 中文）
  --workers,-w <n>    并行线程数（默认: 5）
```

也可以直接调用 Python 脚本：

```bash
source venv/bin/activate
python translate.py raw_doc/paper.pdf -o output_dir/ --workers 8
```

## 项目结构

```
├── run.sh              # 一键翻译脚本（推荐入口）
├── translate.py        # 主程序：解析 → 翻译 → 生成
├── pdf_translator.py   # PDF 解析、文本提取、排版写入、图表提取
├── pdf_parser.py       # PDF → Markdown 解析（pymupdf4llm）
├── translator.py       # LLM 并行翻译模块
├── requirements.txt    # Python 依赖
├── .env.example        # API 配置模板
├── raw_doc/            # 放入待翻译的 PDF
└── translate_doc/      # 翻译结果输出
```

## 依赖

- Python 3.10+
- [PyMuPDF](https://pymupdf.readthedocs.io/) — PDF 解析与渲染
- [pymupdf4llm](https://github.com/pymupdf/pymupdf4llm) — PDF 转 Markdown
- [OpenAI Python SDK](https://github.com/openai/openai-python) — API 调用
- [python-dotenv](https://github.com/theskumar/python-dotenv) — 环境变量管理

## License

MIT
