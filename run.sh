#!/bin/bash
# PDF 翻译一键脚本
# 用法:
#   ./run.sh 文件名.pdf                    # 直接翻译（文件名含空格无需引号）
#   ./run.sh                               # 交互式选择文件
#   ./run.sh --key sk-xxx 文件名.pdf       # 临时指定 API Key
#   ./run.sh --url https://... 文件名.pdf  # 临时指定 API 地址
#   ./run.sh --model gpt-4o 文件名.pdf     # 临时指定模型

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RAW_DIR="$SCRIPT_DIR/raw_doc"
TRANS_DIR="$SCRIPT_DIR/translate_doc"
ENV_FILE="$SCRIPT_DIR/.env"

# ============ 默认配置（从 .env 读取） ============
API_KEY=""
BASE_URL=""
MODEL=""
TARGET_LANG=""
WORKERS=5

# 读取 .env 文件
if [ -f "$ENV_FILE" ]; then
    while IFS='=' read -r key value; do
        # 跳过注释和空行
        [[ "$key" =~ ^#.*$ || -z "$key" ]] && continue
        # 去掉前后空格
        key=$(echo "$key" | xargs)
        value=$(echo "$value" | xargs)
        case "$key" in
            OPENAI_API_KEY)  API_KEY="$value" ;;
            OPENAI_BASE_URL) BASE_URL="$value" ;;
            OPENAI_MODEL)    MODEL="$value" ;;
            TARGET_LANG)     TARGET_LANG="$value" ;;
        esac
    done < "$ENV_FILE"
fi

# ============ 解析命令行参数 ============
PDF_PARTS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --key|-k)
            API_KEY="$2"; shift 2 ;;
        --url|-u)
            BASE_URL="$2"; shift 2 ;;
        --model|-m)
            MODEL="$2"; shift 2 ;;
        --lang|-l)
            TARGET_LANG="$2"; shift 2 ;;
        --workers|-w)
            WORKERS="$2"; shift 2 ;;
        --help|-h)
            echo "用法: ./run.sh [选项] [PDF文件名]"
            echo ""
            echo "选项:"
            echo "  --key,  -k <key>    API Key（覆盖 .env 配置）"
            echo "  --url,  -u <url>    API Base URL（覆盖 .env 配置）"
            echo "  --model,-m <model>  模型名称（覆盖 .env 配置）"
            echo "  --lang, -l <lang>   目标语言（默认: 中文）"
            echo "  --workers,-w <n>    并行线程数（默认: 5）"
            echo "  --help, -h          显示帮助"
            echo ""
            echo "示例:"
            echo "  ./run.sh paper.pdf"
            echo "  ./run.sh My Paper (ICLR 2026).pdf"
            echo "  ./run.sh --key sk-xxx --model gpt-4o paper.pdf"
            echo "  ./run.sh                              # 交互式选择"
            exit 0
            ;;
        *)
            PDF_PARTS+=("$1"); shift ;;
    esac
done

# 拼接文件名（支持含空格的文件名，无需引号）
PDF_NAME="${PDF_PARTS[*]}"

# ============ 交互式选择 ============
if [ -z "$PDF_NAME" ]; then
    echo "📄 raw_doc/ 下可用的 PDF 文件:"
    echo ""
    FILES=()
    i=1
    while IFS= read -r f; do
        FILES+=("$f")
        echo "  [$i] $(basename "$f")"
        ((i++))
    done < <(find "$RAW_DIR" -maxdepth 1 -name "*.pdf" -type f | sort)

    if [ ${#FILES[@]} -eq 0 ]; then
        echo "  (空) 请先将 PDF 文件放入 raw_doc/ 目录"
        exit 1
    fi

    echo ""
    read -rp "请输入编号 (1-${#FILES[@]}): " choice

    if ! [[ "$choice" =~ ^[0-9]+$ ]] || [ "$choice" -lt 1 ] || [ "$choice" -gt ${#FILES[@]} ]; then
        echo "无效选择"
        exit 1
    fi

    PDF_PATH="${FILES[$((choice-1))]}"
    PDF_NAME="$(basename "$PDF_PATH")"
else
    PDF_PATH="$RAW_DIR/$PDF_NAME"
fi

# ============ 检查文件 ============
if [ ! -f "$PDF_PATH" ]; then
    echo "❌ 文件不存在: $PDF_PATH"
    echo ""
    echo "raw_doc/ 下可用的 PDF:"
    ls "$RAW_DIR"/*.pdf 2>/dev/null | xargs -I{} basename {} || echo "  (空)"
    exit 1
fi

# ============ 检查配置 ============
if [ -z "$API_KEY" ]; then
    echo "❌ 未配置 API Key"
    echo "   请在 .env 文件中设置 OPENAI_API_KEY，或使用 --key 参数指定"
    exit 1
fi

# 设置默认值
[ -z "$BASE_URL" ] && BASE_URL="https://api.openai.com/v1"
[ -z "$MODEL" ] && MODEL="gpt-4o"
[ -z "$TARGET_LANG" ] && TARGET_LANG="中文"

# ============ 准备输出目录 ============
FOLDER_NAME="${PDF_NAME%.pdf}"
OUTPUT_DIR="$TRANS_DIR/$FOLDER_NAME"
mkdir -p "$OUTPUT_DIR"

echo ""
echo "============================================================"
echo "  📄 PDF 学术论文翻译"
echo "============================================================"
echo "  输入:   $PDF_NAME"
echo "  输出:   $OUTPUT_DIR/"
echo "  模型:   $MODEL"
echo "  API:    $BASE_URL"
echo "  语言:   $TARGET_LANG"
echo "  线程:   $WORKERS"
echo "============================================================"
echo ""

# 激活虚拟环境
if [ -d "$SCRIPT_DIR/venv" ]; then
    source "$SCRIPT_DIR/venv/bin/activate"
fi

# 执行翻译
python "$SCRIPT_DIR/translate.py" "$PDF_PATH" \
    -o "$OUTPUT_DIR" \
    --api-key "$API_KEY" \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --target-lang "$TARGET_LANG" \
    --workers "$WORKERS"

echo ""
echo "✅ 翻译完成！结果保存在: $OUTPUT_DIR/"
echo ""
ls -lh "$OUTPUT_DIR"/
