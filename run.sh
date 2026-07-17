#!/bin/bash
# =============================================================
# TFO Pipeline: PATO → design.py
# 用法: bash run_pipeline.sh
#       可选: bash run_pipeline.sh --skip-pato   (已有pato.out时跳过前两步)
# =============================================================

set -e  # 任何命令失败即退出

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATO_DIR="$SCRIPT_DIR/PATO"
FASTA="$SCRIPT_DIR/chr1.fa"
PATO_OUT="$SCRIPT_DIR/pato.out"
PATO_BIN="$PATO_DIR/build/tools/PATO/PATO"

# 颜色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log()  { echo -e "${GREEN}[pipeline]${NC} $1"; }
warn() { echo -e "${YELLOW}[warning]${NC} $1"; }
err()  { echo -e "${RED}[error]${NC} $1"; exit 1; }

# ==========================
# 解析参数
# ==========================
SKIP_PATO=false
for arg in "$@"; do
    [[ "$arg" == "--skip-pato" ]] && SKIP_PATO=true
done

if $SKIP_PATO; then
    [[ -f "$PATO_OUT" ]] || err "--skip-pato 指定但找不到 $PATO_OUT"
    log "跳过 PATO 步骤，直接使用已有的 pato.out"
fi

# ==========================
# 步骤 1: 编译 PATO
# ==========================
if ! $SKIP_PATO; then
    if [[ -f "$PATO_BIN" ]]; then
        log "PATO 已编译，跳过编译步骤"
    else
        log "编译 PATO..."

        # 检查依赖
        command -v cmake  &>/dev/null || err "未找到 cmake，请先安装: sudo apt install cmake"
        command -v g++    &>/dev/null || err "未找到 g++，请先安装: sudo apt install build-essential"

        # 检查 OpenMP
        echo 'int main(){return 0;}' | g++ -fopenmp -x c++ - -o /dev/null
        if [[ $? -ne 0 ]]; then
            err "OpenMP 编译失败，请安装 libgomp1 / build-essential"
        fi

        # 克隆或更新
        if [[ -d "$PATO_DIR/.git" ]]; then
            log "PATO 源码已存在，跳过克隆"
        else
            log "克隆 PATO 源码..."
            git clone https://github.com/UDC-GAC/PATO.git "$PATO_DIR"
        fi

        cmake -B "$PATO_DIR/build" "$PATO_DIR" \
            && cmake --build "$PATO_DIR/build" --parallel "$(nproc)"

        [[ -f "$PATO_BIN" ]] || err "PATO 编译失败"
        log "PATO 编译完成: $PATO_BIN"
    fi

    # ==========================
    # 步骤 2: 下载对应物种基因组文件（chr1 FASTA为例）
    # ==========================
    if [[ -f "$FASTA" ]]; then
        log "chr1.fa 已存在，跳过下载"
    else
        log "下载人类1号染色体序列（~300MB，请耐心等待）..."
        URL="https://ftp.ensembl.org/pub/release-111/fasta/homo_sapiens/dna/Homo_sapiens.GRCh38.dna.chromosome.1.fa.gz"

        command -v wget &>/dev/null && DOWNLOADER="wget -q --show-progress -O chr1.fa.gz" \
            || command -v curl &>/dev/null && DOWNLOADER="curl -L --progress-bar -o chr1.fa.gz" \
            || err "未找到 wget 或 curl"

        cd "$SCRIPT_DIR"
        $DOWNLOADER "$URL"
        log "解压中..."
        gunzip chr1.fa.gz
        log "下载完成: $FASTA"
    fi

    # ==========================
    # 步骤 3: 运行 PATO
    # ==========================
    log "运行 PATO（可能需要几分钟）..."
    cd "$SCRIPT_DIR"
    "$PATO_BIN" -ds "$FASTA" -o pato_result

    # PATO 默认输出文件名为 pato_result.out，重命名为 pato.out
    if [[ -f "pato_result.out" ]]; then
        mv pato_result.out "$PATO_OUT"
    elif [[ ! -f "$PATO_OUT" ]]; then
        err "PATO 运行后未找到输出文件，请检查 PATO 参数"
    fi

    LINES=$(wc -l < "$PATO_OUT")
    log "PATO 完成，输出 $LINES 行 → $PATO_OUT"
fi

# ==========================
# 步骤 4: 运行 design.py
# ==========================
log "检查 Python 环境..."
command -v python3 &>/dev/null || err "未找到 python3"

# 检查依赖
python3 -c "import numpy, pandas, scipy" 2>/dev/null \
    || { warn "缺少 Python 依赖，正在安装..."; pip install numpy pandas scipy; }

# 检查 design.py 存在
[[ -f "$SCRIPT_DIR/design.py"  ]] || err "找不到 design.py，请放到同目录"

# 修改 design.py 中的 PATO_PATH（sed 原地替换，备份为 .bak）
log "更新 design.py 中的 PATO_PATH..."
sed -i.bak "s|PATO_PATH\s*=\s*r*['\"].*['\"]|PATO_PATH = \"$PATO_OUT\"|g" "$SCRIPT_DIR/design.py"

log "运行 design.py..."
cd "$SCRIPT_DIR"
python3 design.py

log "=== Pipeline 全部完成 ==="