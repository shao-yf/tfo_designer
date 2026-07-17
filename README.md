# TFO Designer Dashboard v2.0

基于 Streamlit 的 TFO 设计与优化平台，支持四种元启发式算法（GA/SA/PSO/MCTS）。

## 快速开始

```bash
# Linux（推荐）：全自动流程（编译PATO + 基因组序列 + 启动页面）
bash run.sh

# 已有 pato.out 时，跳过 PATO 步骤
bash run.sh --skip-pato

# 使用自定义 FASTA
bash run.sh --fasta /path/to/genome.fa

# 任意平台（仅演示数据或已有 pato.out）
pip install -r requirements.txt
streamlit run app.py
```

## 用户输入

| 输入项 | 说明 |
|--------|------|
| 目标 TTS 序列 | 粘贴 DNA 序列（A/T/C/G） |
| 配对模式 | 平行（TC_parallel）/ 反平行（AG_antiparallel）/ 混合 |
| 脱靶数据 | 上传 FASTA（调用PATO） / 上传 pato.out / 演示数据 |
| 考虑的脱靶序列数量 | 相似度最高的前 N 条参与 fitness 评估 |
| 输出序列数量 | 输出 fitness 最高的前 N 条 TFO |
| Fitness 输出阈值 | 只有 fitness ≥ 阈值才纳入输出候选 |

## CLI 使用（design.py）

```bash
python3 design.py \
  --pato pato.out \
  --target GGAGAAGGGGAGAAGAGGAAAGTGAGG \
  --motif TC_parallel \
  --max_off 200 \
  --n_out 5 \
  --threshold 0.0 \
  --max_iter 60
```

## 批量参数实验（design2.py）

```bash
python3 design2.py --pato pato.out --output experiment_results
```

## 注意

- FASTA 模式需要 Linux + 已安装 PATO（run.sh 可自动编译）
- pato.out / 演示数据模式可在任意平台运行
- 当前主要适合 TC_parallel DNA-TFO；其他 motif 需谨慎解读
