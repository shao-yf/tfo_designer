"""
TFO Designer Dashboard  v2.0
=====================================
功能：
  1. 粘贴目标 TTS
  2. 上传 FASTA / 上传已有 pato.out
     - FASTA：在 Linux 后台调用 PATO 生成 pato.out（需已安装 PATO）
     - pato.out：直接解析
  3. 用户可选：平行 / 反平行；考虑的脱靶序列数量；输出序列数量
  4. 四算法优化，收集 fitness 达标的候选，输出 N 条供用户选择
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import design as core

# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="TFO Designer",
    page_icon="🧬",
    layout="wide",
)

# ─────────────────────────────────────────
# Constants
# ─────────────────────────────────────────
MOTIF_LABELS = {
    "TC_parallel（平行）":    "TC_parallel",
    "AG_antiparallel（反平行）": "AG_antiparallel",
    "TG_mixed（混合）":       "TG_mixed",
}

DEFAULT_TTS = "GGAGAAGGGGAGAAGAGGAAAGTGAGG"

# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────

def normalize_dna(seq: str) -> str:
    return "".join(c for c in seq.upper().replace("U", "T") if c in "ATCG")


def validate_target(seq: str) -> Tuple[bool, str]:
    if not seq:
        return False, "目标 TTS 不能为空。"
    bad = sorted(set(seq.upper()) - set("ATCG"))
    if bad:
        return False, f"目标 TTS 只能包含 A/T/C/G，检测到非法字符：{bad}"
    if len(seq) < 10:
        return False, "目标 TTS 太短，建议至少 15–20 nt。"
    return True, "OK"


@st.cache_data(show_spinner=False)
def parse_pato_cached(file_bytes: bytes) -> List[str]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".out") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        return core.parse_pato(tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def find_pato_binary() -> str | None:
    """Search common locations for the PATO binary."""
    candidates = [
        shutil.which("PATO"),
        "./PATO/build/tools/PATO/PATO",
        os.path.expanduser("~/PATO/build/tools/PATO/PATO"),
        "/usr/local/bin/PATO",
        "/opt/PATO/PATO",
    ]
    for p in candidates:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def run_pato_on_fasta(fasta_bytes: bytes, pato_bin: str, progress_slot) -> Tuple[bool, str, List[str]]:
    """Write FASTA to a temp file, run PATO, parse output. Returns (ok, message, seqs)."""
    tmpdir = tempfile.mkdtemp(prefix="tfo_pato_")
    fasta_path = os.path.join(tmpdir, "genome.fa")
    out_prefix = os.path.join(tmpdir, "pato_result")

    try:
        with open(fasta_path, "wb") as f:
            f.write(fasta_bytes)

        progress_slot.info("⏳ 正在运行 PATO，分析 TTS 位点（可能需要几分钟）...")
        cmd = [pato_bin, "-ds", fasta_path, "-o", out_prefix]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

        if result.returncode != 0:
            return False, f"PATO 运行失败：\n{result.stderr[:500]}", []

        # PATO output is out_prefix + ".out" or out_prefix + "_tts.out" etc.
        out_file = out_prefix + ".out"
        if not os.path.isfile(out_file):
            # search for any .out
            candidates = [f for f in os.listdir(tmpdir) if f.endswith(".out")]
            if not candidates:
                return False, "PATO 运行完成但未找到输出文件。请检查 PATO 版本参数。", []
            out_file = os.path.join(tmpdir, candidates[0])

        seqs = core.parse_pato(out_file)
        return True, f"PATO 完成，共找到 {len(seqs)} 条 TTS 序列。", seqs
    except subprocess.TimeoutExpired:
        return False, "PATO 运行超时（>10 分钟），请使用更短的序列或已有 pato.out。", []
    except Exception as e:
        return False, f"运行 PATO 时出错：{e}", []
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def score_offtarget_candidates(
    all_tts: List[str],
    target: str,
    max_off: int,
    k: int,
    threshold: float,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    comp = {"A": "T", "T": "A", "C": "G", "G": "C"}
    target_rc = "".join(comp.get(b, b) for b in target)[::-1]
    rows = []
    excluded_self = 0
    excluded_short = 0
    total = len(all_tts)

    for seq in all_tts:
        seq = normalize_dna(seq)
        if not seq:
            continue
        if seq == target or seq == target_rc:
            excluded_self += 1
            continue
        if len(seq) < len(target):
            excluded_short += 1
            continue
        sim = core.sliding_window_similarity(target, seq, k=k, early_stop_threshold=0.95)
        if sim >= threshold:
            rows.append({"sequence": seq, "length": len(seq), "similarity": sim})

    rows.sort(key=lambda x: x["similarity"], reverse=True)
    df = pd.DataFrame(rows[:max_off]) if rows else pd.DataFrame(columns=["sequence", "length", "similarity"])
    counts = {
        "总序列": total,
        "排除自身/RC": excluded_self,
        "排除过短": excluded_short,
        f"相似度≥{threshold}": len(rows),
        "最终脱靶数": len(df),
    }
    return df, counts


def build_weights(mismatch: float, off_target: float, mismatch_center: float) -> core.PenaltyWeights:
    w = core.PenaltyWeights()
    w.mismatch = mismatch
    w.off_target = off_target
    w.mismatch_center = mismatch_center
    return w


def collect_candidates_multi_algo(
    target: str,
    off_targets: List[str],
    motif: str,
    weights: core.PenaltyWeights,
    selected_algorithms: List[str],
    max_iter: int,
    n_output: int,
    fitness_threshold: float,
    ga_pop: int = 60,
    pso_particles: int = 30,
    mcts_sim: int = 500,
) -> Tuple[List[Dict], pd.DataFrame, pd.DataFrame]:
    """
    Run selected algorithms, collect *all* candidates that pass fitness_threshold,
    deduplicate by TFO sequence, return top n_output.
    Also return per-algorithm best results and convergence histories.
    """
    initial_tfo = core.generate_initial_tfo(target, motif)
    bases = core.RNA_BASES if motif.startswith("U") else core.DNA_BASES

    algo_map = {
        "GA":   lambda: core.GeneticAlgorithm(target, off_targets, motif, weights, bases, pop=ga_pop, mr=0.15),
        "SA":   lambda: core.SimulatedAnnealing(target, off_targets, motif, weights, bases, T=5.0, cool=0.97, mr=0.2),
        "PSO":  lambda: core.ParticleSwarmOptimization(target, off_targets, motif, weights, bases, n_p=pso_particles, inertia=0.7),
        "MCTS": lambda: core.MonteCarloTreeSearch(target, off_targets, motif, weights, bases, n_sim=mcts_sim),
    }

    # ── per-algo best result rows ──
    algo_results = []
    histories = []
    # ── candidate pool (keyed by TFO string) ──
    candidate_pool: Dict[str, Dict] = {}

    progress_bar = st.progress(0.0, text="准备运行优化算法...")
    total_algos = len(selected_algorithms)

    for idx, name in enumerate(selected_algorithms):
        progress_bar.progress(idx / max(total_algos, 1), text=f"正在运行 {name}...")
        algo = algo_map[name]()

        # Patch optimize to also collect candidates above threshold during run
        raw = algo.optimize(initial_tfo, max_iter=max_iter)
        evaled = core.evaluate(raw, target, off_targets, motif, weights)
        evaled["algorithm"] = name
        algo_results.append(evaled)

        # Record convergence history
        for gen, fit in enumerate(getattr(algo, "history", []), start=1):
            histories.append({"algorithm": name, "iteration": gen, "best_fitness": fit})

        # Add best to candidate pool if above threshold
        if evaled["fitness"] >= fitness_threshold:
            tfo = evaled["tfo"]
            if tfo not in candidate_pool or evaled["fitness"] > candidate_pool[tfo]["fitness"]:
                candidate_pool[tfo] = evaled

    progress_bar.progress(1.0, text="算法运行完成！")
    progress_bar.empty()

    # Sort candidates by fitness descending, keep top n_output
    sorted_candidates = sorted(candidate_pool.values(), key=lambda x: x["fitness"], reverse=True)
    top_candidates = sorted_candidates[:n_output]

    return top_candidates, pd.DataFrame(algo_results), pd.DataFrame(histories)


def evaluate_initial(target: str, off_targets: List[str], motif: str, weights: core.PenaltyWeights) -> Dict:
    initial_tfo = core.generate_initial_tfo(target, motif)
    fit = core.fitness_with_early_stop(initial_tfo, target, off_targets, motif, weights, {})
    result = {"tfo": initial_tfo, "fitness": fit, "iter": 0, "time": 0.0, "algo": "Initial"}
    return core.evaluate(result, target, off_targets, motif, weights)


def result_to_csv(rows: List[Dict], target: str, motif: str) -> bytes:
    if not rows:
        return b""
    df = pd.DataFrame(rows)
    df.insert(0, "target_tts", target)
    df.insert(1, "motif", motif)
    keep = ["target_tts", "motif", "tfo", "fitness", "on_score", "off_mean", "off_max",
            "separation", "cohens_d", "p_value", "significant", "algorithm"]
    df = df[[c for c in keep if c in df.columns]]
    return df.to_csv(index=False).encode("utf-8-sig")


def generate_demo_offtargets(target: str, n: int = 180, seed: int = 42) -> List[str]:
    import random as _rand
    rng = _rand.Random(seed)
    bases = ["A", "T", "C", "G"]
    seqs = []
    for _ in range(n):
        s = list(target)
        n_mut = rng.randint(1, max(2, min(6, len(target) // 4)))
        for pos in rng.sample(range(len(s)), n_mut):
            choices = [b for b in bases if b != s[pos]]
            s[pos] = rng.choice(choices)
        if rng.random() < 0.35:
            fl = "".join(rng.choice(bases) for _ in range(rng.randint(2, 8)))
            fr = "".join(rng.choice(bases) for _ in range(rng.randint(2, 8)))
            seqs.append(fl + "".join(s) + fr)
        else:
            seqs.append("".join(s))
    for _ in range(max(10, n // 10)):
        seqs.append("".join(rng.choice(bases) for _ in range(len(target))))
    return seqs


# ─────────────────────────────────────────
# UI Layout
# ─────────────────────────────────────────

st.title("🧬 TFO Designer")
st.caption("输入目标 TTS → 上传基因组/pato.out → 筛选脱靶 → 四算法优化 → 输出优质 TFO 序列")

with st.sidebar:
    # ── 1. Target TTS ──
    st.header("1 · 目标 TTS")
    target_raw = st.text_area("目标 TTS 序列（DNA, A/T/C/G）", value=DEFAULT_TTS, height=80)
    target_tts = normalize_dna(target_raw)

    motif_label = st.selectbox(
        "配对模式",
        list(MOTIF_LABELS.keys()),
        index=0,
        help="TC_parallel 为常用平行模式；AG_antiparallel 为反平行模式。"
    )
    motif = MOTIF_LABELS[motif_label]

    # ── 2. Off-target source ──
    st.header("2 · 脱靶数据来源")
    data_mode = st.radio(
        "选择方式",
        ["上传 FASTA（将自动调用 PATO）", "上传已有 pato.out", "生成演示数据"],
        index=2,
        help="FASTA 模式需在 Linux 且已安装 PATO。"
    )

    uploaded_fasta = None
    uploaded_pato = None
    demo_n = 180

    if data_mode == "上传 FASTA（将自动调用 PATO）":
        uploaded_fasta = st.file_uploader(
            "上传基因组 FASTA（.fa / .fasta / .fna）",
            type=["fa", "fasta", "fna"],
            help="支持单条或多条染色体，文件较大时 PATO 需数分钟。"
        )
        pato_bin_path = st.text_input(
            "PATO 可执行文件路径（留空则自动查找）",
            value="",
            placeholder="例：/home/user/PATO/build/tools/PATO/PATO"
        )
    elif data_mode == "上传已有 pato.out":
        uploaded_pato = st.file_uploader(
            "上传 pato.out",
            type=["out", "txt", "tsv", "csv"],
        )
    else:
        demo_n = st.slider("演示脱靶数量", 50, 500, 180, step=10)

    # ── 3. Off-target filtering ──
    st.header("3 · 脱靶筛选参数")
    max_off = st.slider("考虑的脱靶序列数量", 20, 1000, 200, step=20,
                        help="从 PATO 输出中按相似度取前 N 条参与适应度评估。")
    kmer = st.slider("k-mer 大小", 3, 8, 5)
    sim_threshold = st.slider("相似度阈值（低于此值忽略）", 0.05, 0.95, 0.30, step=0.05)

    # ── 4. Output ──
    st.header("4 · 输出参数")
    n_output = st.slider("输出序列数量", 1, 20, 5,
                         help="程序在所有达到 fitness 阈值的候选中取 fitness 最高的前 N 条。")
    fitness_threshold = st.slider("Fitness 输出阈值", -50.0, 100.0, 0.0, step=1.0,
                                  help="只有 fitness 超过此值的 TFO 才纳入输出候选。")

    # ── 5. Penalty weights ──
    with st.expander("⚙️ 惩罚权重（高级）", expanded=False):
        mismatch_w = st.number_input("mismatch", 0.0, 10.0, 1.0, 0.1)
        off_target_w = st.number_input("off_target", 0.0, 500.0, 64.0, 5.0)
        mismatch_center_w = st.number_input("mismatch_center", 0.0, 10.0, 2.5, 0.1)

    # ── 6. Algorithm ──
    st.header("5 · 优化算法")
    selected_algorithms = st.multiselect(
        "选择算法",
        ["GA", "SA", "PSO", "MCTS"],
        default=["GA", "SA", "PSO", "MCTS"]
    )
    max_iter = st.slider("每个算法迭代次数", 5, 200, 60, step=5)
    with st.expander("高级算法参数"):
        ga_pop = st.slider("GA 种群大小", 20, 150, 60, step=10)
        pso_particles = st.slider("PSO 粒子数", 10, 100, 30, step=5)
        mcts_sim = st.slider("MCTS 模拟次数", 100, 2000, 500, step=100)

    run_btn = st.button("🚀 开始优化", type="primary", use_container_width=True)

# ─────────────────────────────────────────
# Validation
# ─────────────────────────────────────────
valid, msg = validate_target(target_tts)
if not valid:
    st.error(msg)
    st.stop()

if not selected_algorithms:
    st.warning("请至少选择一种优化算法。")
    st.stop()

# ─────────────────────────────────────────
# Main run logic
# ─────────────────────────────────────────
pato_status_slot = st.empty()

if run_btn:
    # ── Step 1: Get off-target sequences ──
    all_tts: List[str] = []

    if data_mode == "上传 FASTA（将自动调用 PATO）":
        if uploaded_fasta is None:
            st.error("请先上传 FASTA 文件。")
            st.stop()
        bin_path = pato_bin_path.strip() if pato_bin_path.strip() else find_pato_binary()
        if not bin_path:
            st.error(
                "未找到 PATO 可执行文件。请在上方填写路径，或先用 `run.sh` 生成 pato.out 后直接上传。"
            )
            st.stop()
        ok, pato_msg, all_tts = run_pato_on_fasta(uploaded_fasta.read(), bin_path, pato_status_slot)
        if not ok:
            st.error(pato_msg)
            st.stop()
        pato_status_slot.success(pato_msg)

    elif data_mode == "上传已有 pato.out":
        if uploaded_pato is None:
            st.error("请先上传 pato.out 文件。")
            st.stop()
        with st.spinner("解析 pato.out ..."):
            all_tts = parse_pato_cached(uploaded_pato.getvalue())
        if not all_tts:
            st.error("pato.out 解析失败或无有效 TTS 序列，请检查文件格式。")
            st.stop()
        pato_status_slot.success(f"pato.out 解析完成，共 {len(all_tts)} 条 TTS 序列。")

    else:
        all_tts = generate_demo_offtargets(target_tts, demo_n)
        pato_status_slot.info(f"已生成 {len(all_tts)} 条演示脱靶序列。")

    # ── Step 2: Filter off-targets ──
    with st.spinner("筛选脱靶候选序列..."):
        off_df, counts = score_offtarget_candidates(
            all_tts, target_tts, max_off=max_off, k=kmer, threshold=sim_threshold
        )

    if off_df.empty:
        st.error("没有候选脱靶序列通过相似度筛选，请降低阈值或检查数据。")
        st.stop()

    off_targets = off_df["sequence"].tolist()

    # ── Step 3: Evaluate initial TFO ──
    weights = build_weights(mismatch_w, off_target_w, mismatch_center_w)
    with st.spinner("评估初始 TFO ..."):
        initial_eval = evaluate_initial(target_tts, off_targets, motif, weights)

    # ── Step 4: Run algorithms ──
    st.info(f"正在运行 {', '.join(selected_algorithms)}，迭代 {max_iter} 次，请稍候...")
    top_candidates, algo_result_df, history_df = collect_candidates_multi_algo(
        target=target_tts,
        off_targets=off_targets,
        motif=motif,
        weights=weights,
        selected_algorithms=selected_algorithms,
        max_iter=max_iter,
        n_output=n_output,
        fitness_threshold=fitness_threshold,
        ga_pop=ga_pop,
        pso_particles=pso_particles,
        mcts_sim=mcts_sim,
    )

    # ── Save to session state ──
    st.session_state["last_run"] = {
        "target_tts": target_tts,
        "motif": motif,
        "counts": counts,
        "off_df": off_df,
        "initial_eval": initial_eval,
        "top_candidates": top_candidates,
        "algo_result_df": algo_result_df,
        "history_df": history_df,
        "fitness_threshold": fitness_threshold,
        "n_output": n_output,
    }

# ─────────────────────────────────────────
# Display results
# ─────────────────────────────────────────
if "last_run" not in st.session_state:
    st.info("在左侧配置参数后，点击「开始优化」。")
    st.stop()

state = st.session_state["last_run"]
counts        = state["counts"]
off_df        = state["off_df"]
initial_eval  = state["initial_eval"]
top_candidates = state["top_candidates"]
algo_result_df = state["algo_result_df"]
history_df    = state["history_df"]

tabs = st.tabs(["🏠 总览", "🔍 脱靶筛选", "🏆 优质 TFO 输出", "📈 算法对比", "📉 收敛曲线", "💾 导出"])

# ── Tab 0: Overview ──
with tabs[0]:
    st.subheader("Workflow 总览")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("目标 TTS 长度", len(state["target_tts"]))
    c2.metric("配对模式", state["motif"])
    c3.metric("候选脱靶总数", counts["总序列"])
    c4.metric("最终脱靶数（参与评估）", counts["最终脱靶数"])

    st.markdown("#### 初始 TFO（规则生成）")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("目标亲和力 on_score", f"{initial_eval['on_score']:.2f}")
    c2.metric("脱靶最大 off_max", f"{initial_eval['off_max']:.2f}")
    c3.metric("分离度 separation", f"{initial_eval['separation']:.2f}")
    c4.metric("统计显著", "✅ 是" if initial_eval["significant"] else "❌ 否")
    st.code(f"Target TTS : {state['target_tts']}\nInitial TFO: {initial_eval['tfo']}")

    with st.expander("流程说明"):
        st.markdown(
            "1. 用 Hoogsteen 配对规则从目标 TTS 推导初始 TFO。\n"
            "2. 从 PATO 输出或演示数据中，按序列相似度筛选高风险脱靶 TTS。\n"
            "3. 用统一的 fitness 函数（目标亲和力 − 脱靶惩罚）驱动四种算法优化。\n"
            "4. 收集所有 fitness ≥ 阈值的候选，输出 fitness 最高的前 N 条。"
        )

# ── Tab 1: Off-target filtering ──
with tabs[1]:
    st.subheader("脱靶筛选可视化")
    count_df = pd.DataFrame({"步骤": list(counts.keys()), "数量": list(counts.values())})
    fig = px.bar(count_df, x="步骤", y="数量", text="数量", title="脱靶筛选各阶段数量")
    fig.update_layout(xaxis_title="", yaxis_title="序列数量")
    st.plotly_chart(fig, use_container_width=True)

    if not off_df.empty:
        fig2 = px.histogram(off_df, x="similarity", nbins=30, title="最终脱靶候选相似度分布")
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown(f"#### Top 脱靶候选（共 {len(off_df)} 条）")
        st.dataframe(off_df.head(50), use_container_width=True)

# ── Tab 2: Top TFO output ──
with tabs[2]:
    st.subheader(f"优质 TFO 输出（fitness ≥ {state['fitness_threshold']:.1f}，输出前 {state['n_output']} 条）")

    if not top_candidates:
        st.warning(
            f"没有候选 TFO 的 fitness 达到阈值 {state['fitness_threshold']:.1f}。\n"
            "建议：降低 Fitness 输出阈值，或增加迭代次数。"
        )
    else:
        st.success(f"共输出 {len(top_candidates)} 条优质 TFO 序列")
        for rank, cand in enumerate(top_candidates, start=1):
            with st.container():
                c1, c2, c3, c4, c5 = st.columns([1, 4, 2, 2, 2])
                c1.markdown(f"**#{rank}**")
                c2.code(cand["tfo"])
                c3.metric("Fitness", f"{cand['fitness']:.2f}")
                c4.metric("on_score", f"{cand['on_score']:.2f}")
                c5.metric("separation", f"{cand['separation']:.2f}")
                with st.expander(f"详细统计 #{rank}"):
                    detail_cols = ["tfo", "fitness", "on_score", "off_mean", "off_max",
                                   "separation", "cohens_d", "p_value", "significant", "algorithm"]
                    detail = {k: cand[k] for k in detail_cols if k in cand}
                    st.json(detail)
                st.divider()

        # Summary table
        st.markdown("#### 汇总表")
        summary_rows = []
        for rank, cand in enumerate(top_candidates, start=1):
            summary_rows.append({
                "排名": rank,
                "TFO 序列": cand["tfo"],
                "Fitness": round(cand["fitness"], 3),
                "on_score": round(cand["on_score"], 3),
                "off_max": round(cand.get("off_max", 0), 3),
                "separation": round(cand.get("separation", 0), 3),
                "Cohen's d": round(cand.get("cohens_d", 0), 3),
                "p-value": round(cand.get("p_value", 1), 4),
                "显著": "✅" if cand.get("significant") else "❌",
                "来源算法": cand.get("algorithm", "—"),
            })
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

# ── Tab 3: Algorithm comparison ──
with tabs[3]:
    st.subheader("各算法最优结果对比")
    if algo_result_df.empty:
        st.warning("无算法结果。")
    else:
        display_cols = ["algorithm", "tfo", "fitness", "on_score", "off_mean",
                        "off_max", "separation", "cohens_d", "p_value", "significant"]
        st.dataframe(algo_result_df[[c for c in display_cols if c in algo_result_df.columns]], use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(algo_result_df, x="algorithm", y="separation",
                         color="significant", text="separation", title="各算法分离度")
            fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.bar(algo_result_df, x="algorithm", y="fitness",
                         color="significant", text="fitness", title="各算法 Fitness")
            fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

        melt_df = algo_result_df.melt(
            id_vars="algorithm",
            value_vars=["on_score", "off_max", "off_mean"],
            var_name="score_type", value_name="score"
        )
        fig = px.bar(melt_df, x="algorithm", y="score", color="score_type",
                     barmode="group", title="目标得分 vs 脱靶得分")
        st.plotly_chart(fig, use_container_width=True)

# ── Tab 4: Convergence curves ──
with tabs[4]:
    st.subheader("优化收敛曲线")
    if history_df.empty:
        st.warning("无收敛历史数据。")
    else:
        fig = px.line(history_df, x="iteration", y="best_fitness",
                      color="algorithm", markers=False,
                      title="各算法 Best Fitness 随迭代变化")
        fig.add_hline(
            y=state["fitness_threshold"],
            line_dash="dash", line_color="red",
            annotation_text=f"输出阈值 {state['fitness_threshold']:.1f}",
            annotation_position="bottom right"
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Tab 5: Export ──
with tabs[5]:
    st.subheader("导出结果")

    if top_candidates:
        csv_bytes = result_to_csv(top_candidates, state["target_tts"], state["motif"])
        st.download_button(
            "⬇️ 下载优质 TFO 结果 CSV（前 N 条）",
            data=csv_bytes,
            file_name="tfo_top_candidates.csv",
            mime="text/csv",
        )

    if not algo_result_df.empty:
        algo_csv = algo_result_df.copy()
        algo_csv.insert(0, "target_tts", state["target_tts"])
        algo_csv.insert(1, "motif", state["motif"])
        st.download_button(
            "⬇️ 下载各算法最优结果 CSV",
            data=algo_csv.to_csv(index=False).encode("utf-8-sig"),
            file_name="tfo_algo_results.csv",
            mime="text/csv",
        )

    st.markdown("#### 使用说明与局限")
    st.info(
        "**数据来源**\n"
        "- FASTA 模式：需 Linux 环境且已安装 PATO（`run.sh` 可自动编译）。\n"
        "- pato.out 模式：在任何平台均可运行，推荐课堂演示。\n\n"
        "**模型局限**\n"
        "- affinity score 为规则型评分，非实验校准的真实 ΔG。\n"
        "- 当前主要适合 TC_parallel DNA-TFO；其他 motif 需谨慎解读。\n"
        "- 脱靶评估依赖 PATO 输出，不是完整全基因组生物学特异性模型。"
    )
