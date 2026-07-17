"""
TFO Designer - 四种优化算法对比（v3 最终版）
改进：
  1. 相似度筛选：只保留相似度高于阈值的脱靶序列
  2. 优化算法早停：评估过程中提前终止表现差的候选
  3. 清除缓存隔离：每个算法独立缓存
  4. 调整惩罚权重
"""

import random
import time
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from abc import ABC, abstractmethod
from scipy import stats
import sys

# 尝试导入 tqdm
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


# ============================================================
# 简易进度条
# ============================================================

class SimpleProgress:
    def __init__(self, total, desc="", width=40):
        self.total = total
        self.desc = desc
        self.width = width
        self.current = 0
        self.start_time = time.time()
    
    def update(self, n=1):
        self.current += n
        self._print_progress(self.current)
    
    def set_postfix(self, **kwargs):
        pass
    
    def close(self):
        self._print_progress(self.total)
        print()
    
    def _print_progress(self, current):
        percent = min(current / self.total, 1.0)
        filled = int(self.width * percent)
        bar = '█' * filled + '░' * (self.width - filled)
        elapsed = time.time() - self.start_time
        if current > 0:
            eta = elapsed / current * (self.total - current)
        else:
            eta = 0
        sys.stdout.write(f'\r{self.desc} |{bar}| {current}/{self.total} [{elapsed:.1f}s<{eta:.1f}s]')
        sys.stdout.flush()


def create_progress(total, desc="进度"):
    if TQDM_AVAILABLE:
        return tqdm(total=total, desc=desc, ncols=80, unit="代")
    else:
        return SimpleProgress(total, desc)


# ============================================================
# 1. 核心数据
# ============================================================

HOOGSTEEN_PAIRS = {
    'TC_parallel': {'T': 'A', 'C': 'G'},
    'AG_antiparallel': {'A': 'A', 'G': 'G'},
    'TG_mixed': {'T': 'A', 'G': 'G'},
    'UC_parallel': {'U': 'A', 'C': 'G'},
    'UG_mixed': {'U': 'A', 'G': 'G'},
}

TRIPLET_WEIGHTS = {
    ('T', 'A'): 1.00, ('C', 'G'): 1.20, ('A', 'A'): 0.90,
    ('G', 'G'): 1.10, ('U', 'A'): 1.00,
}

DNA_BASES = ['A', 'T', 'C', 'G']
RNA_BASES = ['A', 'U', 'C', 'G']


class PenaltyWeights:
    def __init__(self):
        self.mismatch = 1.5
        self.mismatch_center = 2.0
        self.consecutive_mismatch = 2.0
        self.pH_penalty = 1.0
        self.ion_penalty = 1.0
        self.g4_risk = 6.0
        self.hairpin_risk = 2.0
        self.mixed_motif = 0.5
        self.off_target = 10.0


# ============================================================
# 2. 序列工具
# ============================================================

def generate_initial_tfo(tts: str, motif: str) -> str:
    pairs = HOOGSTEEN_PAIRS[motif]
    tfo = []
    for base in tts:
        found = False
        for tfo_b, tts_b in pairs.items():
            if tts_b == base:
                tfo.append(tfo_b)
                found = True
                break
        if not found:
            tfo.append(base)
    result = ''.join(tfo)
    if 'antiparallel' in motif:
        result = result[::-1]
    return result


# ============================================================
# 3. 序列相似性计算（带早停）
# ============================================================

def kmer_similarity(seq1: str, seq2: str, k: int = 5) -> float:
    """k-mer 相似度计算"""
    if len(seq1) < k or len(seq2) < k:
        return _simple_identity(seq1, seq2)
    
    def get_kmers(s, k):
        return set(s[i:i+k] for i in range(len(s) - k + 1))
    
    kmers1 = get_kmers(seq1, k)
    kmers2 = get_kmers(seq2, k)
    
    if not kmers1 or not kmers2:
        return 0.0
    
    intersection = kmers1 & kmers2
    union = kmers1 | kmers2
    
    jaccard = len(intersection) / len(union) if union else 0.0
    
    freq_weight = 0.0
    for kmer in intersection:
        count1 = sum(1 for i in range(len(seq1)-k+1) if seq1[i:i+k] == kmer)
        count2 = sum(1 for i in range(len(seq2)-k+1) if seq2[i:i+k] == kmer)
        freq_weight += min(count1, count2)
    
    freq_weight = freq_weight / max(len(seq1), len(seq2)) if max(len(seq1), len(seq2)) > 0 else 0.0
    
    return 0.6 * jaccard + 0.4 * freq_weight


def sliding_window_similarity(seq1: str, seq2: str, k: int = 5, early_stop_threshold: float = 0.95) -> float:
    """
    滑动窗口相似性（带早停）
    
    如果某个窗口的相似度已经超过阈值，直接返回该值，不再继续扫描。
    """
    n1, n2 = len(seq1), len(seq2)
    
    if n1 > n2:
        return sliding_window_similarity(seq2, seq1, k, early_stop_threshold)
    
    if n1 == 0 or n2 == 0:
        return 0.0
    
    best_sim = 0.0
    for i in range(n2 - n1 + 1):
        window = seq2[i:i+n1]
        sim = kmer_similarity(seq1, window, k)
        if sim > best_sim:
            best_sim = sim
            # ★ 早停：如果已经非常相似，提前终止
            if best_sim >= early_stop_threshold:
                return best_sim
    
    return best_sim


def _simple_identity(seq1: str, seq2: str) -> float:
    if len(seq1) == 0 or len(seq2) == 0:
        return 0.0
    min_len = min(len(seq1), len(seq2))
    matches = sum(1 for i in range(min_len) if seq1[i] == seq2[i])
    return matches / max(len(seq1), len(seq2))


# ============================================================
# 4. 亲和力评分（无全局缓存，每个优化器独立）
# ============================================================

def calculate_affinity(tfo: str, tts: str, motif: str, w: PenaltyWeights, cache: dict = None) -> float:
    """计算亲和力，支持独立缓存"""
    if cache is not None:
        cache_key = (tfo, tts, motif)
        if cache_key in cache:
            return cache[cache_key]
    
    pairs = HOOGSTEEN_PAIRS[motif]
    n = len(tfo)
    if len(tts) != n:
        result = -float('inf')
        if cache is not None:
            cache[(tfo, tts, motif)] = result
        return result

    triplet = 0
    match_flags = []
    c_count = 0
    for tb, ttb in zip(tfo, tts):
        if pairs.get(tb) == ttb:
            triplet += TRIPLET_WEIGHTS.get((tb, ttb), 1.0)
            match_flags.append(True)
            if tb == 'C':
                c_count += 1
        else:
            match_flags.append(False)

    stacking = 0
    run = 0
    for i, ok in enumerate(match_flags):
        if ok:
            run += 1
            if i > 0 and match_flags[i-1]:
                stacking += 0.15
            if run >= 3:
                stacking += 0.05
        else:
            run = 0

    length_bonus = 2.0 if 15 <= n <= 30 else (0.5 if 12 <= n < 15 or 30 < n <= 35 else -1.0)

    mismatch_penalty = 0
    consecutive = 0
    cs, ce = int(n * 0.3), int(n * 0.7)
    for i, ok in enumerate(match_flags):
        if not ok:
            consecutive += 1
            p = w.mismatch * (w.mismatch_center if cs <= i <= ce else 1.0)
            mismatch_penalty += p
        else:
            if consecutive >= 2:
                mismatch_penalty += w.consecutive_mismatch * (consecutive - 1)
            consecutive = 0
    if consecutive >= 2:
        mismatch_penalty += w.consecutive_mismatch * (consecutive - 1)

    ph_pen = c_count * max(0, 7.2 - 6.3) * 0.25 * w.pH_penalty if c_count else 0

    g4_pen = 0
    g_run = 0
    for b in tfo:
        g_run = g_run + 1 if b == 'G' else 0
        if g_run >= 4:
            g4_pen = w.g4_risk
            break

    hairpin_pen = 0
    comp = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C', 'U': 'A'}
    if n >= 12:
        for k in range(min(6, n // 2), 3, -1):
            seen = set()
            for i in range(n - k + 1):
                frag = tfo[i:i+k]
                if frag in seen:
                    continue
                seen.add(frag)
                rc = ''.join(comp.get(b, b) for b in frag)[::-1]
                if rc in seen:
                    hairpin_pen = w.hairpin_risk
                    break
            if hairpin_pen:
                break

    mixed_pen = 0
    if 'mixed' in motif:
        bases = set('TG')
        mixed_pen = sum(1 for a, b in zip(tfo, tfo[1:]) if a in bases and b in bases and a != b) * w.mixed_motif

    result = triplet + stacking + length_bonus - mismatch_penalty - ph_pen - 0 - g4_pen - hairpin_pen - mixed_pen
    
    if cache is not None:
        cache[(tfo, tts, motif)] = result
    return result


def evaluate_off_targets_with_early_stop(
    tfo: str, 
    off_list: List[str], 
    motif: str, 
    w: PenaltyWeights,
    cache: dict = None,
    target_score: float = None,
    early_stop_threshold: float = None
):
    """
    脱靶评估（带早停）
    
    早停策略：
    1. 如果已经找到的脱靶分数超过阈值，停止评估
    2. 如果目标分数已知，且某个脱靶分数超过目标分数的80%，停止评估（说明特异性差）
    """
    scores = []
    n_tfo = len(tfo)
    max_allowed = early_stop_threshold if early_stop_threshold else float('inf')
    
    for otts in off_list:
        if len(otts) < n_tfo:
            continue
        
        best = -float('inf')
        # 对每条脱靶序列进行滑动窗口扫描
        for i in range(len(otts) - n_tfo + 1):
            score = calculate_affinity(tfo, otts[i:i+n_tfo], motif, w, cache)
            if score > best:
                best = score
                # 窗口早停：如果已经很高，不需要继续扫描
                if target_score and score > target_score * 0.9:
                    break
        
        if best > -float('inf'):
            scores.append(best)
            
            # ★ 关键早停：如果某个脱靶分数太高，说明这个TFO特异性差
            if best >= max_allowed:
                break
            
            # 如果目标分数已知，且脱靶分数接近目标分数
            if target_score and best > target_score * 0.85:
                break
    
    arr = np.array(scores) if scores else np.array([-10])
    return np.mean(arr), np.max(arr), arr


def fitness_with_early_stop(
    tfo: str, 
    target: str, 
    off_list: List[str], 
    motif: str, 
    w: PenaltyWeights,
    cache: dict = None,
    worst_acceptable: float = -float('inf')
) -> float:
    """
    综合适应度（带早停）
    
    worst_acceptable: 如果当前分数已经低于此值，直接返回（不浪费计算）
    """
    # 先计算目标亲和力
    on = calculate_affinity(tfo, target, motif, w, cache)
    
    # ★ 早停：如果目标亲和力本身就很差，直接返回
    if on < -10:
        return on
    
    # 脱靶评估（带早停）
    # 如果目标分数为30，则脱靶分数超过24（80%）就停止
    off_threshold = max(on * 0.8, 5)  # 脱靶分数超过目标的80%或5分就停止
    _, off_max, _ = evaluate_off_targets_with_early_stop(
        tfo, off_list, motif, w, cache, 
        target_score=on, 
        early_stop_threshold=off_threshold
    )
    
    spec_pen = 0
    if off_max > -float('inf') and on > -float('inf'):
        sep = on / max(off_max, 0.01)
        if sep < 1.5:
            spec_pen = w.off_target * (1.5 - sep)
    
    return on - spec_pen


# ============================================================
# 5. PATO 解析与脱靶选择（相似度阈值过滤）
# ============================================================

def parse_pato(path: str) -> List[str]:
    """解析 PATO 文件"""
    seqs = []
    try:
        with open(path) as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"错误: 找不到文件 {path}")
        return seqs
    
    start = 0
    for i, line in enumerate(lines):
        if line.startswith('# Duplex-ID') or line.startswith('Duplex-ID'):
            start = i + 1
            break
    for line in lines[start:]:
        parts = line.strip().split('\t')
        if len(parts) >= 10:
            s = parts[9].strip()
            if s and all(c in 'ATCG' for c in s):
                seqs.append(s)
    return seqs


def prepare_off_targets_filtered(
    all_tts: List[str], 
    target: str, 
    max_off: int = 200,
    k: int = 5,
    similarity_threshold: float = 0.3,  # ★ 相似度阈值：低于此值的不要
    min_length: int = None
) -> List[str]:
    """
    基于序列相似性筛选脱靶序列
    
    流程：
    1. 排除自身和反向互补
    2. 排除过短序列
    3. 计算相似度并排序
    4. ★ 只保留相似度 >= threshold 的序列
    5. 如果超过max_off，取最相似的max_off条
    """
    if min_length is None:
        min_length = len(target)
    
    comp = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
    target_rc = ''.join(comp.get(b, b) for b in target)[::-1]
    
    # 筛选候选
    candidates = []
    excluded_self = 0
    excluded_short = 0
    
    for s in all_tts:
        if s == target or s == target_rc:
            excluded_self += 1
            continue
        if len(s) < min_length:
            excluded_short += 1
            continue
        candidates.append(s)
    
    print(f"    总序列: {len(all_tts)}, 排除自身/RC: {excluded_self}, 排除过短: {excluded_short}")
    print(f"    候选序列: {len(candidates)} 条")
    
    if len(candidates) == 0:
        print("    警告: 没有候选脱靶序列")
        return []
    
    # 计算相似度
    print(f"    正在计算相似度 (k={k}, 阈值={similarity_threshold})...")
    
    similarity_scores = []
    pbar = create_progress(len(candidates), desc="  计算相似度")
    
    below_threshold = 0
    
    try:
        for seq in candidates:
            sim = sliding_window_similarity(target, seq, k, early_stop_threshold=0.95)
            
            # ★ 只保留高于阈值的序列
            if sim >= similarity_threshold:
                similarity_scores.append((sim, seq))
            else:
                below_threshold += 1
            
            pbar.update(1)
            if TQDM_AVAILABLE and below_threshold % 100 == 0:
                pbar.set_postfix({'通过': len(similarity_scores), '过滤': below_threshold})
    finally:
        pbar.close()
    
    print(f"    相似度 >= {similarity_threshold}: {len(similarity_scores)} 条")
    print(f"    相似度 <  {similarity_threshold}: {below_threshold} 条（已过滤）")
    
    if len(similarity_scores) == 0:
        print("    警告: 没有序列通过相似度阈值，降低阈值或检查数据")
        # 放宽阈值，至少取一些序列
        print("    自动放宽阈值到 0.1...")
        return prepare_off_targets_filtered(all_tts, target, max_off, k, 0.1, min_length)
    
    # 按相似度降序排序
    similarity_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 取前max_off条
    if len(similarity_scores) > max_off:
        top_off_targets = [seq for _, seq in similarity_scores[:max_off]]
        top_sims = [s for s, _ in similarity_scores[:max_off]]
    else:
        top_off_targets = [seq for _, seq in similarity_scores]
        top_sims = [s for s, _ in similarity_scores]
    
    print(f"    最终选择: {len(top_off_targets)} 条脱靶序列")
    if top_sims:
        print(f"    相似度范围: [{top_sims[-1]:.4f}, {top_sims[0]:.4f}]")
        print(f"    平均相似度: {np.mean(top_sims):.4f}")
    
    return top_off_targets


# ============================================================
# 6. 优化器基类
# ============================================================

class BaseOptimizer(ABC):
    def __init__(self, target: str, off_list: List[str], motif: str, w: PenaltyWeights, bases: List[str]):
        self.target = target
        self.off_list = off_list
        self.motif = motif
        self.w = w
        self.bases = bases
        self.history = []
        self._cache = {}  # ★ 每个优化器独立的缓存

    def fit(self, tfo):
        return fitness_with_early_stop(tfo, self.target, self.off_list, self.motif, self.w, self._cache)

    def clear_cache(self):
        """清除缓存（防止内存溢出）"""
        if len(self._cache) > 50000:
            self._cache.clear()

    def mutate(self, tfo, rate=0.1):
        seq = list(tfo)
        for i in range(len(seq)):
            if random.random() < rate:
                seq[i] = random.choice(self.bases)
        if random.random() < rate * 0.3 and len(seq) < 50:
            seq.insert(random.randint(0, len(seq)), random.choice(self.bases))
        if random.random() < rate * 0.3 and len(seq) > 10:
            seq.pop(random.randint(0, len(seq) - 1))
        return ''.join(seq)

    @abstractmethod
    def optimize(self, initial: str, max_iter: int, callback=None) -> Dict:
        pass


# ============================================================
# 7. 四种算法
# ============================================================

class GeneticAlgorithm(BaseOptimizer):
    """遗传算法"""
    def __init__(self, *args, pop=60, mr=0.15, cr=0.8, elite=3):
        super().__init__(*args)
        self.pop = pop
        self.mr = mr
        self.cr = cr
        self.elite = elite

    def optimize(self, initial, max_iter=60, callback=None):
        t0 = time.time()
        length = len(initial)
        
        pop = [initial] + [
            ''.join(random.choice(self.bases) for _ in range(length))
            for _ in range(self.pop - 1)
        ]
        best_tfo, best_fit = initial, self.fit(initial)

        pbar = create_progress(max_iter, desc="  GA 优化")
        
        try:
            for gen in range(max_iter):
                # 评估适应度
                fits = []
                for ind in pop:
                    f = self.fit(ind)
                    fits.append(f)
                
                sorted_pairs = sorted(zip(fits, pop), reverse=True)
                fits, pop = [p[0] for p in sorted_pairs], [p[1] for p in sorted_pairs]

                if fits[0] > best_fit:
                    best_fit, best_tfo = fits[0], pop[0]
                
                self.history.append(best_fit)
                if callback:
                    callback(gen + 1, max_iter, best_fit)

                # 新一代
                new_pop = pop[:self.elite]
                while len(new_pop) < self.pop:
                    p1 = max(random.sample(range(len(pop)), min(3, len(pop))), key=lambda i: fits[i])
                    p2 = max(random.sample(range(len(pop)), min(3, len(pop))), key=lambda i: fits[i])
                    c1, c2 = pop[p1], pop[p2]
                    
                    if random.random() < self.cr and min(len(c1), len(c2)) > 1:
                        pt = random.randint(1, min(len(c1), len(c2)) - 1)
                        c1 = c1[:pt] + c2[pt:min(len(c1), len(c2))]
                        c2 = c2[:pt] + c1[pt:min(len(c1), len(c2))]
                    
                    new_pop.append(self.mutate(c1, self.mr))
                    if len(new_pop) < self.pop:
                        new_pop.append(self.mutate(c2, self.mr))
                
                pop = new_pop[:self.pop]
                
                # 定期清理缓存
                if gen % 10 == 0:
                    self.clear_cache()
                
                pbar.update(1)
                if TQDM_AVAILABLE:
                    pbar.set_postfix({'最佳': f'{best_fit:.2f}'})
        finally:
            pbar.close()

        return {
            "algo": "GA",
            "tfo": best_tfo,
            "fitness": best_fit,
            "iter": len(self.history),
            "time": time.time() - t0
        }


class SimulatedAnnealing(BaseOptimizer):
    """模拟退火"""
    def __init__(self, *args, T=5.0, cool=0.97, mr=0.2):
        super().__init__(*args)
        self.T = T
        self.cool = cool
        self.mr = mr

    def optimize(self, initial, max_iter=200, callback=None):
        t0 = time.time()
        curr, curr_f = initial, self.fit(initial)
        best, best_f = curr, curr_f
        T = self.T

        pbar = create_progress(max_iter, desc="  SA 优化")
        
        try:
            for i in range(max_iter):
                nb = self.mutate(curr, self.mr)
                nb_f = self.fit(nb)
                delta = nb_f - curr_f
                
                if delta > 0 or random.random() < np.exp(delta / max(T, 0.001)):
                    curr, curr_f = nb, nb_f
                    if curr_f > best_f:
                        best, best_f = curr, curr_f
                
                T *= self.cool
                self.history.append(best_f)
                if callback:
                    callback(i + 1, max_iter, best_f)
                
                if i % 50 == 0:
                    self.clear_cache()
                
                pbar.update(1)
                if TQDM_AVAILABLE:
                    pbar.set_postfix({'最佳': f'{best_f:.2f}', 'T': f'{T:.4f}'})
        finally:
            pbar.close()

        return {
            "algo": "SA",
            "tfo": best,
            "fitness": best_f,
            "iter": len(self.history),
            "time": time.time() - t0
        }


class ParticleSwarmOptimization(BaseOptimizer):
    """粒子群优化"""
    def __init__(self, *args, n_p=30, inertia=0.7, c1=1.5, c2=1.5, mr=0.1):
        super().__init__(*args)
        self.n_p = n_p
        self.inertia = inertia
        self.c1 = c1
        self.c2 = c2
        self.mr = mr

    def _encode(self, tfo):
        m = len(self.bases)
        n = len(tfo)
        mat = np.zeros((n, m))
        for i, b in enumerate(tfo):
            if b in self.bases:
                mat[i, self.bases.index(b)] = 1
        return mat

    def _decode(self, mat):
        seq = []
        for row in mat:
            p = np.exp(row - np.max(row))
            p /= p.sum()
            seq.append(self.bases[np.random.choice(len(self.bases), p=p)])
        return ''.join(seq)

    def _decode_best(self, mat):
        return ''.join(self.bases[np.argmax(row)] for row in mat)

    def optimize(self, initial, max_iter=80, callback=None):
        t0 = time.time()
        n, m = len(initial), len(self.bases)
        
        pos = [self._encode(initial) for _ in range(self.n_p)]
        vel = [np.random.randn(n, m) * 0.1 for _ in range(self.n_p)]
        
        pbest_pos = [p.copy() for p in pos]
        pbest_fit = [self.fit(self._decode_best(p)) for p in pos]
        
        gbest_idx = np.argmax(pbest_fit)
        gbest_pos = pbest_pos[gbest_idx].copy()
        gbest_fit = pbest_fit[gbest_idx]
        gbest_tfo = self._decode_best(pbest_pos[gbest_idx])

        pbar = create_progress(max_iter, desc="  PSO优化")
        
        try:
            for gen in range(max_iter):
                for i in range(self.n_p):
                    r1, r2 = np.random.rand(n, m), np.random.rand(n, m)
                    vel[i] = (self.inertia * vel[i] + 
                             self.c1 * r1 * (pbest_pos[i] - pos[i]) + 
                             self.c2 * r2 * (gbest_pos - pos[i]))
                    pos[i] += vel[i]
                    
                    tfo = self._decode(pos[i])
                    fit = self.fit(tfo)
                    
                    if fit > pbest_fit[i]:
                        pbest_fit[i], pbest_pos[i] = fit, pos[i].copy()
                        if fit > gbest_fit:
                            gbest_fit, gbest_pos, gbest_tfo = fit, pos[i].copy(), tfo
                
                self.history.append(gbest_fit)
                if callback:
                    callback(gen + 1, max_iter, gbest_fit)
                
                if gen % 20 == 0:
                    self.clear_cache()
                
                pbar.update(1)
                if TQDM_AVAILABLE:
                    pbar.set_postfix({'全局最佳': f'{gbest_fit:.2f}'})
        finally:
            pbar.close()

        return {
            "algo": "PSO",
            "tfo": gbest_tfo,
            "fitness": gbest_fit,
            "iter": len(self.history),
            "time": time.time() - t0
        }


class MonteCarloTreeSearch(BaseOptimizer):
    """蒙特卡洛树搜索"""
    def __init__(self, *args, n_sim=500, expl=2.0):
        super().__init__(*args)
        self.n_sim = n_sim
        self.expl = expl

    def optimize(self, initial, max_iter=50, callback=None):
        t0 = time.time()
        n, m = len(initial), len(self.bases)
        Q = np.zeros((n, m))
        N = np.zeros((n, m))
        best_tfo, best_fit = initial, self.fit(initial)
        
        sim_per_iter = self.n_sim // max_iter

        pbar = create_progress(max_iter, desc="  MCTS优化")
        
        try:
            for gen in range(max_iter):
                for _ in range(sim_per_iter):
                    tfo_list = []
                    for pos in range(n):
                        if np.sum(N[pos]) == 0:
                            idx = random.randrange(m)
                        else:
                            total_N = np.sum(N[pos])
                            ucb = np.array([
                                Q[pos, j] / max(N[pos, j], 1) + 
                                self.expl * np.sqrt(np.log(total_N) / max(N[pos, j], 1))
                                if N[pos, j] > 0 else float('inf')
                                for j in range(m)
                            ])
                            idx = np.argmax(ucb)
                        tfo_list.append(self.bases[idx])
                        N[pos, idx] += 1
                    
                    tfo = ''.join(tfo_list)
                    fit = self.fit(tfo)
                    
                    for pos in range(n):
                        Q[pos, self.bases.index(tfo[pos])] += fit
                    
                    if fit > best_fit:
                        best_fit, best_tfo = fit, tfo

                avg_Q = Q / np.maximum(N, 1)
                best_from_avg = ''.join(self.bases[np.argmax(avg_Q[i])] for i in range(n))
                fit_avg = self.fit(best_from_avg)
                
                if fit_avg > best_fit:
                    best_fit, best_tfo = fit_avg, best_from_avg
                
                self.history.append(best_fit)
                if callback:
                    callback(gen + 1, max_iter, best_fit)
                
                if gen % 10 == 0:
                    self.clear_cache()
                
                pbar.update(1)
                if TQDM_AVAILABLE:
                    pbar.set_postfix({'最佳': f'{best_fit:.2f}'})
        finally:
            pbar.close()

        return {
            "algo": "MCTS",
            "tfo": best_tfo,
            "fitness": best_fit,
            "iter": len(self.history),
            "time": time.time() - t0
        }


# ============================================================
# 8. 评估
# ============================================================

def evaluate(result: Dict, target: str, off_list: List[str], motif: str, w: PenaltyWeights) -> Dict:
    """统计评估"""
    tfo = result["tfo"]
    
    # 使用独立缓存进行评估
    eval_cache = {}
    on = calculate_affinity(tfo, target, motif, w, eval_cache)
    off_mean, off_max, off_scores = evaluate_off_targets_with_early_stop(
        tfo, off_list, motif, w, eval_cache
    )
    
    if len(off_scores) >= 3:
        _, p = stats.ttest_1samp(off_scores, on)
        p /= 2
    else:
        p = 1.0
    
    d = (on - off_mean) / np.sqrt((np.std(off_scores)**2 + 0.01) / 2) if len(off_scores) > 1 else float('inf')
    sep = on / max(off_max, 0.01) if off_max > -float('inf') else float('inf')
    
    return {
        **result,
        "on_score": on,
        "off_mean": off_mean,
        "off_max": off_max,
        "cohens_d": d,
        "p_value": p if not np.isnan(p) else 1.0,
        "separation": sep,
        "significant": p < 0.05 and d > 2.0 and sep > 1.5
    }


# ============================================================
# 9. 主程序
# ============================================================

def main():
    # ===== 命令行参数（或默认值） =====
    import argparse
    parser = argparse.ArgumentParser(description="TFO Designer CLI")
    parser.add_argument("--pato",    default="pato.out",
                        help="PATO 输出文件路径（默认: pato.out）")
    parser.add_argument("--target",  default="GGAGAAGGGGAGAAGAGGAAAGTGAGG",
                        help="目标 TTS 序列")
    parser.add_argument("--motif",   default="TC_parallel",
                        choices=list(HOOGSTEEN_PAIRS.keys()),
                        help="基序类型")
    parser.add_argument("--max_off", type=int, default=200,
                        help="最多考虑的脱靶序列数")
    parser.add_argument("--n_out",   type=int, default=5,
                        help="输出的 TFO 序列数量（取 fitness 最高的前 N 条）")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="输出 fitness 阈值")
    parser.add_argument("--max_iter", type=int, default=60,
                        help="每个算法的迭代次数")
    args = parser.parse_args()

    PATO_PATH            = args.pato
    TARGET_TTS           = args.target.upper()
    MOTIF                = args.motif
    MAX_OFF_TARGETS      = args.max_off
    N_OUTPUT             = args.n_out
    FITNESS_THRESHOLD    = args.threshold
    KMER_SIZE            = 5
    SIMILARITY_THRESHOLD = 0.3
    MAX_ITER             = args.max_iter

    # 惩罚权重
    w = PenaltyWeights()
    w.mismatch = 1.0
    w.off_target = 64.0
    w.mismatch_center = 2.5

    print("=" * 60)
    print("TFO Designer - 四种优化算法对比 (v3 最终版)")
    print("=" * 60)

    # 加载数据
    print(f"\n[1] 加载 PATO 文件: {PATO_PATH}")
    all_tts = parse_pato(PATO_PATH)
    
    if not all_tts:
        print("错误: 未能提取序列，请检查文件路径和格式。")
        return
    
    print(f"    共 {len(all_tts)} 条序列")

    # 基于相似性选择脱靶序列（带阈值过滤）
    print(f"\n[2] 相似度筛选脱靶序列 (阈值={SIMILARITY_THRESHOLD})...")
    off_targets = prepare_off_targets_filtered(
        all_tts, TARGET_TTS, MAX_OFF_TARGETS, KMER_SIZE, SIMILARITY_THRESHOLD
    )
    
    if not off_targets:
        print("错误: 没有可用的脱靶序列")
        return

    initial_tfo = generate_initial_tfo(TARGET_TTS, MOTIF)
    print(f"\n[3] 目标信息")
    print(f"    目标 TTS: {TARGET_TTS} (长度: {len(TARGET_TTS)})")
    print(f"    初始 TFO: {initial_tfo}")
    print(f"    基序类型: {MOTIF}")
    print(f"    脱靶数量: {len(off_targets)}")

    # 初始评估
    print(f"\n[4] 初始序列评估...")
    init_eval = evaluate(
        {"tfo": initial_tfo, "fitness": fitness_with_early_stop(initial_tfo, TARGET_TTS, off_targets, MOTIF, w, {}),
         "iter": 0, "time": 0, "algo": "初始序列"},
        TARGET_TTS, off_targets, MOTIF, w
    )
    print(f"    初始适应度: {init_eval['fitness']:.2f}")
    print(f"    目标亲和力: {init_eval['on_score']:.2f}")
    print(f"    脱靶最大值: {init_eval['off_max']:.2f}")
    print(f"    分离度:     {init_eval['separation']:.2f}")

    # 运行四种算法
    print(f"\n[5] 运行优化算法...")
    print("-" * 60)
    
    bases = DNA_BASES
    
    algorithms = [
        GeneticAlgorithm(TARGET_TTS, off_targets, MOTIF, w, bases, pop=60, mr=0.15),
        SimulatedAnnealing(TARGET_TTS, off_targets, MOTIF, w, bases, T=5.0, cool=0.97, mr=0.2),
        ParticleSwarmOptimization(TARGET_TTS, off_targets, MOTIF, w, bases, n_p=30, inertia=0.7),
        MonteCarloTreeSearch(TARGET_TTS, off_targets, MOTIF, w, bases, n_sim=500),
    ]

    results = []
    algo_names = ["GA", "SA", "PSO", "MCTS"]
    candidate_pool = {}   # tfo -> evaled dict
    
    for i, algo in enumerate(algorithms):
        raw = algo.optimize(initial_tfo, MAX_ITER)
        evaled = evaluate(raw, TARGET_TTS, off_targets, MOTIF, w)
        evaled["algo"] = algo_names[i]
        results.append(evaled)
        
        print(f"  {algo_names[i]} 完成 → 适应度: {evaled['fitness']:.2f} | "
              f"分离度: {evaled['separation']:.2f} | "
              f"TFO: {evaled['tfo'][:20]}... | "
              f"耗时: {evaled['time']:.1f}s")
        
        # Collect candidates above threshold
        if evaled["fitness"] >= FITNESS_THRESHOLD:
            tfo = evaled["tfo"]
            if tfo not in candidate_pool or evaled["fitness"] > candidate_pool[tfo]["fitness"]:
                candidate_pool[tfo] = evaled

    print("-" * 60)

    # 打印对比表
    print("\n" + "=" * 110)
    print(f"算法对比结果（相似度阈值: {SIMILARITY_THRESHOLD}, 脱靶序列: {len(off_targets)} 条）")
    print("-" * 110)
    header = f"{'算法':<8} {'适应度':>8} {'目标分':>8} {'脱靶均值':>8} {'脱靶最大':>8} {'分离度':>8} {'Cohen d':>8} {'p值':>8} {'耗时(s)':>8} {'显著':>6}"
    print(header)
    print("-" * 110)

    all_res = [init_eval] + results
    for r in all_res:
        sig = "✓" if r["significant"] else "✗"
        print(f"{r['algo']:<8} {r['fitness']:>8.2f} {r['on_score']:>8.2f} "
              f"{r['off_mean']:>8.2f} {r['off_max']:>8.2f} "
              f"{r['separation']:>8.2f} {r['cohens_d']:>8.2f} "
              f"{r['p_value']:>8.4f} {r['time']:>8.1f} {sig:>6}")

    print("-" * 110)

    # ── 输出 N 条达标 TFO ──
    sorted_candidates = sorted(candidate_pool.values(), key=lambda x: x["fitness"], reverse=True)
    top_n = sorted_candidates[:N_OUTPUT]

    print(f"\n[6] 输出 fitness ≥ {FITNESS_THRESHOLD} 的前 {N_OUTPUT} 条 TFO")
    print("=" * 80)
    if not top_n:
        print(f"    ⚠ 没有候选序列达到 fitness 阈值 {FITNESS_THRESHOLD}，请降低阈值或增加迭代次数。")
    for rank, cand in enumerate(top_n, start=1):
        print(f"  [{rank}] fitness={cand['fitness']:.2f}  on={cand['on_score']:.2f}  "
              f"sep={cand['separation']:.2f}  algo={cand.get('algo','?')}  TFO={cand['tfo']}")
    print("=" * 80)

    # 最优算法
    best = max(results, key=lambda r: r["separation"])
    print(f"\n[7] 算法最优结果: {best['algo']}")
    print(f"    TFO序列:     {best['tfo']}")
    print(f"    目标亲和力:   {best['on_score']:.2f}")
    print(f"    脱靶最大亲和: {best['off_max']:.2f}")
    print(f"    分离度:       {best['separation']:.2f}")
    print(f"    Cohen's d:    {best['cohens_d']:.2f}")
    print(f"    p值:          {best['p_value']:.6f}")
    print(f"    统计显著:     {'是 ✓' if best['significant'] else '否 ✗'}")

    # 对比初始序列和改进
    improvement = best["separation"] - init_eval["separation"]
    print(f"\n    分离度提升: {improvement:+.2f}")

    # 结论
    print(f"\n[7] 结论")
    significant_count = sum(1 for r in results if r["significant"])
    if significant_count >= 2:
        print(f"    {significant_count}/4 算法实现了统计显著性区分，优化成功。")
        best_algo = max(results, key=lambda r: r["separation"])
        print(f"    推荐算法: {best_algo['algo']} (分离度最高)")
    elif significant_count >= 1:
        print(f"    仅 {significant_count}/4 算法实现显著性。")
        print(f"    建议: 增加迭代次数或调整惩罚权重")
    else:
        print("    所有算法均未实现显著性区分。")
        print("    建议:")
        print("      1) 提高 off_target 惩罚权重 (当前: {})".format(w.off_target))
        print("      2) 增加迭代次数 (当前: {})".format(MAX_ITER))
        print("      3) 降低 --threshold 参数")
        print("      3) 降低相似度阈值以增加脱靶序列多样性")
        print("      4) 尝试其他基序类型")

    total_time = sum(r["time"] for r in all_res)
    print(f"\n    总耗时: {total_time:.1f} 秒")
    
    print("\n" + "=" * 60)
    print("优化完成")
    print("=" * 60)


if __name__ == "__main__":
    main()