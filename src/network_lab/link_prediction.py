# -*- coding: utf-8 -*-
"""模块 5：拓扑留出链路预测实验（F）。

本模块只做“关系预测实验 / 拓扑留出验证”，不表示真实未来关系。

核心约束：
- 输入只来自公共 framework.load_graph 清洗后的边表和节点表；
- 随机留出训练边与验证正边，验证正边不进入训练图；
- 负样本从未在原图中出现的候选对中抽样，不与训练边或验证正边重复；
- 五种算法共享同一训练图、同一验证候选和同一负样本；
- 所有特征只在训练图上计算；
- Precision@K / Recall@K / 推荐示例均明确限定在抽样候选集内。

图方向口径：
- Facebook：无向好友图。局部特征把两侧邻居集合视为共同好友；PPR 在每条
  训练无向边的两个方向上随机游走。
- LiveJournal_e1：1% 边抽样的有向关注图。候选对为有向 (src, dst)，共同
  中介 w 必须满足训练图中存在 src->w 与 w->dst；PPR 严格沿 src->dst。
  只有训练图里实际存在的反向边才参与随机游走，不额外镜像。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network_lab.framework import (  # noqa: E402
    GRAPH_VIEW_DIRECTED,
    GRAPH_VIEW_UNDIRECTED_PROJECTION,
    PARQUET_ROOT,
    RESULTS_ROOT,
    GraphInput,
    ModuleScope,
    load_graph,
    resolve_parquet_root,
    results_dir,
    write_csv_file,
    write_module_summary,
)


MODULE = "link_prediction"
ALGORITHM_VERSION = "link-prediction-v1"

ALGORITHM_ORDER = (
    "common_neighbors",
    "jaccard",
    "adamic_adar",
    "resource_allocation",
    "personalized_pagerank",
)
ALGORITHM_LABELS = {
    "common_neighbors": "共同好友/共同中介数",
    "jaccard": "Jaccard",
    "adamic_adar": "Adamic-Adar",
    "resource_allocation": "资源分配",
    "personalized_pagerank": "Personalized PageRank",
}

DEFAULT_VALIDATION_FRACTION = 0.10
DEFAULT_NEGATIVE_RATIO = 1.0
DEFAULT_MAX_EVALUATED_POSITIVES = 500
DEFAULT_K_VALUES = (10, 20, 50)
DEFAULT_EXAMPLE_K = 10
DEFAULT_SPLIT_SEED = 20261230
DEFAULT_CANDIDATE_SEED = 20261231
DEFAULT_NEGATIVE_SEED = 20261232
DEFAULT_PPR_DAMPING = 0.85
DEFAULT_PPR_TOLERANCE = 1e-8
DEFAULT_PPR_MAX_ITER = 30


class InsufficientCandidatePairs(ValueError):
    """图太小或过密，无法生成所需负样本。"""


@dataclass(frozen=True)
class ExperimentConfig:
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION
    negative_ratio: float = DEFAULT_NEGATIVE_RATIO
    max_evaluated_positives: int = DEFAULT_MAX_EVALUATED_POSITIVES
    k_values: tuple[int, ...] = DEFAULT_K_VALUES
    example_k: int = DEFAULT_EXAMPLE_K
    split_seed: int = DEFAULT_SPLIT_SEED
    candidate_seed: int = DEFAULT_CANDIDATE_SEED
    negative_seed: int = DEFAULT_NEGATIVE_SEED
    ppr_damping: float = DEFAULT_PPR_DAMPING
    ppr_tolerance: float = DEFAULT_PPR_TOLERANCE
    ppr_max_iter: int = DEFAULT_PPR_MAX_ITER

    def validate(self) -> None:
        if not 0.0 < float(self.validation_fraction) < 1.0:
            raise ValueError("validation_fraction 必须在 (0, 1) 内")
        if not math.isfinite(float(self.negative_ratio)) or self.negative_ratio <= 0:
            raise ValueError("negative_ratio 必须是正数")
        if int(self.max_evaluated_positives) < 1:
            raise ValueError("max_evaluated_positives 必须大于 0")
        if not self.k_values or any(int(k) < 1 for k in self.k_values):
            raise ValueError("k_values 必须由正整数组成")
        if int(self.example_k) < 1:
            raise ValueError("example_k 必须大于 0")
        if not 0.0 < float(self.ppr_damping) < 1.0:
            raise ValueError("ppr_damping 必须在 (0, 1) 内")
        if not math.isfinite(float(self.ppr_tolerance)) or self.ppr_tolerance <= 0:
            raise ValueError("ppr_tolerance 必须是正数")
        if int(self.ppr_max_iter) < 1:
            raise ValueError("ppr_max_iter 必须大于 0")

    def to_parameters(self) -> dict[str, Any]:
        return {
            "validation_fraction": float(self.validation_fraction),
            "negative_ratio": float(self.negative_ratio),
            "max_evaluated_positives": int(self.max_evaluated_positives),
            "k_values": [int(value) for value in self.k_values],
            "example_k": int(self.example_k),
            "split_seed": int(self.split_seed),
            "candidate_seed": int(self.candidate_seed),
            "negative_seed": int(self.negative_seed),
            "ppr": {
                "damping": float(self.ppr_damping),
                "tolerance": float(self.ppr_tolerance),
                "max_iter": int(self.ppr_max_iter),
                "personalization": "single_source",
                "transition": "row_normalized_training_graph",
                "dangling_policy": "return_to_personalization_source",
                "convergence_metric": "l1_delta",
            },
            "rng": "numpy.random.Generator(PCG64)",
            "tie_break": "src_ascending_then_dst_ascending",
        }


@dataclass(frozen=True)
class CandidateSet:
    train_edges: pd.DataFrame
    validation_edges: pd.DataFrame
    positives: pd.DataFrame
    negatives: pd.DataFrame
    candidates: pd.DataFrame
    original_edges: pd.DataFrame


@dataclass(frozen=True)
class PPRModel:
    nodes: np.ndarray
    transition_t: sparse.csr_matrix
    dangling: np.ndarray
    damping: float
    tolerance: float
    max_iter: int

    def personalized_scores(self, source: int) -> tuple[np.ndarray, int, bool, float]:
        source_pos = int(np.searchsorted(self.nodes, int(source)))
        if source_pos >= len(self.nodes) or int(self.nodes[source_pos]) != int(source):
            raise ValueError("PPR 源节点不在输入节点集内：%s" % source)
        teleport = 1.0 - self.damping
        base = np.zeros(len(self.nodes), dtype=np.float64)
        base[source_pos] = 1.0
        scores = base.copy()
        iterations = 0
        delta = 0.0
        converged = False
        for iterations in range(1, self.max_iter + 1):
            walk = np.asarray(self.transition_t.dot(scores), dtype=np.float64)
            if len(self.dangling):
                # 悬挂节点没有出边，按个人化向量返回源节点，而不是平均撒到所有悬挂点。
                walk += scores[self.dangling].sum() * base
            updated = teleport * base + self.damping * walk
            delta = float(np.abs(updated - scores).sum())
            scores = updated
            if delta <= self.tolerance:
                converged = True
                break
        return scores, iterations, converged, delta


def _clean_edges(edges: pd.DataFrame, *, directed: bool) -> pd.DataFrame:
    """验证并规范化公共图读取器给出的边；用于核心函数与小图测试。"""
    if not isinstance(edges, pd.DataFrame):
        raise TypeError("edges 必须是 pandas.DataFrame")
    if not {"src", "dst"}.issubset(edges.columns):
        raise ValueError("边表必须包含 src、dst 列")
    frame = edges[["src", "dst"]].copy()
    try:
        frame["src"] = frame["src"].astype("int64")
        frame["dst"] = frame["dst"].astype("int64")
    except (TypeError, ValueError) as exc:
        raise ValueError("边表 src、dst 必须是整数") from exc
    frame = frame[frame["src"] != frame["dst"]]
    if not directed:
        low = np.minimum(frame["src"].to_numpy(), frame["dst"].to_numpy())
        high = np.maximum(frame["src"].to_numpy(), frame["dst"].to_numpy())
        frame = pd.DataFrame({"src": low, "dst": high}).astype("int64")
    if len(frame):
        frame = (
            frame.drop_duplicates(["src", "dst"])
            .sort_values(["src", "dst"])
            .reset_index(drop=True)
        )
    else:
        frame = pd.DataFrame(
            {"src": pd.Series(dtype="int64"), "dst": pd.Series(dtype="int64")}
        )
    return frame


def split_train_validation(
    edges: pd.DataFrame,
    *,
    directed: bool,
    validation_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按边随机留出验证正边；验证边从训练图中移除。"""
    clean = _clean_edges(edges, directed=directed)
    edge_count = len(clean)
    if edge_count < 2:
        raise ValueError("至少需要 2 条边才能划分训练边和验证正边")
    if not 0.0 < float(validation_fraction) < 1.0:
        raise ValueError("validation_fraction 必须在 (0, 1) 内")
    validation_count = max(1, int(round(edge_count * float(validation_fraction))))
    validation_count = min(validation_count, edge_count - 1)
    permutation = np.random.default_rng(int(seed)).permutation(edge_count)
    validation_mask = np.zeros(edge_count, dtype=bool)
    validation_mask[permutation[:validation_count]] = True
    train = clean.loc[~validation_mask].reset_index(drop=True)
    validation = clean.loc[validation_mask].reset_index(drop=True)
    return train, validation


def _pair_tuple(row) -> tuple[int, int]:
    return int(row.src), int(row.dst)


def sample_negative_pairs(
    nodes: np.ndarray,
    original_edges: pd.DataFrame,
    *,
    directed: bool,
    count: int,
    seed: int,
) -> pd.DataFrame:
    """从未在原图出现的候选对中均匀抽样负样本。"""
    if int(count) < 0:
        raise ValueError("负样本数量不能为负数")
    node_values = np.unique(np.asarray(nodes, dtype=np.int64))
    if int(count) == 0:
        return pd.DataFrame(
            {"src": pd.Series(dtype="int64"), "dst": pd.Series(dtype="int64")}
        )
    if len(node_values) < 2:
        raise InsufficientCandidatePairs("少于 2 个节点，无法生成负样本")

    edge_set = {
        (int(row.src), int(row.dst))
        for row in _clean_edges(original_edges, directed=directed).itertuples(index=False)
    }
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    selected: set[tuple[int, int]] = set()
    max_attempts = max(1000, int(count) * 1000)
    attempts = 0
    while len(selected) < int(count) and attempts < max_attempts:
        first = int(node_values[int(rng.integers(0, len(node_values)))])
        second = int(node_values[int(rng.integers(0, len(node_values)))])
        attempts += 1
        if first == second:
            continue
        pair = (first, second) if directed else (min(first, second), max(first, second))
        if pair in edge_set or pair in selected:
            continue
        selected.add(pair)
    if len(selected) < int(count):
        raise InsufficientCandidatePairs(
            "无法抽取足够负样本：需要 %d，仅得到 %d" % (int(count), len(selected))
        )
    return (
        pd.DataFrame(sorted(selected), columns=["src", "dst"])
        .astype("int64")
        .sort_values(["src", "dst"])
        .reset_index(drop=True)
    )


def build_candidate_set(
    graph_input: GraphInput,
    config: ExperimentConfig,
) -> CandidateSet:
    """构造严格无泄漏的候选评测集。"""
    config.validate()
    original = _clean_edges(graph_input.edges, directed=graph_input.directed)
    if len(original) < 3:
        raise ValueError("至少需要 3 条清洗后的边")
    train, validation = split_train_validation(
        original,
        directed=graph_input.directed,
        validation_fraction=config.validation_fraction,
        seed=config.split_seed,
    )

    # 验证正边先确定性随机排序，再截取候选上限；排序后统一用于所有算法。
    validation_array = validation[["src", "dst"]].to_numpy(dtype=np.int64)
    order = np.random.default_rng(int(config.candidate_seed)).permutation(len(validation_array))
    chosen = validation_array[order[: min(len(order), int(config.max_evaluated_positives))]]
    chosen = chosen[np.lexsort((chosen[:, 1], chosen[:, 0]))]
    positives = pd.DataFrame(
        {
            "candidate_id": [
                "%s:%d:%d" % (graph_input.tag, int(src), int(dst))
                for src, dst in chosen
            ],
            "dataset": graph_input.dataset,
            "tag": graph_input.tag,
            "src": chosen[:, 0].astype("int64"),
            "dst": chosen[:, 1].astype("int64"),
            "label": 1,
            "split": "validation_positive",
        }
    ).sort_values(["src", "dst"]).reset_index(drop=True)

    negative_count = max(1, int(round(len(positives) * float(config.negative_ratio))))
    negative_pairs = sample_negative_pairs(
        graph_input.nodes,
        original,
        directed=graph_input.directed,
        count=negative_count,
        seed=config.negative_seed,
    )
    negatives = pd.DataFrame(
        {
            "candidate_id": [
                "%s:%d:%d" % (graph_input.tag, int(src), int(dst))
                for src, dst in negative_pairs[["src", "dst"]].itertuples(index=False, name=None)
            ],
            "dataset": graph_input.dataset,
            "tag": graph_input.tag,
            "src": negative_pairs["src"].astype("int64"),
            "dst": negative_pairs["dst"].astype("int64"),
            "label": 0,
            "split": "sampled_non_edge",
        }
    )
    candidates = (
        pd.concat([positives, negatives], ignore_index=True)
        .sort_values(["src", "dst", "label"])
        .reset_index(drop=True)
    )

    train_pairs = set(map(_pair_tuple, train.itertuples(index=False)))
    validation_pairs = set(map(_pair_tuple, validation.itertuples(index=False)))
    original_pairs = set(map(_pair_tuple, original.itertuples(index=False)))
    positive_pairs = set(map(_pair_tuple, positives.itertuples(index=False)))
    negative_candidate_pairs = set(map(_pair_tuple, negatives.itertuples(index=False)))
    if train_pairs & validation_pairs:
        raise AssertionError("内部错误：验证正边仍在训练图中")
    if negative_candidate_pairs & original_pairs:
        raise AssertionError("内部错误：负样本命中原图已有边")
    if negative_candidate_pairs & positive_pairs:
        raise AssertionError("内部错误：负样本与验证正边重复")
    if positive_pairs - validation_pairs:
        raise AssertionError("内部错误：验证候选包含非留出正边")

    return CandidateSet(
        train_edges=train,
        validation_edges=validation,
        positives=positives,
        negatives=negatives,
        candidates=candidates,
        original_edges=original,
    )


class LocalFeatureIndex:
    """训练图邻接索引；有向图分别保存出邻居和入邻居。"""

    def __init__(
        self,
        edges: pd.DataFrame,
        nodes: np.ndarray,
        *,
        directed: bool,
    ):
        self.nodes = np.unique(np.asarray(nodes, dtype=np.int64))
        self.directed = bool(directed)
        self.out_neighbors: dict[int, set[int]] = {}
        self.in_neighbors: dict[int, set[int]] = {}
        if self.directed:
            for row in _clean_edges(edges, directed=True).itertuples(index=False):
                src, dst = int(row.src), int(row.dst)
                self.out_neighbors.setdefault(src, set()).add(dst)
                self.in_neighbors.setdefault(dst, set()).add(src)
        else:
            for row in _clean_edges(edges, directed=False).itertuples(index=False):
                first, second = int(row.src), int(row.dst)
                self.out_neighbors.setdefault(first, set()).add(second)
                self.out_neighbors.setdefault(second, set()).add(first)
        self._degree_cache: dict[int, int] = {}

    def _left(self, node: int) -> set[int]:
        return self.out_neighbors.get(int(node), set())

    def _right(self, node: int) -> set[int]:
        if self.directed:
            return self.in_neighbors.get(int(node), set())
        return self.out_neighbors.get(int(node), set())

    def support_degree(self, node: int) -> int:
        node = int(node)
        if node not in self._degree_cache:
            if self.directed:
                degree = len(
                    self.out_neighbors.get(node, set())
                    | self.in_neighbors.get(node, set())
                )
            else:
                degree = len(self.out_neighbors.get(node, set()))
            self._degree_cache[node] = int(degree)
        return self._degree_cache[node]

    def explain(self, source: int, target: int) -> dict[str, Any]:
        left = self._left(int(source))
        right = self._right(int(target))
        common = sorted(left & right)
        union_size = len(left | right)
        common_count = len(common)
        jaccard = common_count / union_size if union_size else 0.0
        contributions = []
        adamic_adar = 0.0
        resource_allocation = 0.0
        for intermediate in common:
            degree = self.support_degree(intermediate)
            aa_weight = 1.0 / math.log(degree) if degree > 1 else 0.0
            ra_weight = 1.0 / degree if degree > 0 else 0.0
            adamic_adar += aa_weight
            resource_allocation += ra_weight
            contributions.append(
                {
                    "intermediate": int(intermediate),
                    "training_support_degree": int(degree),
                    "common_neighbor_contribution": 1,
                    "adamic_adar_weight": round(aa_weight, 12),
                    "resource_allocation_weight": round(ra_weight, 12),
                }
            )
        return {
            "common_neighbors": [int(value) for value in common],
            "common_neighbors_count": int(common_count),
            "union_size": int(union_size),
            "common_neighbors_score": float(common_count),
            "jaccard": float(jaccard),
            "adamic_adar": float(adamic_adar),
            "resource_allocation": float(resource_allocation),
            "contributions": contributions,
        }


def score_local_features(
    index: LocalFeatureIndex,
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    """在训练图上为每个候选对计算四种局部特征。"""
    if not {"src", "dst"}.issubset(candidates.columns):
        raise ValueError("候选集必须包含 src、dst")
    records = []
    for row in candidates.itertuples(index=False):
        features = index.explain(int(row.src), int(row.dst))
        records.append(
            {
                "common_neighbors": features["common_neighbors_score"],
                "jaccard": features["jaccard"],
                "adamic_adar": features["adamic_adar"],
                "resource_allocation": features["resource_allocation"],
            }
        )
    feature_frame = pd.DataFrame.from_records(records)
    return pd.concat([candidates.reset_index(drop=True), feature_frame], axis=1)


def build_ppr_model(
    train_edges: pd.DataFrame,
    nodes: np.ndarray,
    *,
    directed: bool,
    damping: float,
    tolerance: float,
    max_iter: int,
) -> PPRModel:
    """在训练图上建立 Personalized PageRank 的稀疏转移矩阵。"""
    node_values = np.unique(np.asarray(nodes, dtype=np.int64))
    if len(node_values) == 0:
        raise ValueError("PPR 输入图没有节点")
    clean = _clean_edges(train_edges, directed=True)
    if len(clean):
        src_ids = clean["src"].to_numpy(dtype=np.int64)
        dst_ids = clean["dst"].to_numpy(dtype=np.int64)
        if directed:
            arc_src = src_ids
            arc_dst = dst_ids
        else:
            arc_src = np.concatenate([src_ids, dst_ids])
            arc_dst = np.concatenate([dst_ids, src_ids])
        src_idx = np.searchsorted(node_values, arc_src)
        dst_idx = np.searchsorted(node_values, arc_dst)
        out_degree = np.bincount(src_idx, minlength=len(node_values)).astype(np.int64)
        weights = 1.0 / out_degree[src_idx].astype(np.float64)
        transition = sparse.csr_matrix(
            (weights, (src_idx, dst_idx)),
            shape=(len(node_values), len(node_values)),
            dtype=np.float64,
        )
        transition.sum_duplicates()
    else:
        out_degree = np.zeros(len(node_values), dtype=np.int64)
        transition = sparse.csr_matrix(
            (len(node_values), len(node_values)),
            dtype=np.float64,
        )
    transition_t = transition.transpose().tocsr()
    dangling = np.flatnonzero(out_degree == 0).astype(np.int64)
    return PPRModel(
        nodes=node_values,
        transition_t=transition_t,
        dangling=dangling,
        damping=float(damping),
        tolerance=float(tolerance),
        max_iter=int(max_iter),
    )


def score_personalized_pagerank(
    model: PPRModel,
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    """按候选源节点缓存单源 PPR，返回目标节点得分和迭代信息。"""
    if not {"src", "dst"}.issubset(candidates.columns):
        raise ValueError("候选集必须包含 src、dst")
    score = np.zeros(len(candidates), dtype=np.float64)
    iterations = np.zeros(len(candidates), dtype=np.int64)
    converged = np.zeros(len(candidates), dtype=bool)
    delta = np.zeros(len(candidates), dtype=np.float64)
    probability_mass = np.zeros(len(candidates), dtype=np.float64)
    source_values = candidates["src"].to_numpy(dtype=np.int64)
    target_values = candidates["dst"].to_numpy(dtype=np.int64)
    for source in sorted(int(value) for value in np.unique(source_values)):
        positions = np.flatnonzero(source_values == source)
        scores, used_iterations, is_converged, final_delta = model.personalized_scores(source)
        target_indices = np.searchsorted(model.nodes, target_values[positions])
        if len(target_indices) and not np.array_equal(
            model.nodes[target_indices], target_values[positions]
        ):
            raise ValueError("PPR 候选目标节点不在输入节点集内")
        score[positions] = scores[target_indices]
        iterations[positions] = used_iterations
        converged[positions] = is_converged
        delta[positions] = final_delta
        probability_mass[positions] = float(scores.sum())
    result = candidates.reset_index(drop=True).copy()
    result["personalized_pagerank"] = score
    result["ppr_iterations"] = iterations
    result["ppr_converged"] = converged
    result["ppr_l1_delta"] = delta
    result["ppr_probability_mass"] = probability_mass
    return result


def compute_auc(labels, scores) -> float:
    """带并列平均秩的精确 ROC AUC（等价 Mann-Whitney U）。"""
    truth = np.asarray(labels, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    if truth.ndim != 1 or values.ndim != 1 or len(truth) != len(values):
        raise ValueError("labels 与 scores 必须等长且为一维")
    if len(truth) == 0:
        raise ValueError("AUC 输入不能为空")
    if not np.all(np.isfinite(values)):
        raise ValueError("AUC 分数必须全部有限")
    positive_count = int((truth == 1).sum())
    negative_count = int((truth == 0).sum())
    if positive_count == 0 or negative_count == 0:
        raise ValueError("AUC 同时需要正样本和负样本")
    if not np.all((truth == 0) | (truth == 1)):
        raise ValueError("labels 只能为 0 或 1")

    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    positive_rank_sum = float(ranks[truth == 1].sum())
    auc = (
        positive_rank_sum - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)
    return float(min(1.0, max(0.0, auc)))


def _distribution(values) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        raise ValueError("分数分布不能为空")
    q25, q50, q75 = np.quantile(array, [0.25, 0.5, 0.75])
    return {
        "min": round(float(array.min()), 12),
        "p25": round(float(q25), 12),
        "p50": round(float(q50), 12),
        "p75": round(float(q75), 12),
        "max": round(float(array.max()), 12),
        "mean": round(float(array.mean()), 12),
        "zero_count": int(np.count_nonzero(array == 0.0)),
    }


def evaluate_score_frame(
    score_frame: pd.DataFrame,
    *,
    k_values: tuple[int, ...] | list[int],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """在同一个抽样候选集上计算五种算法的 AUC、P@K、Recall@K 和分布。"""
    if "label" not in score_frame:
        raise ValueError("候选集缺少 label")
    if score_frame.empty:
        raise ValueError("候选集不能为空")
    ks = [int(value) for value in k_values]
    if not ks or any(value < 1 or value > len(score_frame) for value in ks):
        raise ValueError("k_values 必须位于 1 到候选集大小之间")
    labels = score_frame["label"].to_numpy(dtype=np.int64)
    total_positive = int((labels == 1).sum())
    if total_positive == 0 or total_positive == len(labels):
        raise ValueError("候选集必须同时包含正样本和负样本")

    records = []
    csv_rows = []
    for algorithm in ALGORITHM_ORDER:
        if algorithm not in score_frame:
            raise ValueError("缺少算法分数字段：%s" % algorithm)
        scores = score_frame[algorithm].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(scores)):
            raise ValueError("%s 包含 NaN/Infinity" % algorithm)
        auc = compute_auc(labels, scores)
        ranked = score_frame.assign(_score=score_frame[algorithm]).sort_values(
            ["_score", "src", "dst"],
            ascending=[False, True, True],
            kind="mergesort",
        )
        precision_map: dict[str, float] = {}
        recall_map: dict[str, float] = {}
        csv_row: dict[str, Any] = {
            "algorithm": algorithm,
            "label": ALGORITHM_LABELS[algorithm],
            "auc": round(auc, 12),
            "candidate_total": int(len(score_frame)),
            "positive_total": int(total_positive),
            "negative_total": int(len(score_frame) - total_positive),
        }
        for k in ks:
            hits = int((ranked.head(k)["label"].to_numpy(dtype=np.int64) == 1).sum())
            precision = hits / k
            recall = hits / total_positive
            precision_map[str(k)] = round(float(precision), 12)
            recall_map[str(k)] = round(float(recall), 12)
            csv_row["precision_at_%d" % k] = round(float(precision), 12)
            csv_row["recall_at_%d" % k] = round(float(recall), 12)
        distribution = _distribution(scores)
        for key, value in distribution.items():
            csv_row["score_%s" % key] = value
        records.append(
            {
                "algorithm": algorithm,
                "label": ALGORITHM_LABELS[algorithm],
                "auc": round(auc, 12),
                "precision_at_k": precision_map,
                "recall_at_k": recall_map,
                "score_distribution": distribution,
            }
        )
        csv_rows.append(csv_row)
    return records, pd.DataFrame(csv_rows)


def _ranked_frame(score_frame: pd.DataFrame, algorithm: str) -> pd.DataFrame:
    return score_frame.assign(ranking_score=score_frame[algorithm]).sort_values(
        ["ranking_score", "src", "dst"],
        ascending=[False, True, True],
        kind="mergesort",
    )


def build_recommendation_examples(
    score_frame: pd.DataFrame,
    index: LocalFeatureIndex,
    *,
    example_k: int,
    directed: bool,
    config: ExperimentConfig,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """为每种算法生成候选集内 Top-K 推荐及可解释明细。"""
    records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for algorithm in ALGORITHM_ORDER:
        ranked = _ranked_frame(score_frame, algorithm).head(int(example_k))
        for rank, row in enumerate(ranked.itertuples(index=False), start=1):
            explanation = index.explain(int(row.src), int(row.dst))
            score = float(getattr(row, "ranking_score"))
            is_positive = int(row.label) == 1
            if algorithm == "personalized_pagerank":
                transition = (
                    "沿训练图 src→dst 有向边"
                    if directed
                    else "沿无向训练关系的两个方向"
                )
                reason = (
                    "Personalized PageRank：从源节点 %d 出发，%s随机游走；"
                    "阻尼 %.2f、L1 容差 %.1e、最多 %d 轮。"
                    % (
                        int(row.src),
                        transition,
                        config.ppr_damping,
                        config.ppr_tolerance,
                        config.ppr_max_iter,
                    )
                )
            elif explanation["common_neighbors_count"] == 0:
                reason = (
                    "训练图中没有满足中间关系条件的共同中介，"
                    "共同好友/共同中介数、Jaccard、AA、资源分配均为 0。"
                )
            else:
                reason = (
                    "训练图中有 %d 个共同中介；每个中介按训练支撑度贡献 "
                    "CN=1、AA=1/ln(deg)、RA=1/deg。"
                    % explanation["common_neighbors_count"]
                )
            if algorithm in {
                "common_neighbors",
                "jaccard",
                "adamic_adar",
                "resource_allocation",
                "personalized_pagerank",
            }:
                local_contributions = explanation["contributions"]
            records.append(
                {
                    "algorithm": algorithm,
                    "algorithm_label": ALGORITHM_LABELS[algorithm],
                    "rank": int(rank),
                    "candidate_id": str(row.candidate_id),
                    "src": int(row.src),
                    "dst": int(row.dst),
                    "score": round(score, 12),
                    "is_positive_validation_edge": bool(is_positive),
                    "hit": bool(is_positive),
                    "common_neighbors": explanation["common_neighbors"],
                    "common_neighbors_count": explanation["common_neighbors_count"],
                    "union_size": explanation["union_size"],
                    "local_feature_values": {
                        "common_neighbors": explanation["common_neighbors_score"],
                        "jaccard": explanation["jaccard"],
                        "adamic_adar": explanation["adamic_adar"],
                        "resource_allocation": explanation["resource_allocation"],
                    },
                    "contributions": local_contributions,
                    "ppr_iterations": int(row.ppr_iterations)
                    if algorithm == "personalized_pagerank"
                    else None,
                    "ppr_converged": bool(row.ppr_converged)
                    if algorithm == "personalized_pagerank"
                    else None,
                    "reason": reason,
                }
            )
            csv_rows.append(
                {
                    "algorithm": algorithm,
                    "algorithm_label": ALGORITHM_LABELS[algorithm],
                    "rank": int(rank),
                    "candidate_id": str(row.candidate_id),
                    "src": int(row.src),
                    "dst": int(row.dst),
                    "score": round(score, 12),
                    "is_positive_validation_edge": bool(is_positive),
                    "hit": bool(is_positive),
                    "common_neighbors_count": explanation["common_neighbors_count"],
                    "common_neighbors": ";".join(
                        str(value) for value in explanation["common_neighbors"]
                    ),
                    "reason": reason,
                }
            )
    return records, pd.DataFrame(csv_rows)


def _tag_view(tag: str) -> str:
    dataset = str(tag).split("_", 1)[0]
    if dataset == "facebook":
        return GRAPH_VIEW_UNDIRECTED_PROJECTION
    if dataset == "livejournal":
        return GRAPH_VIEW_DIRECTED
    raise ValueError("仅支持 facebook / livejournal_e1 tag：%s" % tag)


def _round_or_none(value, digits: int = 6):
    if value is None:
        return None
    number = float(value)
    return round(number, digits) if math.isfinite(number) else None


def run_link_prediction(
    tag: str = "facebook",
    *,
    config: ExperimentConfig | None = None,
    data_root: str | Path = PARQUET_ROOT,
    results_root: str | Path = RESULTS_ROOT,
    generated_at_utc: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """在公开 DWD 图上运行完整拓扑留出实验并写入正式结果。"""
    config = config or ExperimentConfig()
    config.validate()
    started = time.perf_counter()
    results_root = Path(results_root)
    parquet_root = resolve_parquet_root(data_root)
    view = _tag_view(tag)
    graph_input = load_graph(tag, view=view, parquet_root=parquet_root)
    if len(graph_input.edges) < 3:
        raise ValueError("清洗后的输入边不足以进行链路预测实验")

    candidates = build_candidate_set(graph_input, config)
    index = LocalFeatureIndex(
        candidates.train_edges,
        graph_input.nodes,
        directed=graph_input.directed,
    )
    score_frame = score_local_features(index, candidates.candidates)
    ppr_model = build_ppr_model(
        candidates.train_edges,
        graph_input.nodes,
        directed=graph_input.directed,
        damping=config.ppr_damping,
        tolerance=config.ppr_tolerance,
        max_iter=config.ppr_max_iter,
    )
    score_frame = score_personalized_pagerank(ppr_model, score_frame)

    # 检查所有分数均为有限非负数；任一算法异常时直接失败，不写半成品摘要。
    for algorithm in ALGORITHM_ORDER:
        values = score_frame[algorithm].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("%s 产生非法分数" % algorithm)

    metric_records, metrics_csv = evaluate_score_frame(
        score_frame, k_values=config.k_values
    )
    example_records, examples_csv = build_recommendation_examples(
        score_frame,
        index,
        example_k=config.example_k,
        directed=graph_input.directed,
        config=config,
    )

    score_output = score_frame.copy()
    output_dir = results_dir(MODULE, results_root)
    filenames = {
        "metrics": "%s_metrics.csv" % tag,
        "scores": "%s_scores.csv" % tag,
        "examples": "%s_examples.csv" % tag,
        "summary": "%s_summary.json" % tag,
    }
    write_csv_file(output_dir / filenames["metrics"], metrics_csv)
    write_csv_file(output_dir / filenames["scores"], score_output)
    write_csv_file(output_dir / filenames["examples"], examples_csv)

    all_ppr_converged = bool(score_frame["ppr_converged"].all())
    ppr_source_count = int(score_frame["src"].nunique())
    ppr_converged_sources = int(
        score_frame.loc[score_frame["ppr_converged"], "src"].nunique()
    )
    ppr_mean_iterations = float(score_frame["ppr_iterations"].mean())
    input_payload = dict(graph_input.input_info)
    input_payload.update(
        {
            "clean_edges": int(len(candidates.original_edges)),
            "train_edges": int(len(candidates.train_edges)),
            "validation_positive_edges_total": int(len(candidates.validation_edges)),
            "evaluated_positive_candidates": int(len(candidates.positives)),
            "negative_candidates": int(len(candidates.negatives)),
            "candidate_total": int(len(candidates.candidates)),
            "ppr_sources_evaluated": ppr_source_count,
        }
    )
    checks = {
        "validation_edges_removed_from_training": True,
        "negative_candidates_are_original_non_edges": True,
        "negative_candidates_disjoint_from_positives": True,
        "all_algorithms_same_candidates": bool(
            len(metrics_csv) == len(ALGORITHM_ORDER)
            and (metrics_csv["candidate_total"] == len(score_frame)).all()
        ),
        "all_scores_finite_non_negative": True,
        "positive_and_negative_candidates_present": bool(
            set(score_frame["label"].unique()) == {0, 1}
        ),
        "ppr_scores_normalized_per_source": bool(
            np.allclose(
                score_frame["ppr_probability_mass"].to_numpy(dtype=np.float64),
                1.0,
                rtol=0.0,
                atol=1e-10,
            )
        ),
        "no_future_prediction_claim": True,
    }
    if not all(checks.values()):
        raise AssertionError("链路预测结果自检失败：%s" % checks)

    files = {
        "metrics": "results/link_prediction/%s" % filenames["metrics"],
        "scores": "results/link_prediction/%s" % filenames["scores"],
        "examples": "results/link_prediction/%s" % filenames["examples"],
        "summary": "results/link_prediction/%s" % filenames["summary"],
    }
    result_payload = {
        "label": "拓扑留出关系预测实验",
        "not_future_prediction": True,
        "evaluation_scope": "sampled_candidate_set",
        "candidate_summary": {
            "original_clean_edges": int(len(candidates.original_edges)),
            "train_edges": int(len(candidates.train_edges)),
            "validation_positive_edges_total": int(len(candidates.validation_edges)),
            "evaluated_positive_candidates": int(len(candidates.positives)),
            "negative_candidates": int(len(candidates.negatives)),
            "candidate_total": int(len(score_frame)),
            "positive_ratio_in_candidates": round(
                float(score_frame["label"].mean()), 12
            ),
            "negative_sampling": (
                "从原图清洗边的补集中按固定种子均匀抽样；"
                "负样本不与训练边或验证正边重复。"
            ),
            "candidate_limit": (
                "验证正边候选最多 %d 条，负样本数 = 候选正边数 × %.4f。"
                % (config.max_evaluated_positives, config.negative_ratio)
            ),
        },
        "algorithms": metric_records,
        "examples": example_records,
        "ppr_summary": {
            "sources_evaluated": ppr_source_count,
            "sources_converged": ppr_converged_sources,
            "all_sources_converged": all_ppr_converged,
            "mean_iterations_per_candidate_source": round(ppr_mean_iterations, 4),
            "max_iterations": int(score_frame["ppr_iterations"].max()),
            "max_final_l1_delta": round(float(score_frame["ppr_l1_delta"].max()), 12),
            "damping": float(config.ppr_damping),
            "tolerance": float(config.ppr_tolerance),
            "max_iter": int(config.ppr_max_iter),
        },
        "checks": {key: bool(value) for key, value in checks.items()},
        "files": files,
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    scope = ModuleScope.from_tag(tag, results_root=results_root)
    limitations = [
        "本结果是拓扑留出关系预测实验，不是对真实未来关系的预测。",
        "AUC、Precision@K、Recall@K 与推荐示例都只在本次抽样候选集内计算，不能暗示已经枚举全图所有候选关系。",
        "所有特征只从训练图计算；验证正边已从训练图中删除。",
        "Personalized PageRank 使用单源个人化、固定阻尼和有限迭代规则；得分依赖所给训练图和参数。",
    ]
    if graph_input.dataset == "facebook":
        limitations.extend(
            [
                "Facebook 使用全量无向好友图；每条训练关系在 PPR 随机游走中按两个方向通行。",
                "共同好友数在无向图中等价于长度为 2 的公共邻居数；AA/RA 的支撑度是训练图无向度。",
            ]
        )
    else:
        limitations.extend(
            [
                "LiveJournal 使用 1% 边抽样的有向关注图（livejournal_e1），结论不得外推到全量。",
                "有向候选对按 src→dst 解释；共同中介 w 必须满足训练图存在 src→w 与 w→dst；PPR 仅沿训练图实际存在的有向边游走，不镜像反向关系。",
            ]
        )
    parameters = config.to_parameters()
    parameters.update(
        {
            "algorithms": list(ALGORITHM_ORDER),
            "algorithm_labels": dict(ALGORITHM_LABELS),
            "algorithm_version": ALGORITHM_VERSION,
            "directed": bool(graph_input.directed),
            "local_features": (
                "训练图邻居集合；无向图两侧均为无向邻居，有向图 src 用出邻居、dst 用入邻居"
            ),
            "adamic_adar_degree": (
                "中间节点在训练图无向投影中的唯一邻接点数；有向图取入邻居与出邻居并集大小"
            ),
            "resource_allocation_degree": "与 Adamic-Adar 相同的训练图支撑度",
        }
    )
    summary_path, payload = write_module_summary(
        module=MODULE,
        tag=tag,
        scope=scope,
        parameters=parameters,
        input_info=input_payload,
        result=result_payload,
        limitations=limitations,
        script="src/network_lab/link_prediction.py",
        root=results_root,
        generated_at_utc=generated_at_utc,
    )
    return summary_path, payload


def validate_link_prediction_result(
    payload: Mapping[str, Any],
    results_root: Path = RESULTS_ROOT,
) -> list[str]:
    """模块 5 的语义校验；共享 envelope 校验由 framework 完成。"""
    errors: list[str] = []
    result = payload.get("result") or {}
    input_info = payload.get("input") or {}
    parameters = payload.get("parameters") or {}
    if payload.get("module") != MODULE:
        errors.append("link_prediction: module 必须为 link_prediction")
    if result.get("not_future_prediction") is not True:
        errors.append("link_prediction: not_future_prediction 必须为 true")
    if result.get("evaluation_scope") != "sampled_candidate_set":
        errors.append("link_prediction: evaluation_scope 必须为 sampled_candidate_set")
    algorithms = result.get("algorithms")
    if not isinstance(algorithms, list) or len(algorithms) != len(ALGORITHM_ORDER):
        errors.append("link_prediction: 必须有五种算法的评测结果")
    else:
        names = [item.get("algorithm") for item in algorithms]
        if set(names) != set(ALGORITHM_ORDER) or len(names) != len(set(names)):
            errors.append("link_prediction: 算法集合缺失、重复或名称错误")
        for item in algorithms:
            auc = item.get("auc")
            if not isinstance(auc, (int, float)) or not 0.0 <= float(auc) <= 1.0:
                errors.append("link_prediction: %s AUC 非法" % item.get("algorithm"))
            precision = item.get("precision_at_k") or {}
            recall = item.get("recall_at_k") or {}
            expected_k = {str(value) for value in parameters.get("k_values") or []}
            if set(precision) != expected_k or set(recall) != expected_k:
                errors.append("link_prediction: %s P@K/Recall@K 的 K 不完整" % item.get("algorithm"))
            for value in list(precision.values()) + list(recall.values()):
                if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                    errors.append("link_prediction: %s P@K/Recall@K 越界" % item.get("algorithm"))
                    break
    candidate_summary = result.get("candidate_summary") or {}
    required_candidate_fields = (
        "original_clean_edges",
        "train_edges",
        "validation_positive_edges_total",
        "evaluated_positive_candidates",
        "negative_candidates",
        "candidate_total",
    )
    for field in required_candidate_fields:
        if not isinstance(candidate_summary.get(field), int) or candidate_summary.get(field) < 0:
            errors.append("link_prediction: candidate_summary.%s 非法" % field)
    try:
        if (
            candidate_summary["train_edges"]
            + candidate_summary["validation_positive_edges_total"]
            != candidate_summary["original_clean_edges"]
        ):
            errors.append("link_prediction: 训练边与验证正边之和不等于清洗边数")
        if (
            candidate_summary["evaluated_positive_candidates"]
            + candidate_summary["negative_candidates"]
            != candidate_summary["candidate_total"]
        ):
            errors.append("link_prediction: 正负候选数之和不等于候选总数")
    except (KeyError, TypeError):
        pass
    for key, value in (result.get("checks") or {}).items():
        if value is not True:
            errors.append("link_prediction: checks.%s 必须为 true" % key)
    files = result.get("files") or {}
    for name in ("metrics", "scores", "examples", "summary"):
        relative = files.get(name)
        if not isinstance(relative, str) or not relative:
            errors.append("link_prediction: files.%s 缺失" % name)
            continue
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            errors.append("link_prediction: files.%s 不是安全相对路径" % name)
            continue
        if not (Path(results_root).parent / path).is_file():
            errors.append("link_prediction: 结果文件不存在：%s" % relative)
    if input_info.get("clean_edges") != candidate_summary.get("original_clean_edges"):
        errors.append("link_prediction: input.clean_edges 与 candidate_summary 不一致")
    return errors


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="模块 5：拓扑留出链路预测实验（不是真实未来预测）"
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "facebook", "livejournal_e1"],
        default="facebook",
    )
    parser.add_argument("--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION)
    parser.add_argument("--negative-ratio", type=float, default=DEFAULT_NEGATIVE_RATIO)
    parser.add_argument(
        "--max-evaluated-positives",
        type=int,
        default=DEFAULT_MAX_EVALUATED_POSITIVES,
    )
    parser.add_argument("--k-values", type=int, nargs="+", default=list(DEFAULT_K_VALUES))
    parser.add_argument("--example-k", type=int, default=DEFAULT_EXAMPLE_K)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--candidate-seed", type=int, default=DEFAULT_CANDIDATE_SEED)
    parser.add_argument("--negative-seed", type=int, default=DEFAULT_NEGATIVE_SEED)
    parser.add_argument("--ppr-damping", type=float, default=DEFAULT_PPR_DAMPING)
    parser.add_argument("--ppr-tolerance", type=float, default=DEFAULT_PPR_TOLERANCE)
    parser.add_argument("--ppr-max-iter", type=int, default=DEFAULT_PPR_MAX_ITER)
    parser.add_argument("--data-root", type=Path, default=PARQUET_ROOT)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    config = ExperimentConfig(
        validation_fraction=args.validation_fraction,
        negative_ratio=args.negative_ratio,
        max_evaluated_positives=args.max_evaluated_positives,
        k_values=tuple(args.k_values),
        example_k=args.example_k,
        split_seed=args.split_seed,
        candidate_seed=args.candidate_seed,
        negative_seed=args.negative_seed,
        ppr_damping=args.ppr_damping,
        ppr_tolerance=args.ppr_tolerance,
        ppr_max_iter=args.ppr_max_iter,
    )
    tags = ["facebook", "livejournal_e1"] if args.dataset == "all" else [args.dataset]
    for tag in tags:
        summary_path, payload = run_link_prediction(
            tag,
            config=config,
            data_root=args.data_root,
            results_root=args.results_root,
        )
        best = max(payload["result"]["algorithms"], key=lambda item: item["auc"])
        summary = payload["result"]["candidate_summary"]
        print(
            "%s：训练边 %d，验证正边 %d，候选正边 %d，负样本 %d，候选总数 %d；"
            "AUC 最高算法 %s（%.4f）"
            % (
                tag,
                summary["train_edges"],
                summary["validation_positive_edges_total"],
                summary["evaluated_positive_candidates"],
                summary["negative_candidates"],
                summary["candidate_total"],
                best["label"],
                best["auc"],
            )
        )
        print("已写出：%s" % summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
