"""Diagnostics for continuous projection -> discrete graph realization."""
from __future__ import annotations
from dataclasses import dataclass, fields
import torch
from torch import Tensor
from .decoder import active_pair_mask

@dataclass(frozen=True)
class ExpectedHardGap:
    expected_degree_mae: Tensor
    integer_degree_mae: Tensor
    hard_degree_mae: Tensor
    hard_vs_expected_degree_mae: Tensor
    hard_vs_integer_degree_mae: Tensor
    expected_edge_abs_error: Tensor
    integer_edge_abs_error: Tensor
    hard_edge_abs_error: Tensor
    hard_vs_expected_edge_abs_gap: Tensor
    hard_vs_integer_edge_abs_gap: Tensor
    near_threshold_ratio: Tensor
    hard_gap_amplification: Tensor

def _masked_node_mean(values: Tensor, node_mask: Tensor) -> Tensor:
    weights=node_mask.to(values.dtype)
    return (values*weights).sum(dim=1)/weights.sum(dim=1).clamp_min(1.0)

def expected_hard_gap(probabilities: Tensor, adjacency: Tensor, node_mask: Tensor,
                      target_degrees: Tensor, *, threshold: float=0.5,
                      threshold_margin: float=0.05,
                      integer_degrees: Tensor|None=None,
                      realization_mode: str="threshold") -> ExpectedHardGap:
    if probabilities.ndim!=3 or probabilities.shape[1]!=probabilities.shape[2]: raise ValueError("probabilities must have shape [B,N,N]")
    if adjacency.shape!=probabilities.shape or adjacency.dtype is not torch.bool: raise ValueError("adjacency must be boolean and match probabilities")
    if node_mask.shape!=probabilities.shape[:2] or node_mask.dtype is not torch.bool: raise ValueError("node_mask must be boolean with shape [B,N]")
    if target_degrees.shape!=node_mask.shape: raise ValueError("target_degrees must have shape [B,N]")
    if realization_mode not in {"threshold","degree_feasible","degree_clustering_feasible","degree_clustering_dclr_feasible","degree_clustering_distributional_dclr_feasible"}: raise ValueError("unknown realization_mode")
    pair_mask=active_pair_mask(node_mask)
    if not torch.equal(adjacency, adjacency.transpose(1,2)): raise ValueError("adjacency must be symmetric")
    if torch.any(adjacency & ~pair_mask): raise ValueError("adjacency violates active simple-graph support")
    if realization_mode=="threshold":
        strict=(probabilities>=threshold)&pair_mask
        if not torch.equal(adjacency, strict): raise ValueError("adjacency violates the strict threshold identity")
    hard_degrees=adjacency.to(probabilities.dtype).sum(dim=-1)
    if integer_degrees is None:
        integer_degrees=hard_degrees.to(torch.long)
    if integer_degrees.shape!=node_mask.shape: raise ValueError("integer_degrees must have shape [B,N]")
    if realization_mode in {
        "degree_feasible",
        "degree_clustering_feasible",
        "degree_clustering_dclr_feasible",
        "degree_clustering_distributional_dclr_feasible",
    } and not torch.equal(hard_degrees.to(torch.long), integer_degrees):
        raise ValueError("hard adjacency does not realize integer degree budget")
    integer_float=integer_degrees.to(probabilities.dtype)
    expected_degrees=probabilities.sum(dim=-1)
    expected_degree_mae=_masked_node_mean((expected_degrees-target_degrees).abs(),node_mask)
    integer_degree_mae=_masked_node_mean((integer_float-target_degrees).abs(),node_mask)
    hard_degree_mae=_masked_node_mean((hard_degrees-target_degrees).abs(),node_mask)
    hard_vs_expected_degree_mae=_masked_node_mean((hard_degrees-expected_degrees).abs(),node_mask)
    hard_vs_integer_degree_mae=_masked_node_mean((hard_degrees-integer_float).abs(),node_mask)
    w=node_mask.to(probabilities.dtype)
    target_edges=(target_degrees*w).sum(1)/2
    expected_edges=(expected_degrees*w).sum(1)/2
    integer_edges=(integer_float*w).sum(1)/2
    hard_edges=(hard_degrees*w).sum(1)/2
    expected_edge_abs_error=(expected_edges-target_edges).abs()
    integer_edge_abs_error=(integer_edges-target_edges).abs()
    hard_edge_abs_error=(hard_edges-target_edges).abs()
    hard_vs_expected_edge_abs_gap=(hard_edges-expected_edges).abs()
    hard_vs_integer_edge_abs_gap=(hard_edges-integer_edges).abs()
    nodes=probabilities.shape[1]
    upper=torch.triu(torch.ones(nodes,nodes,dtype=torch.bool,device=probabilities.device),diagonal=1)[None]
    unique=pair_mask&upper
    near=((probabilities-threshold).abs()<=threshold_margin)&unique
    denom=unique.sum((1,2)).clamp_min(1)
    near_threshold_ratio=near.sum((1,2)).to(probabilities.dtype)/denom.to(probabilities.dtype)
    eps=torch.finfo(probabilities.dtype).eps
    hard_gap_amplification=hard_degree_mae/expected_degree_mae.clamp_min(eps)
    return ExpectedHardGap(expected_degree_mae,integer_degree_mae,hard_degree_mae,
        hard_vs_expected_degree_mae,hard_vs_integer_degree_mae,expected_edge_abs_error,
        integer_edge_abs_error,hard_edge_abs_error,hard_vs_expected_edge_abs_gap,
        hard_vs_integer_edge_abs_gap,near_threshold_ratio,hard_gap_amplification)

def summarize_expected_hard_gap(gap: ExpectedHardGap)->dict[str,float]:
    out={}
    for f in fields(gap):
        v=getattr(gap,f.name)
        if v.ndim!=1 or v.numel()<1 or not torch.isfinite(v).all(): raise ValueError(f"invalid diagnostic tensor: {f.name}")
        out[f"mean_{f.name}"]=float(v.mean().detach().cpu()); out[f"max_{f.name}"]=float(v.max().detach().cpu())
    return out

__all__=["ExpectedHardGap","expected_hard_gap","summarize_expected_hard_gap"]
