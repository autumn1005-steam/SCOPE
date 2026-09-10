"""Domain-level prototype construction."""

from topogenfound.geometry.poincare import PoincareBall
from topogenfound.models.prototypes.records import PrototypeRecord, SourceLatentArtifact


def build_domain_prototype(artifact: SourceLatentArtifact, manifold: PoincareBall) -> PrototypeRecord:
    return PrototypeRecord(
        prototype_id=f"domain:{artifact.source_name}",
        source_name=artifact.source_name,
        level="domain",
        cluster_id=None,
        center=manifold.expmap0(artifact.mu.mean(dim=0)),
        cluster_size=len(artifact.graph_ids),
        geometry="poincare",
        curvature_magnitude=manifold.curvature_magnitude,
        sectional_curvature=manifold.sectional_curvature,
        source_split_hash=artifact.source_split_hash,
        stage1_checkpoint_sha256=artifact.stage1_checkpoint_sha256,
        latent_manifest_sha256=artifact.latent_manifest_sha256,
    )


__all__ = ["build_domain_prototype"]
