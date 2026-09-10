"""Per-domain cluster prototype construction."""

from topogenfound.geometry.poincare import PoincareBall
from topogenfound.models.prototypes.clustering import TangentKMeansResult
from topogenfound.models.prototypes.records import PrototypeRecord, SourceLatentArtifact


def build_cluster_prototypes(
    artifact: SourceLatentArtifact,
    result: TangentKMeansResult,
    manifold: PoincareBall,
) -> tuple[PrototypeRecord, ...]:
    return tuple(
        PrototypeRecord(
            prototype_id=f"cluster:{artifact.source_name}:{cluster_id}",
            source_name=artifact.source_name,
            level="cluster",
            cluster_id=cluster_id,
            center=manifold.expmap0(result.centers[cluster_id]),
            cluster_size=int(result.cluster_sizes[cluster_id].item()),
            geometry="poincare",
            curvature_magnitude=manifold.curvature_magnitude,
            sectional_curvature=manifold.sectional_curvature,
            source_split_hash=artifact.source_split_hash,
            stage1_checkpoint_sha256=artifact.stage1_checkpoint_sha256,
            latent_manifest_sha256=artifact.latent_manifest_sha256,
            inertia=result.inertia,
            iterations=result.iterations,
        )
        for cluster_id in range(len(result.centers))
    )


__all__ = ["build_cluster_prototypes"]
