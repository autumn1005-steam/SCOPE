"""Strict configuration loading for the Phase A boundary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_TOP_LEVEL_KEYS = {
    "phase",
    "seed",
    "data",
    "model",
    "decoder",
    "size_prior",
    "training",
    "evaluation",
}


def _positive_integer(section: dict[str, Any], key: str, minimum: int = 1) -> None:
    value = section.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")


def _parse_yaml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "non-JSON YAML requires the declared PyYAML dependency"
            ) from error
        payload = yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise ValueError("configuration root must be a mapping")
    return payload


def load_config(path: Path) -> dict[str, Any]:
    """Load and strictly validate a Phase A configuration."""

    payload = _parse_yaml_or_json(Path(path))
    _validate_config(payload)
    return payload


def _validate_config(payload: dict[str, Any]) -> None:
    """Validate the exact Phase A schema without performing file I/O."""

    if set(payload) != _TOP_LEVEL_KEYS:
        raise ValueError("configuration has missing or unexpected top-level keys")
    if payload["phase"] != "A":
        raise ValueError("only Phase A configurations are accepted")
    if not isinstance(payload["seed"], int) or isinstance(payload["seed"], bool):
        raise ValueError("seed must be an integer")
    for section_name in _TOP_LEVEL_KEYS - {"phase", "seed"}:
        if not isinstance(payload[section_name], dict):
            raise ValueError(f"{section_name} must be a mapping")

    data = payload["data"]
    if set(data) != {"laplacian_pe_dim", "rw_steps"}:
        raise ValueError("data section has unexpected keys")
    laplacian_dim = data["laplacian_pe_dim"]
    if not isinstance(laplacian_dim, int) or isinstance(laplacian_dim, bool) or laplacian_dim < 0:
        raise ValueError("laplacian_pe_dim must be a nonnegative integer")
    if not isinstance(data["rw_steps"], list) or any(
        not isinstance(step, int) or isinstance(step, bool) or step < 1
        for step in data["rw_steps"]
    ):
        raise ValueError("rw_steps must be a list of positive integers")

    model = payload["model"]
    if set(model) != {"hidden_dim", "latent_dim"}:
        raise ValueError("model section has unexpected keys")
    _positive_integer(model, "hidden_dim")
    _positive_integer(model, "latent_dim")

    decoder = payload["decoder"]
    expected_decoder_keys = {
        "mode",
        "max_nodes",
        "node_query_dim",
        "size_embedding_dim",
        "dataset_embedding_dim",
        "target_query_dim",
    }
    if set(decoder) != expected_decoder_keys or decoder["mode"] != "dynamic":
        raise ValueError("Phase A smoke requires the exact dynamic decoder schema")
    _positive_integer(decoder, "max_nodes", minimum=2)
    _positive_integer(decoder, "node_query_dim")
    _positive_integer(decoder, "size_embedding_dim")
    for key in ("dataset_embedding_dim", "target_query_dim"):
        value = decoder[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")

    size_prior = payload["size_prior"]
    if set(size_prior) != {"mode", "smoothing"}:
        raise ValueError("size_prior section has unexpected keys")
    if size_prior["mode"] not in {
        "empirical_bootstrap",
        "fixed_mean",
        "smoothed_categorical",
    }:
        raise ValueError("invalid size prior mode")
    if not isinstance(size_prior["smoothing"], (int, float)) or not 0 <= size_prior["smoothing"] <= 1:
        raise ValueError("size prior smoothing must be in [0,1]")

    training = payload["training"]
    if set(training) != {"optimizer_steps", "accumulation_steps", "learning_rate"}:
        raise ValueError("training section has unexpected keys")
    _positive_integer(training, "optimizer_steps")
    _positive_integer(training, "accumulation_steps")
    if not isinstance(training["learning_rate"], (int, float)) or training["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive")

    evaluation = payload["evaluation"]
    if set(evaluation) != {"protocol", "threshold"}:
        raise ValueError("evaluation section has unexpected keys")
    if evaluation["protocol"] != "strict":
        raise ValueError("strict must be the Phase A default protocol")
    if not isinstance(evaluation["threshold"], (int, float)) or not 0 < evaluation["threshold"] < 1:
        raise ValueError("threshold must be in (0,1)")


def save_config(config: dict[str, Any], path: Path) -> None:
    """Validate and serialize a Phase A configuration as JSON-compatible YAML."""

    _validate_config(config)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
