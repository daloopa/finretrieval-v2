"""Model registry loader: list prices per model alias (model_registry.yaml)."""

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[1] / "model_registry.yaml"


class ModelMeta(BaseModel):
    """Metadata for a single model in the registry."""

    provider: str
    family: str
    launch_date: date
    display_name: str
    input_price_per_mtok: float | None = Field(
        default=None, description="USD per million input tokens"
    )
    output_price_per_mtok: float | None = Field(
        default=None, description="USD per million output tokens"
    )
    cache_read_price_per_mtok: float | None = Field(
        default=None,
        description="USD per million cache-read input tokens (None: priced at input rate)",
    )
    cache_write_price_per_mtok: float | None = Field(
        default=None,
        description="USD per million cache-write input tokens (None: priced at input rate)",
    )


def load_registry(path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, ModelMeta]:
    """Load model registry from YAML file."""
    with open(path) as f:
        raw = yaml.safe_load(f)

    models = raw.get("models", {})
    return {alias: ModelMeta(**data) for alias, data in models.items()}
