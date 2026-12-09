
import json
import os
import re
from pathlib import Path
from typing import Any

def expand_env_vars(value: str) -> str:
    """Expand ${VAR} patterns with environment variables."""
    if not isinstance(value, str):
        return value

    def replacer(match: re.Match) -> str:
        var_name = match.group(1)
        return os.environ.get(var_name, "")

    return re.sub(r"\$\{([^}]+)\}", replacer, value)

def expand_headers(headers: dict[str, str]) -> dict[str, str]:
    """Expand environment variables in header values."""
    expanded = {k: expand_env_vars(v) for k, v in headers.items()}
    # Clean up Authorization header if it's just "Bearer " (empty token)
    if "Authorization" in expanded and expanded["Authorization"].strip() == "Bearer":
        expanded["Authorization"] = ""  # Or perhaps it should remain "Bearer " but we should warn?
        # Actually, httpx/httpcore fails on "Bearer ". Better to leave it empty or raise error later.
    return expanded

def load_mcp_config(config_path: Path) -> dict[str, Any]:
    """Load MCP configuration from JSON file."""
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return json.load(f)

def check_mcp_env_vars(server_config: dict[str, Any]) -> None:
    """Check if required environment variables are set for MCP server."""
    headers = server_config.get("headers", {})
    for value in headers.values():
        if not isinstance(value, str):
            continue
        # Find all ${VAR} patterns
        for match in re.finditer(r"\$\{([^}]+)\}", value):
            var_name = match.group(1)
            if not os.environ.get(var_name):
                raise ValueError(f"Environment variable {var_name} is not set")
