"""
Refresh Daloopa bearer token using API key.

Updates both .env and .mcp.json with the new token.

Usage:
    uv run python scripts/refresh_daloopa_token.py
"""

import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()


def atomic_write(path: Path, content: str) -> None:
    """Replace path's content via a temp file + rename (keeps the file mode): a process that
    reads .env / .mcp.json at start never sees a half-written file."""
    mode = path.stat().st_mode & 0o777 if path.exists() else None
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content)
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def main() -> int:
    api_key = os.getenv("DALOOPA_API_KEY")
    if not api_key:
        print("Error: DALOOPA_API_KEY not set in .env")
        return 1

    # Request new token
    print("Requesting token from Daloopa MCP...")
    try:
        response = httpx.post(
            "https://mcp.daloopa.com/auth/token",
            json={"api_key": api_key},
            timeout=30.0,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as e:
        print(f"Error: {e.response.status_code} - {e.response.text}")
        return 1
    except httpx.RequestError as e:
        print(f"Error: {e}")
        return 1

    data = response.json()

    # Try common token field names
    token = data.get("access_token") or data.get("token") or data.get("bearer_token")
    if not token:
        print(f"Error: Could not find token in response: {data}")
        return 1

    # Update .env file
    env_path = Path(__file__).parent.parent / ".env"
    content = env_path.read_text()

    new_line = f"DALOOPA_BEARER_TOKEN={token}"
    lines = content.splitlines()
    found = False
    for i, line in enumerate(lines):
        if line.startswith("DALOOPA_BEARER_TOKEN="):
            lines[i] = new_line
            found = True
            break
    if not found:
        lines.append(new_line)
    content = "\n".join(lines) + "\n"

    atomic_write(env_path, content)
    print(f"Updated DALOOPA_BEARER_TOKEN in {env_path}")

    # Update .mcp.json with hardcoded token
    mcp_path = Path(__file__).parent.parent / ".mcp.json"
    if mcp_path.exists():
        mcp_config = json.loads(mcp_path.read_text())
        if "mcpServers" in mcp_config and "daloopa" in mcp_config["mcpServers"]:
            mcp_config["mcpServers"]["daloopa"]["headers"]["Authorization"] = f"Bearer {token}"
            atomic_write(mcp_path, json.dumps(mcp_config, indent=2) + "\n")
            print(f"Updated Authorization header in {mcp_path}")
    else:
        print(f"Warning: {mcp_path} not found, skipping")

    print(f"Token preview: {token[:20]}...{token[-10:]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
