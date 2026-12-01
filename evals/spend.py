"""Print what the OpenRouter key has spent so far, so a backtest's cost is the difference.

    python -m evals.spend

Reads OPENROUTER_API_KEY and prints only dollar amounts, never the key.
"""

import os
import sys

import requests


def main() -> int:
    """Print what the OpenRouter key has spent so far, and what it has left.

    Returns:
        The exit status: 0, or 1 when the key is unset or its usage can't be read.
    """
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        print("OPENROUTER_API_KEY is not set")
        return 1
    resp = requests.get("https://openrouter.ai/api/v1/key", timeout=30,
                        headers={"Authorization": f"Bearer {key}"})
    if resp.status_code != 200:
        print(f"couldn't read the key's usage: HTTP {resp.status_code}")
        return 1
    data = resp.json().get("data", {})
    left = data.get("limit_remaining")
    print(f"OpenRouter spend so far: ${float(data.get('usage') or 0):.4f}"
          + (f" (${float(left):.2f} left on the key's limit)" if left is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
