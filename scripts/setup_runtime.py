"""Explicitly verify/download the pinned model and isolated Ollama runtime."""

import json
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from agenteval.runtime import setup_runtime

    print(json.dumps(setup_runtime(root), indent=2))


if __name__ == "__main__":
    main()
