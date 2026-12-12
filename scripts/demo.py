"""Execute the installed package from an owned scratch directory."""

import json

from agenteval.demo import run_demo

if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
