"""Verify the environment: Python, packages, device, embedders on a 1-second dummy clip,
writable folders, free disk space and .env values.

Usage:
    uv run --env-file .env python setup/check_env.py [--config PATH] [--no-models]
"""

from __future__ import annotations

import argparse
import sys

from tapefool.config import ConfigError, load_config
from tapefool.envcheck import print_table, run_checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--no-models", action="store_true", help="Skip loading pretrained embedders"
    )
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Config error: {exc}")
        return 2
    checks = run_checks(cfg, load_models=not args.no_models)
    print_table(checks)
    failed = [c for c in checks if c.status == "FAIL"]
    if failed:
        print(f"\n{len(failed)} check(s) failed. See setup/README.md, 'Common errors'.")
        return 1
    print("\nAll required checks passed. Next: uv run --env-file .env tapefool download")
    return 0


if __name__ == "__main__":
    sys.exit(main())
