"""Package CLI entrypoint invoking cli_main."""

from __future__ import annotations

from ai_training.cli.cli_main import cli_main

if __name__ == "__main__":
    raise SystemExit(cli_main())
