"""Command-line interface (Phase 4).

TODO: add `generate`, `judge` and `analyze` commands with the flags in CONTRACT.md
§1.4: `--judges`, `--modes`, `--limit`, `--dry-run`. Load API keys from `.env`, and
fail fast on judges missing from config/pricing.yaml [A7].
"""

import typer

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """LLM-as-a-Judge reliability and rubric benchmark."""
