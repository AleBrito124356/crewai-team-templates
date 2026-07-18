"""Run the code docs crew.

Usage:
    python main.py docs                      # documents this repo itself
    python main.py docs --path C:/some/project
    python -m crews.code_docs.run --path .
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from shared.llm import require_api_key  # noqa: E402
from shared.output import save_report  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="main.py docs",
        description="Read a codebase and produce API docs plus a README draft.",
    )
    parser.add_argument(
        "--path",
        default=str(ROOT),
        help="Project directory to document. Defaults to this repo itself as the demo.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-agent progress output.",
    )
    args = parser.parse_args(argv)

    target = Path(args.path).resolve()
    if not target.is_dir():
        print(f"Not a directory: {target}", file=sys.stderr)
        return 2

    require_api_key()

    from crews.code_docs.crew import build_crew

    print(f"Documenting: {target}")
    crew = build_crew(target_dir=str(target), verbose=not args.quiet)
    result = crew.kickoff(inputs={"target_dir": str(target)})
    path = save_report("code-docs", str(result))
    print(f"\nDone. Documentation saved to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
