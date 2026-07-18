"""Run the content team crew.

Usage:
    python main.py content --topic "self-hosting LLMs on a single GPU"
    python -m crews.content_team.run --topic "..."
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
        prog="main.py content",
        description="Research, outline, write and edit a sourced blog post.",
    )
    parser.add_argument(
        "--topic",
        required=True,
        help='Article topic, e.g. "self-hosting LLMs on a single GPU".',
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-agent progress output.",
    )
    args = parser.parse_args(argv)

    require_api_key()

    # Imported after the key check so a missing key produces the friendly
    # setup message instead of a provider stack trace mid-run.
    from crews.content_team.crew import build_crew

    crew = build_crew(verbose=not args.quiet)
    result = crew.kickoff(inputs={"topic": args.topic})
    path = save_report("content-team", str(result))
    print(f"\nDone. Blog post saved to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
