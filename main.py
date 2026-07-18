"""Single entry point for all five crews.

Usage:
    python main.py content --topic "self-hosting LLMs on a single GPU"
    python main.py market  --niche "AI meeting notetakers"
    python main.py docs    [--path C:/some/project]
    python main.py seo     --url https://example.com
    python main.py launch  --brief "..."   (or --brief-file brief.txt)

Each subcommand forwards its remaining arguments to crews/<name>/run.py,
so `python main.py content --help` shows that crew's own options.
"""

import importlib
import sys

COMMANDS = {
    "content": (
        "crews.content_team.run",
        "Research, outline, write and edit a sourced blog post",
    ),
    "market": (
        "crews.market_research.run",
        "Competitive landscape report for a product niche",
    ),
    "docs": (
        "crews.code_docs.run",
        "Read a codebase and write API docs plus a README draft",
    ),
    "seo": (
        "crews.seo_audit.run",
        "Fetch a page and produce a prioritized SEO fix list",
    ),
    "launch": (
        "crews.product_launch.run",
        "Positioning, landing copy, emails and posts from one brief",
    ),
}


def _usage() -> str:
    lines = ["Usage: python main.py <crew> [options]", "", "Crews:"]
    for name, (_, help_text) in COMMANDS.items():
        lines.append(f"  {name:<10} {help_text}")
    lines.append("")
    lines.append("Run python main.py <crew> --help for that crew's options.")
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0 if argv else 2

    command = argv[0]
    if command not in COMMANDS:
        print(f"Unknown crew: {command}\n", file=sys.stderr)
        print(_usage(), file=sys.stderr)
        return 2

    module_name, _ = COMMANDS[command]
    module = importlib.import_module(module_name)
    return module.main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
