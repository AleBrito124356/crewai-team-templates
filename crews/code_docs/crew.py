"""Code docs: code reader -> api documenter -> readme writer.

Point it at a project directory and get a codebase map, an API reference
and a README draft. The demo target is this repo itself - run
`python main.py docs` with no arguments and the crew documents its own
source.

The file tools enforce three caps so a large repo cannot blow the context
window: a listing cap, a per-file byte cap, and a per-read character cap.
The reader agent is told to choose the important files, not read everything.

Process.sequential is right here: documentation is a strict pipeline.
Hierarchical would only pay off with a docs-lead agent routing subsystems
of a large monorepo to parallel readers.
"""

import os
from pathlib import Path
from typing import Type

from crewai import Agent, Crew, Process, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from shared.llm import get_llm

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    "output",
    ".idea",
    ".vscode",
}
TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".toml", ".cfg", ".ini", ".yml", ".yaml",
    ".json", ".example", ".sh", ".ps1", ".js", ".mjs", ".ts",
}
TEXT_FILENAMES = {".gitignore", ".env.example", "LICENSE", "Makefile", "Dockerfile"}
MAX_LISTED_FILES = 300
MAX_FILE_BYTES = 200_000
MAX_RETURN_CHARS = 12_000


class ListRepoFilesInput(BaseModel):
    """Arguments for the list_repo_files tool."""

    subdirectory: str = Field(
        default=".",
        description=(
            "Subdirectory relative to the project root to list. "
            "Use '.' for the whole project."
        ),
    )


class ListRepoFilesTool(BaseTool):
    """List text and source files under the target project with sizes."""

    name: str = "list_repo_files"
    description: str = (
        "List text and source files under the project root with sizes in "
        "bytes. Optionally pass a subdirectory. Call this before reading "
        "any files so you can pick the important ones."
    )
    args_schema: Type[BaseModel] = ListRepoFilesInput
    target_dir: str

    def _run(self, subdirectory: str = ".") -> str:
        root = Path(self.target_dir).resolve()
        base = (root / subdirectory).resolve()
        if not base.is_relative_to(root):
            return "Refused: subdirectory escapes the project root."
        if not base.is_dir():
            return f"No such directory: {subdirectory}"

        lines = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(
                d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
            )
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if (
                    fpath.suffix.lower() not in TEXT_SUFFIXES
                    and fname not in TEXT_FILENAMES
                ):
                    continue
                rel = fpath.relative_to(root).as_posix()
                lines.append(f"{rel}  ({fpath.stat().st_size} bytes)")
                if len(lines) >= MAX_LISTED_FILES:
                    lines.append(f"... listing capped at {MAX_LISTED_FILES} files")
                    return "\n".join(lines)
        return "\n".join(lines) if lines else "No text files found."


class ReadRepoFileInput(BaseModel):
    """Arguments for the read_repo_file tool."""

    path: str = Field(
        ...,
        description=(
            "File path relative to the project root, exactly as shown by "
            "list_repo_files."
        ),
    )


class ReadRepoFileTool(BaseTool):
    """Read one file from the target project, with size caps."""

    name: str = "read_repo_file"
    description: str = (
        "Read a single file from the project by its relative path. Files "
        "over 200 KB are refused and long files are truncated, so prefer "
        "focused source files over generated or bundled ones."
    )
    args_schema: Type[BaseModel] = ReadRepoFileInput
    target_dir: str

    def _run(self, path: str) -> str:
        root = Path(self.target_dir).resolve()
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            return "Refused: path escapes the project root."
        if not target.is_file():
            return f"No such file: {path}"
        size = target.stat().st_size
        if size > MAX_FILE_BYTES:
            return (
                f"Refused: {path} is {size} bytes, above the "
                f"{MAX_FILE_BYTES}-byte cap. Choose a smaller file."
            )
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"Could not read {path}: {exc}"
        if len(text) > MAX_RETURN_CHARS:
            return (
                text[:MAX_RETURN_CHARS]
                + f"\n\n[truncated at {MAX_RETURN_CHARS} characters "
                f"of {len(text)} total]"
            )
        return text


def build_crew(target_dir: str, verbose: bool = True) -> Crew:
    """Assemble the code docs crew for one project directory.

    Kick off with inputs={"target_dir": target_dir} so task descriptions
    can reference the path.
    """
    resolved = str(Path(target_dir).resolve())
    precise_llm = get_llm(temperature=0.2)
    writing_llm = get_llm(temperature=0.5)

    code_reader = Agent(
        role="Codebase Cartographer",
        goal=(
            "Build an accurate map of the project: what each module does, "
            "its public surface, and how the pieces connect"
        ),
        backstory=(
            "You are the engineer teams hand unfamiliar legacy code to. You "
            "list files before reading anything, read entry points first, "
            "and you never describe an API you have not actually seen in "
            "the source."
        ),
        tools=[
            ListRepoFilesTool(target_dir=resolved),
            ReadRepoFileTool(target_dir=resolved),
        ],
        llm=precise_llm,
        max_iter=12,
        allow_delegation=False,
        verbose=verbose,
    )

    api_documenter = Agent(
        role="API Reference Writer",
        goal=(
            "Turn the codebase map into a reference a developer can use "
            "without opening the source"
        ),
        backstory=(
            "You wrote SDK documentation for a developer-tools company. "
            "Exact signatures, every parameter explained, one usage example "
            "per entry - and nothing that is not in the map, because an "
            "invented parameter is worse than a missing one."
        ),
        llm=precise_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    readme_writer = Agent(
        role="README Author",
        goal=(
            "Write the README a first-time visitor needs: what this is, why "
            "it exists, and how to get a first result in five minutes"
        ),
        backstory=(
            "You judge repositories by their READMEs and have rewritten "
            "dozens. You lead with the problem, show install-to-first-result "
            "fast, and cut every sentence that does not help a newcomer."
        ),
        llm=writing_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    read_task = Task(
        description=(
            "Explore the project at {target_dir}. Start with list_repo_files "
            "on the root, then read the entry points and every module that "
            "defines public functions or classes. Respect your context "
            "budget: prefer the 10 to 20 files that matter over reading "
            "everything. Build a map covering the purpose of each module, "
            "public functions and classes with their exact signatures, how "
            "modules depend on each other, external dependencies, and how "
            "the project is run."
        ),
        expected_output=(
            "A structured codebase map in markdown: project purpose, "
            "module-by-module inventory with public signatures, dependency "
            "notes and entry points, citing file paths throughout."
        ),
        agent=code_reader,
    )

    document_task = Task(
        description=(
            "Write an API reference from the codebase map. Group by module. "
            "For each public function or class give the signature, the "
            "parameters with type and meaning, the return value, and a short "
            "usage example. Only document what appears in the map - never "
            "invent parameters or behavior."
        ),
        expected_output=(
            "A markdown API reference organized by module, with signatures, "
            "parameter descriptions and a usage example per entry."
        ),
        agent=api_documenter,
        context=[read_task],
    )

    readme_task = Task(
        description=(
            "Write a complete README draft for the project at {target_dir}: "
            "title and one-line description, why the project exists, install "
            "steps, a quickstart using a real command from the codebase map, "
            "a brief usage overview that points to the API reference for "
            "detail, and the project structure. No padding."
        ),
        expected_output=(
            "A complete README.md draft in markdown, followed by the API "
            "reference as an appendix - ready for a maintainer to review. "
            "This is the crew's deliverable."
        ),
        agent=readme_writer,
        context=[read_task, document_task],
    )

    return Crew(
        agents=[code_reader, api_documenter, readme_writer],
        tasks=[read_task, document_task, readme_task],
        process=Process.sequential,
        verbose=verbose,
    )
