# crewai-team-templates

Five ready-to-run CrewAI multi-agent crews — content team, market research, codebase documentation, SEO audit, product launch — configured for free NVIDIA NIM models.

![License: MIT](https://img.shields.io/badge/License-MIT-green) ![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue) ![CrewAI 0.80+](https://img.shields.io/badge/CrewAI-%E2%89%A50.80-orange) ![NVIDIA NIM free tier](https://img.shields.io/badge/NVIDIA%20NIM-free%20tier-76B900)

## Why

Most CrewAI examples stop at two toy agents saying hello. When you sit down to build a real crew you hit the actual questions: how to chain task context so agents build on each other instead of repeating work, how to write custom tools that do not blow the context window, where to cap iterations before an agent loops itself into your API budget, and how to keep four LLM personas producing one coherent deliverable. These five crews answer those questions with working code — specific agent personas, `expected_output` contracts on every task, custom `BaseTool` subclasses with hard size caps, and one dispatcher to run them all. They run on NVIDIA NIM's free tier, so trying them costs nothing but a signup.

## When a crew beats a single prompt — and when it does not

Multi-agent is a tool, not a religion. Honest guidance:

**Worth a crew:**

- The workflow has stages needing different behavior — a cool-temperature researcher feeding a warm-temperature copywriter genuinely outperforms one prompt trying to be both.
- Tool use is concentrated in one stage. Here only the researcher searches; downstream agents get clean context instead of raw search noise.
- Intermediate outputs are useful on their own. The content crew's research brief and outline are deliverables you can inspect, reuse, or fix before the expensive writing pass.
- Each stage's output is checkable. `expected_output` contracts catch a bad outline before it becomes a bad article.

**Not worth a crew:**

- Single-document transformations — summarize, translate, reformat. One well-structured prompt beats four agents on cost, latency, and often quality.
- Anything latency-sensitive. A 4-agent sequential crew is 4+ round trips minimum.
- Deterministic work. If a regex or a parser can do it, do not ask an LLM committee. That is why the SEO crew's page extraction is plain `requests` + BeautifulSoup code, not an agent guessing at HTML.
- When you cannot describe the intermediate artifacts. If you cannot say what agent 2 hands agent 3, you have one task wearing four hats.

## Cost warning

A crew is a multiplier on LLM calls. Rough numbers per run with default settings:

| Crew | Agents | Typical LLM calls | Why |
|---|---|---|---|
| content | 4 | 10–16 | researcher does 3–6 search/tool rounds |
| market | 4 | 12–20 | three agents can search; the most call-hungry crew |
| docs | 3 | 10–18 | file listing + reads add tool rounds with large contexts |
| seo | 4 | 8–12 | one deterministic fetch, three analysis passes |
| launch | 4 | 6–10 | no tools, pure synthesis — the cheapest crew |

NIM free credits are metered per request. One content-crew run is 10–16 requests; an afternoon of experimenting can be several hundred. `max_iter` caps on every agent are the guardrail — raise them consciously, not by default.

## The five crews

| Crew | Command | Input | Output |
|---|---|---|---|
| Content team | `python main.py content --topic "..."` | one-line topic | 1200–1800 word blog post with numbered sources |
| Market research | `python main.py market --niche "..."` | product niche | landscape report with feature matrix + pricing table |
| Code docs | `python main.py docs [--path DIR]` | project directory — defaults to this repo itself | codebase map, API reference, README draft |
| SEO audit | `python main.py seo --url URL` | page URL | prioritized P0/P1/P2 fix list with evidence |
| Product launch | `python main.py launch --brief "..."` | product brief | positioning doc, landing copy, 3-email sequence, social posts |

Every run writes a timestamped markdown file to `output/`.

## Architecture

The content crew, end to end:

```mermaid
flowchart LR
    T[Topic] --> R[Researcher]
    S[DuckDuckGo HTML search] -. keyless tool .- R
    R -- research brief with URLs --> O[Outline Strategist]
    O -- outline with word budgets --> W[Writer]
    W -- full draft with citations --> E[Editor]
    E --> P[Final post plus numbered sources]
```

The pattern repeats across all five crews: **one tool-using collector feeds tool-free specialists.** Collectors run cool (temperature 0.2–0.3, higher `max_iter`), synthesists run warmer (0.5–0.8, `max_iter=3`).

Shared pieces:

- `shared/llm.py` — the single LLM factory. Every crew calls `get_llm(temperature=...)`; swap providers in one file.
- `shared/tools.py` — keyless DuckDuckGo web search (`requests` + BeautifulSoup, no API key).
- Crew-specific tools live with their crew: capped file reading in `crews/code_docs/crew.py`, page extraction in `crews/seo_audit/crew.py`.

All crews use `Process.sequential`. Each `crew.py` docstring notes where `Process.hierarchical` would genuinely help — and what it costs (roughly 2x the calls for a manager agent).

## Quickstart

```bash
git clone https://github.com/AleBrito124356/crewai-team-templates.git
cd crewai-team-templates
python -m venv .venv
.venv\Scripts\activate        # Windows  |  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
copy .env.example .env        # Windows  |  cp .env.example .env on macOS/Linux
```

Get a free NIM key (~2 minutes):

1. Go to [build.nvidia.com](https://build.nvidia.com) and sign up — free accounts include credits.
2. Open any model page, e.g. `meta/llama-3.3-70b-instruct`.
3. Click **Get API Key** — keys start with `nvapi-`.
4. Paste it into `.env` as `NVIDIA_API_KEY`.

Then run the cheapest crew first:

```bash
python main.py launch --brief "TidyTab is a browser extension that auto-groups tabs by project for developers juggling multiple codebases"
```

## Usage

```bash
python main.py content --topic "self-hosting LLMs on a single GPU"
python main.py market  --niche "AI meeting notetakers"
python main.py docs                          # documents this repo itself
python main.py seo     --url https://example.com
python main.py launch  --brief-file brief.txt
python main.py content --topic "..." --quiet # suppress agent chatter
```

Expected output shape for a content run:

```text
$ python main.py content --topic "self-hosting LLMs on a single GPU"

# Agent: Web Researcher
## Using tool: web_search  ... (3-6 searches)
# Agent: Outline Strategist
## Final Answer: outline with 6 sections, word budgets ...
# Agent: Long-form Technical Writer
## Final Answer: full draft ...
# Agent: Line Editor
## Final Answer: final post ...

Done. Blog post saved to output/content-team-20260718-104512.md
```

Each crew's `run.py` also works standalone: `python -m crews.seo_audit.run --url ...`.

## NVIDIA NIM configuration

All model access goes through `shared/llm.py`, which builds a CrewAI `LLM` via litellm's OpenAI-compatible route:

```python
LLM(
    model="openai/meta/llama-3.3-70b-instruct",
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ["NVIDIA_API_KEY"],
)
```

- **Change the model** with `NIM_MODEL` in `.env` — e.g. `qwen/qwen2.5-coder-32b-instruct` noticeably improves the docs crew.
- **Alternative route:** litellm has a native `nvidia_nim/` prefix (`nvidia_nim/meta/llama-3.3-70b-instruct`, reads `NVIDIA_NIM_API_KEY`, no `base_url` needed). Same servers; this repo uses the `openai/` prefix because it is portable to any OpenAI-compatible host — point `base_url` at Ollama, vLLM, or LM Studio and everything still works.

## Project structure

```text
crewai-team-templates/
├── main.py                  # dispatcher: python main.py <crew> [options]
├── requirements.txt
├── .env.example
├── shared/
│   ├── llm.py               # NIM-backed LLM factory used by every crew
│   ├── tools.py             # keyless DuckDuckGo web search tool
│   └── output.py            # timestamped report writer -> output/
├── crews/
│   ├── content_team/        # researcher -> outline -> writer -> editor
│   │   ├── crew.py          # agents, tasks, tools, Crew assembly
│   │   └── run.py           # CLI for this crew
│   ├── market_research/     # scout -> features -> pricing -> report
│   ├── code_docs/           # reader -> api docs -> readme  (capped file tools)
│   ├── seo_audit/           # fetcher -> technical -> content -> fixes
│   └── product_launch/      # positioning -> landing -> emails -> social
└── output/                  # generated reports land here — gitignored
```

## Extending: add a sixth crew

1. Create `crews/my_crew/` with `crew.py` exposing `build_crew(...) -> Crew` and a `run.py` copied from any existing crew.
2. Define agents with a specific persona and a `max_iter` cap; give tools only to the collector.
3. Chain tasks with `context=[...]` and write a real `expected_output` for each — it is the contract that keeps a 4-agent pipeline coherent.
4. Register the module in `COMMANDS` in `main.py`.

## Related projects

- [langgraph-agent-flows](https://github.com/AleBrito124356/langgraph-agent-flows) — 8 LangGraph agent topologies on free NIM models, for when you want explicit graph control flow instead of role-based crews.
- [nim-agent-lab](https://github.com/AleBrito124356/nim-agent-lab) — 12 agent patterns in pure Python, the no-framework counterpart to this repo.
- [agent-tools-library](https://github.com/AleBrito124356/agent-tools-library) — 25+ tested agent tools with schemas and Pydantic validation, easy to wrap as CrewAI `BaseTool`s.
- [agent-memory-systems](https://github.com/AleBrito124356/agent-memory-systems) — five swappable memory architectures for when your crew needs recall across runs.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Alejandro Brito.
