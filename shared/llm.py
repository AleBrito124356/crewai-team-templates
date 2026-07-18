"""Central LLM configuration - every crew gets its model from here.

CrewAI delegates all model calls to litellm, so any provider litellm speaks
works in this repo. The default is NVIDIA NIM's OpenAI-compatible endpoint
because it is free to start and hosts strong open models.

Route used below (explicit OpenAI-compatible):

    model    = "openai/meta/llama-3.3-70b-instruct"
    api_base = "https://integrate.api.nvidia.com/v1"
    api_key  = NVIDIA_API_KEY

Alternative route (litellm's native NIM provider):

    model = "nvidia_nim/meta/llama-3.3-70b-instruct"

With the "nvidia_nim/" prefix litellm reads NVIDIA_NIM_API_KEY and targets
the same servers with no api_base needed. Both routes are equivalent; the
"openai/" prefix is used here because it makes the endpoint explicit and
portable to any other OpenAI-compatible host - Ollama, vLLM, LM Studio -
by changing a single URL.
"""

import os
import sys

from crewai import LLM

NIM_API_BASE = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "meta/llama-3.3-70b-instruct"

_SIGNUP_HELP = """\
NVIDIA_API_KEY is not set.

Get a free key in about two minutes:

  1. Go to https://build.nvidia.com and sign in - a free account includes credits.
  2. Open any model page, for example meta/llama-3.3-70b-instruct.
  3. Click "Get API Key". Keys start with nvapi-.
  4. Copy .env.example to .env and paste the key:

       NVIDIA_API_KEY=nvapi-XXXXXXXXXXXXXXXXXXXXXXXX
"""


def require_api_key() -> str:
    """Return the NIM API key, or exit with setup instructions if it is missing."""
    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not key:
        sys.exit(_SIGNUP_HELP)
    return key


def get_llm(temperature: float = 0.7) -> LLM:
    """Build a CrewAI LLM handle pointed at NVIDIA NIM.

    The model is overridable with the NIM_MODEL env var, for example
    NIM_MODEL=qwen/qwen2.5-coder-32b-instruct for code-heavy crews.
    Crews request different temperatures: analytical agents run cool,
    copywriting agents run warmer.
    """
    model = os.environ.get("NIM_MODEL", "").strip() or DEFAULT_MODEL
    return LLM(
        model=f"openai/{model}",
        base_url=NIM_API_BASE,
        api_key=require_api_key(),
        temperature=temperature,
    )
