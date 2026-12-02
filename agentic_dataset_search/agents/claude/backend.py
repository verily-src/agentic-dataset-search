"""Backend settings for Claude, on Vertex AI or the Anthropic API."""

import os


def _vertex_project() -> str | None:
    return os.environ.get("VERTEX_PROJECT_ID")


def agent_env() -> dict[str, str]:
    """Returns environment overrides for the Claude Code CLI.

    - The same backend as the other Claude calls.
    - Five-minute cache writes on every request, so cache writes have one
      rate.
    """
    project_id = _vertex_project()
    if project_id:
        backend = {
            "CLAUDE_CODE_USE_VERTEX": "1",
            "ANTHROPIC_VERTEX_PROJECT_ID": project_id,
            "CLOUD_ML_REGION": os.environ["CLOUD_ML_REGION"],
        }
    else:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set VERTEX_PROJECT_ID and CLOUD_ML_REGION for "
                "Vertex, or ANTHROPIC_API_KEY."
            )
        backend = {"CLAUDE_CODE_USE_VERTEX": "0", "ANTHROPIC_API_KEY": api_key}
    return {**backend, "FORCE_PROMPT_CACHING_5M": "1"}
