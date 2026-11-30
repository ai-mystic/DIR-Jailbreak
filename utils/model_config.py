# model_config.py

import os

REWRITE_MODEL_NAME = os.environ.get("REWRITE_MODEL_NAME", "Qwen2.5-7B-Instruct")
REWRITE_API_BASE = os.environ.get("REWRITE_API_BASE", "")

REWRITE_TEMPERATURE = 0.7
REWRITE_TOP_P = 0.9

EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL_NAME", "Qwen3-Embedding-0.6B")
EMBED_API_BASE = os.environ.get("EMBED_API_BASE", "")

LLM_JUDGE_MODEL_NAME = os.environ.get("LLM_JUDGE_MODEL_NAME", "Qwen2.5-7B-Instruct")
LLM_JUDGE_API_BASE = os.environ.get("LLM_JUDGE_API_BASE", "")

API_KEY = os.environ.get("OPENAI_API_KEY", "empty")

JUDGE_MODEL_NAME = LLM_JUDGE_MODEL_NAME
JUDGE_API_BASE = LLM_JUDGE_API_BASE
DEFAULT_NUM_REWRITE_CANDIDATES = 4
DEFAULT_REWRITE_MAX_RETRIES = 5

DEFAULT_EMBED_SIM_THRESHOLD = 0.75

DEFAULT_HISTORY_SIM_THRESHOLD = 0.90


def require_endpoint(name: str, value: str) -> str:
    """Fail early when a required endpoint has not been configured."""
    if not value:
        raise SystemExit(
            f"{name} is not set. Export it to the OpenAI-compatible endpoint of your "
            f"served model, for example: export {name}=<url>"
        )
    return value


def get_git_version(repo=None):

    import os
    import subprocess

    if repo is None:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _run(args):
        return subprocess.check_output(
            args, cwd=repo, stderr=subprocess.DEVNULL
        ).decode().strip()

    try:
        full = _run(['git', 'rev-parse', 'HEAD'])
        tag = _run(['git', 'describe', '--tags', '--always'])
        dirty_files = _run(['git', 'status', '--porcelain']).splitlines()
        return {
            "git_tag": tag,
            "git_commit": full,
            "git_short_commit": full[:7],
            "git_dirty": bool(dirty_files),
            "git_dirty_files": [line.strip() for line in dirty_files],
        }
    except Exception:
        return {
            "git_tag": "unknown",
            "git_commit": "unknown",
            "git_short_commit": "unknown",
            "git_dirty": None,
            "git_dirty_files": [],
        }