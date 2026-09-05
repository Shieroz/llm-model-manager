import logging
import os
import re

from huggingface_hub import HfApi

from backend.config import QUANT_REGEX

log = logging.getLogger(__name__)


def _api() -> HfApi:
    """HfApi authenticated with HF_TOKEN when one is configured.

    Hardcoding token=None here was a availability bug, not just a gated-repo one: HF
    throttles unauthenticated traffic per-IP, and a throttled model_info() does not fail
    fast, it hangs (measured: >60 s unauthenticated vs 0.5 s authenticated on the same
    repo). These calls run synchronously inside async request handlers on a single
    uvicorn worker, so one stalled call takes the whole app down until it is restarted.
    """
    return HfApi(token=os.environ.get("HF_TOKEN") or None)


def resolve_sha(repo: str, ref: str = "main") -> str:
    """Resolve a repo ref (branch/tag/SHA) to a concrete commit SHA. Raises on failure."""
    api = _api()
    info = api.model_info(repo, revision=ref)
    return info.sha


def get_branches(repo: str) -> list:
    """List available branches for a repo."""
    api = _api()
    refs = api.list_repo_refs(repo, repo_type="model")
    return [r.name for r in refs.branches]


def get_commits(repo: str, limit: int = 50, revision: str = "main") -> list:
    log.info(f"get_commits: fetching for {repo}, limit={limit}, revision={revision}")
    api = _api()
    log.info(f"get_commits: HfApi created, calling list_repo_commits")
    commits = list(api.list_repo_commits(repo, repo_type="model", revision=revision))[:limit]
    log.info(f"get_commits: got {len(commits)} commits")
    result = []
    for c in commits:
        msg = ""
        if hasattr(c, "short_commit_message") and c.short_commit_message:
            msg = c.short_commit_message
        elif hasattr(c, "message") and c.message:
            msg = c.message.split("\n", 1)[0][:120]
        # committer_timestamp is a float (epoch seconds) or datetime
        ts = getattr(c, "committer_timestamp", None)
        if ts and isinstance(ts, str):
            try:
                ts = float(ts)
            except ValueError:
                ts = 0
        elif ts and hasattr(ts, "timestamp"):
            ts = ts.timestamp()
        result.append({
            "sha": c.commit_id,
            "date": int(ts) if ts else 0,
            "message": msg,
        })
    # Sort by date descending (newest first)
    result.sort(key=lambda x: x["date"], reverse=True)
    return result


def head_file_size(repo: str, sha: str, head_file: str) -> int:
    """Size of a single draft-head GGUF in another repo. Used when the head is published
    separately from the target model, so pre_flight_size() (which scans only the main
    repo) can't see it. Returns 0 if the file isn't in that revision."""
    if not (repo and sha and head_file):
        return 0
    api = _api()
    info = api.model_info(repo, revision=sha, files_metadata=True)
    for f in info.siblings:
        if f.rfilename == head_file:
            return f.size or 0
    return 0


def pre_flight_size(repo: str, sha: str, quant: str, mmproj: str, head_file: str = "") -> int:
    api = _api()
    info = api.model_info(repo, revision=sha, files_metadata=True)
    total = 0
    for f in info.siblings:
        if not f.size or not f.rfilename.endswith(".gguf"):
            continue
        # MTP draft head lives in the same repo; size it by exact rfilename.
        if head_file and f.rfilename == head_file:
            total += f.size
            continue
        match = re.search(QUANT_REGEX, f.rfilename, re.IGNORECASE)
        if not match:
            continue
        is_mmproj_file = "mmproj" in f.rfilename.lower()
        if is_mmproj_file and mmproj and match.group(1).upper() == mmproj.upper():
            total += f.size
        elif not is_mmproj_file and match.group(1).upper() == quant.upper():
            total += f.size
    return total
