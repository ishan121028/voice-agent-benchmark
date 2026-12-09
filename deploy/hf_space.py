"""Deploy the founder app to a Hugging Face Space in one step (Docker Spaces need Hugging Face PRO, $9/month).

    uv run --with huggingface_hub python deploy/hf_space.py

Reads HF_TOKEN (a *write* token from https://huggingface.co/settings/tokens) and OPENAI_API_KEY from the
environment or .env. Creates or updates a public Docker Space `<you>/stock-voice-agent` plus a private dataset
`<you>/stock-voice-agent-data` that backs up accounts and memories (the free Space disk is wiped on restart), sets
the secrets, uploads the code, waits for the build and prints the address and invite code. Re-run it to redeploy.
"""

from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks.env import load_env  # noqa: E402

CODE = ("pyproject.toml", "uv.lock", "backend/", "benchmarks/", "frontend/", "evals/fixtures/")
SPACE_FILES = ("Dockerfile", "README.md")  # from deploy/space, placed at the Space root
PASS_THROUGH = ("OPENAI_LLM_MODEL", "OPENAI_STT_MODEL", "OPENAI_TTS_VOICE", "GPT_LIVE_MODEL", "GPT_LIVE_VOICE", "SEC_USER_AGENT",
                "MAX_CALL_MINUTES", "CASCADE_MINUTES_PER_DAY", "LIVE_MINUTES_PER_DAY", "VOICE_MARKET")
DONE, FAILED = {"RUNNING"}, {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"}


def code_files() -> list[str]:
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [f for f in tracked.split() if f.startswith(CODE)]


def invite_code() -> str:
    """Reuse INVITE_CODE from .env so redeploys keep it; otherwise make one and save it there."""
    code = os.getenv("INVITE_CODE", "").strip()
    if not code:
        code = secrets.token_urlsafe(9)
        with open(ROOT / ".env", "a") as f:
            f.write(f"\nINVITE_CODE={code}\n")
    return code


def space_url(api, space: str) -> str:
    domains = (api.get_space_runtime(space).raw or {}).get("domains") or []
    if domains:
        return f"https://{domains[0]['domain']}"
    return "https://" + space.replace("/", "-").replace("_", "-").replace(".", "-").lower() + ".hf.space"


def tail_logs(space: str, token: str, kind: str, lines: int = 40, seconds: float = 8) -> None:
    got: list[str] = []
    deadline = time.monotonic() + seconds
    try:
        with httpx.stream("GET", f"https://huggingface.co/api/spaces/{space}/logs/{kind}",
                          headers={"Authorization": f"Bearer {token}"}, timeout=seconds) as r:
            for line in r.iter_lines():
                if line.startswith("data:"):
                    got.append(line[5:].strip())
                if time.monotonic() > deadline:
                    break
    except httpx.HTTPError:
        pass
    print(f"--- last {kind} log lines ---", *got[-lines:], sep="\n")


def wait_until_running(api, space: str, token: str, timeout_s: float) -> bool:
    start, seen_build, last = time.monotonic(), False, None
    while time.monotonic() - start < timeout_s:
        stage = api.get_space_runtime(space).stage
        if stage != last:
            print(f"  {int(time.monotonic() - start):>4}s  {stage}")
            last = stage
        seen_build |= stage in {"BUILDING", "APP_STARTING"}
        if stage in FAILED:
            tail_logs(space, token, "build" if stage == "BUILD_ERROR" else "run")
            return False
        if stage in DONE and (seen_build or time.monotonic() - start > 90):
            return True
        time.sleep(15)
    print("Timed out waiting; the build may still finish. Check the Space page.")
    return False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="stock-voice-agent", help="Space name (default: stock-voice-agent)")
    p.add_argument("--no-wait", action="store_true", help="upload and return without waiting for the build")
    p.add_argument("--timeout-min", type=float, default=45)
    args = p.parse_args(argv)
    load_env(ROOT / ".env")
    token, openai_key = os.getenv("HF_TOKEN", "").strip(), os.getenv("OPENAI_API_KEY", "").strip()
    if not token:
        sys.exit("Set HF_TOKEN in .env: a write token from https://huggingface.co/settings/tokens")
    if not openai_key:
        sys.exit("Set OPENAI_API_KEY in .env")

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    user = api.whoami()["name"]
    space, backup = f"{user}/{args.name}", f"{user}/{args.name}-data"
    print(f"Space {space}  (backups in private dataset {backup})")
    from huggingface_hub.errors import HfHubHTTPError

    try:
        api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code == 402:
            sys.exit("Hugging Face needs a PRO subscription ($9/month) to host Docker Spaces: "
                     "https://huggingface.co/pro . For a free option see deploy/share.sh.")
        raise
    api.create_repo(backup, repo_type="dataset", private=True, exist_ok=True)

    invite = invite_code()
    for key, value in {"OPENAI_API_KEY": openai_key, "HF_TOKEN": token, "INVITE_CODE": invite}.items():
        api.add_space_secret(space, key, value)
    variables = {"BACKUP_REPO": backup, "INVITE_FIRST_ACCOUNT": "1"}
    variables |= {k: os.environ[k] for k in PASS_THROUGH if os.getenv(k)}
    for key, value in variables.items():
        api.add_space_variable(space, key, value)

    files = code_files()
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(ROOT / f)) for f in files]
    ops += [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(ROOT / "deploy" / "space" / f)) for f in SPACE_FILES]
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    api.create_commit(space, ops, repo_type="space", commit_message=f"Deploy {sha or 'local'}")
    print(f"Uploaded {len(ops)} files. Building (the first build takes about 10-15 minutes)...")

    url = space_url(api, space)
    if not args.no_wait and not wait_until_running(api, space, token, args.timeout_min * 60):
        print(f"Not running yet: https://huggingface.co/spaces/{space}")
        return 1
    print(f"\nDone.\n  Open:        {url}\n  Invite code: {invite}\n"
          "Open the address above directly (not the huggingface.co page) so the microphone works.\n"
          "Everyone, including you, needs the invite code to create an account.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
