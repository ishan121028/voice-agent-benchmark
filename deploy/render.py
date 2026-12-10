"""Deploy the founder app to Render's free plan in one step (no card needed).

    uv run python deploy/render.py

Reads RENDER_API_KEY (Render dashboard > Account settings > API keys) and OPENAI_API_KEY from the environment or
.env. Creates or updates the free web service `stock-voice-agent` from this public GitHub repo, sets its settings,
waits for the build and prints the address. Re-run it to redeploy the latest pushed commit.

A free Render service has no disk and sleeps after 15 minutes without visitors, which wipes its files. With
HF_TOKEN set (a free Hugging Face *write* token), the script also creates a private dataset and the app keeps
accounts and memories there (see backend/app/backup.py). Without it, everything resets when the service sleeps.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks.env import load_env  # noqa: E402
from deploy.hf_space import PASS_THROUGH  # noqa: E402

API = "https://api.render.com/v1"
HF = "https://huggingface.co/api"
LIVE = {"live"}
FAILED = {"build_failed", "update_failed", "canceled", "pre_deploy_failed", "deactivated"}


def public_repo_url() -> str:
    """https URL of the `origin` GitHub repo (works with ssh host aliases such as git@github-personal:)."""
    remote = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    m = re.search(r"[:/]([\w.-]+/[\w.-]+?)(?:\.git)?$", remote)
    if not m:
        sys.exit(f"Can't read a GitHub repo from origin: {remote}")
    return f"https://github.com/{m.group(1)}"


def backup_dataset(hf: httpx.Client, name: str) -> str:
    """Create (or reuse) the private Hugging Face dataset that holds app.db; return its id."""
    user = hf.get(f"{HF}/whoami-v2").raise_for_status().json()["name"]
    r = hf.post(f"{HF}/repos/create", json={"type": "dataset", "name": f"{name}-data", "private": True})
    if r.status_code != 409:  # 409: it already exists
        r.raise_for_status()
    return f"{user}/{name}-data"


def find_service(api: httpx.Client, owner: str, name: str) -> dict | None:
    for item in api.get("/services", params={"name": name, "ownerId": owner, "limit": 20}).raise_for_status().json():
        if item["service"]["name"] == name:
            return item["service"]
    return None


def wait_for_deploy(api: httpx.Client, service_id: str, deploy_id: str, timeout_s: float,
                    poll_s: float = 15) -> bool:
    start, last = time.monotonic(), None
    while time.monotonic() - start < timeout_s:
        status = api.get(f"/services/{service_id}/deploys/{deploy_id}").raise_for_status().json()["status"]
        if status != last:
            print(f"  {int(time.monotonic() - start):>4}s  {status}")
            last = status
        if status in LIVE:
            return True
        if status in FAILED:
            return False
        time.sleep(poll_s)
    print("Timed out waiting; the build may still finish. Check the Render dashboard.")
    return False


def main(argv: list[str] | None = None, api: httpx.Client | None = None, hf: httpx.Client | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="stock-voice-agent", help="service name (default: stock-voice-agent)")
    p.add_argument("--region", default="oregon", choices=["oregon", "ohio", "virginia", "frankfurt", "singapore"],
                   help="default oregon: close to OpenAI, which the app calls several times per reply")
    p.add_argument("--no-wait", action="store_true", help="start the deploy and return")
    p.add_argument("--timeout-min", type=float, default=30)
    args = p.parse_args(argv)
    load_env(ROOT / ".env")
    key, openai_key = os.getenv("RENDER_API_KEY", "").strip(), os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        sys.exit("Set RENDER_API_KEY in .env: Render dashboard > Account settings > API keys")
    if not openai_key:
        sys.exit("Set OPENAI_API_KEY in .env")
    api = api or httpx.Client(base_url=API, headers={"Authorization": f"Bearer {key}"}, timeout=30)

    env = {"OPENAI_API_KEY": openai_key, "OPEN_SIGNUP": "1", "COOKIE_SECURE": "1",
           "SITE_CASCADE_MINUTES_PER_DAY": os.getenv("SITE_CASCADE_MINUTES_PER_DAY", "120"),
           "SITE_LIVE_MINUTES_PER_DAY": os.getenv("SITE_LIVE_MINUTES_PER_DAY", "30")}
    env |= {k: os.environ[k] for k in PASS_THROUGH if os.getenv(k)}
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if hf_token:
        hf = hf or httpx.Client(headers={"Authorization": f"Bearer {hf_token}"}, timeout=30)
        env |= {"HF_TOKEN": hf_token, "BACKUP_REPO": backup_dataset(hf, args.name)}
        print(f"Accounts and memories are backed up to the private dataset {env['BACKUP_REPO']}")
    else:
        print("No HF_TOKEN: accounts and memories will reset whenever the free service sleeps.")
    env_vars = [{"key": k, "value": v} for k, v in env.items()]

    owner = api.get("/owners", params={"limit": 1}).raise_for_status().json()[0]["owner"]["id"]
    service = find_service(api, owner, args.name)
    if service is None:
        body = {"type": "web_service", "name": args.name, "ownerId": owner, "repo": public_repo_url(),
                "branch": "main", "autoDeployTrigger": "off", "envVars": env_vars,
                "serviceDetails": {"runtime": "docker", "plan": "free", "region": args.region,
                                   "healthCheckPath": "/healthz",
                                   "envSpecificDetails": {"dockerfilePath": "./Dockerfile", "dockerContext": "."}}}
        r = api.post("/services", json=body)
        if r.status_code >= 400:
            sys.exit(f"Render refused to create the service ({r.status_code}): {r.text}")
        created = r.json()
        service, deploy_id = created["service"], created.get("deployId")
        print(f"Created {args.name} ({args.region}, free plan).")
    else:
        api.put(f"/services/{service['id']}/env-vars", json=env_vars).raise_for_status()
        deploy_id = None
        print(f"Updating {args.name}.")
    if not deploy_id:
        r = api.post(f"/services/{service['id']}/deploys", json={}).raise_for_status()
        deploy_id = (r.json() if r.content else {}).get("id")
    if not deploy_id:  # a queued deploy can come back without a body
        latest = api.get(f"/services/{service['id']}/deploys", params={"limit": 1}).raise_for_status().json()
        deploy_id = latest[0]["deploy"]["id"]

    url = (service.get("serviceDetails") or {}).get("url") or f"https://{args.name}.onrender.com"
    print("Building (the first build takes about 5-10 minutes)...")
    if not args.no_wait and not wait_for_deploy(api, service["id"], deploy_id, args.timeout_min * 60):
        print(f"Not live. Logs: {service.get('dashboardUrl', 'https://dashboard.render.com')}")
        return 1
    print(f"\nDone.\n  Open:        {url}\n"
          "The free service sleeps after 15 idle minutes; the first visit after that takes about a minute.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
