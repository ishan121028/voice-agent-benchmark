# Deploying the founder app

The app is one Python process (Starlette + uvicorn) with a SQLite file for accounts, memories and call history.
It needs an `OPENAI_API_KEY`. Browsers only allow the microphone on `https://` pages (or `localhost`), so put it
behind HTTPS.

## Free and always on, one command: Render

Render's free web service needs no card. It has 512 MB of memory and a tenth of a CPU, and it sleeps after 15
minutes without visitors; the next visit wakes it in about a minute. That is fine for one person. It runs the light
Cascade setup (word-based end of turn, no local emotion model), because the local models don't fit in 512 MB.

1. Sign up at https://render.com with GitHub (free, no card). Create a key under Account settings > API keys
   and add `RENDER_API_KEY=rnd_...` to `.env`.
2. Optional but recommended: add a free Hugging Face write token as `HF_TOKEN`. The free service has no disk, so
   without it accounts and memories reset each time it sleeps.
3. Run:

```bash
uv run python deploy/render.py
```

It creates the free service `stock-voice-agent` from this public GitHub repo in Oregon (near OpenAI; change it
with `--region`). It also sets the settings and the private backup dataset, waits for the build (about 5–10
minutes) and prints the address. Sign-up is open to anyone (`OPEN_SIGNUP=1`), with site-wide daily caps of 120
Cascade and 30 Live minutes to protect the API budget. Push your changes first, then re-run it to redeploy.

## Free, one command: share from this Mac

`deploy/share.sh` starts the app and a free Cloudflare quick tunnel, then prints a public `https://` address and the
invite code. No account or card is needed.

```bash
brew install cloudflared   # once
deploy/share.sh            # Ctrl+C stops both
```

- It runs the full Cascade stack (set `VOICE_TURN=smart` and `VOICE_EMOTION=emotion2vec` in `.env`).
- The address works only while the Mac is awake and the script runs. It changes on every restart.
- Everyone needs the invite code (`INVITE_CODE`, with `INVITE_FIRST_ACCOUNT=1`).
- Some networks block UDP, so the script uses `--protocol http2`. Logs are in `/tmp/founder-app-<port>.log` and
  `/tmp/cloudflared-<port>.log`.

## Always on, one command: Hugging Face Spaces (PRO)

Since late 2026, Docker Spaces need an HF PRO plan ($9/month). Without it, the script stops with a clear message
and creates nothing. A CPU Space (2 vCPU, 16 GB RAM, HTTPS, WebSockets) runs the full Cascade stack, including the
local Smart Turn and emotion2vec models. Calls still use your OpenAI credits (see the limits below).

1. Create a **write** token at https://huggingface.co/settings/tokens and add `HF_TOKEN=hf_...` to `.env`
   (next to `OPENAI_API_KEY`).
2. Run:

```bash
uv run --with huggingface_hub python deploy/hf_space.py
```

It creates the public Space `<you>/stock-voice-agent` and a private dataset `<you>/stock-voice-agent-data`. It
also sets the secrets, uploads the code, waits for the build (about 10–15 minutes the first time) and prints the
address and invite code. Re-run it to redeploy.

- Open the `https://<you>-stock-voice-agent.hf.space` address directly. Embedded on the huggingface.co page, the
  microphone and the sign-in cookie may be blocked.
- The Space disk is wiped on every restart. So the app restores `app.db` (accounts, memories, paper accounts)
  from the private dataset at start-up, and uploads it every 2 minutes when it has changed (`BACKUP_REPO`,
  `HF_TOKEN`).
- Everyone needs the invite code, including the first account (`INVITE_FIRST_ACCOUNT=1`). The deploy script
  keeps the code in `.env` as `INVITE_CODE`.
- A CPU Space sleeps after 48 hours without visitors. The next visit wakes it in about a minute.

## Docker

```bash
docker build -t voice-agent .
docker run -d --name voice-agent -p 8080:8080 -v voice-agent-data:/data \
  -e OPENAI_API_KEY=sk-... -e INVITE_CODE=pick-something -e COOKIE_SECURE=1 voice-agent
```

- Data is kept in the `/data` volume. Back up `/data/app.db` to keep accounts and memories.
- To add the local Smart Turn model, build with `--build-arg EXTRAS="--extra backup --extra smart-turn"` and set `VOICE_TURN=smart`.
- Health check: `GET /healthz`.

## HTTPS

Any reverse proxy that forwards WebSockets works. With [Caddy](https://caddyserver.com/), which gets a certificate
automatically:

```
agent.example.com {
    reverse_proxy 127.0.0.1:8080
}
```

On a single VM: run the container, point a DNS record at the VM, run Caddy with the file above, and open
`https://agent.example.com`. Platforms that terminate TLS for you (Fly.io, Render, Railway) also work. Expose port
8080, attach a persistent volume at `/data`, and keep one instance, because SQLite and the per-user call lock are
local to the process.

## Settings

All settings are environment variables; see `.env.example` (section "Founder web app").

| Variable | Default | Meaning |
|---|---|---|
| `INVITE_CODE` | empty | Needed to sign up after the first account. Empty means no one else can sign up. |
| `INVITE_FIRST_ACCOUNT` | empty | Set to `1` to need `INVITE_CODE` for the first account too (public URLs). |
| `OPEN_SIGNUP` | empty | Set to `1` to let anyone sign up without an invite code. |
| `BACKUP_REPO` + `HF_TOKEN` | empty | Private Hugging Face dataset that holds a copy of `app.db` (for hosts without a disk). |
| `MAX_CALL_MINUTES` | 5 | Longest single call. |
| `CASCADE_MINUTES_PER_DAY` / `LIVE_MINUTES_PER_DAY` | 60 / 20 | Per person per day (UTC). Live costs about $0.05 a minute. |
| `SITE_CASCADE_MINUTES_PER_DAY` / `SITE_LIVE_MINUTES_PER_DAY` | 0 / 0 | Across everyone per day (UTC); 0 means no limit. |
| `COOKIE_SECURE` | empty | Set to `1` behind HTTPS. |
| `VOICE_TTS` | openai | `openai` or `cartesia`. |
| `VOICE_MARKET` | live | `live` (Yahoo daily prices) or `fixture` (frozen prices). |

## Security notes

- Session cookies are HttpOnly and SameSite=Lax; the call socket also checks that the `Origin` matches the host.
- Failed sign-ins are rate limited per address (10 per 10 minutes).
- Only one open call per person at a time.
