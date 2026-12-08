# Deploying the founder app

The app is one Python process (Starlette + uvicorn) with a SQLite file for accounts, memories and call history.
It needs an `OPENAI_API_KEY`. Browsers only allow the microphone on `https://` pages (or `localhost`), so put it
behind HTTPS.

## Docker

```bash
docker build -t voice-agent .
docker run -d --name voice-agent -p 8080:8080 -v voice-agent-data:/data \
  -e OPENAI_API_KEY=sk-... -e INVITE_CODE=pick-something -e COOKIE_SECURE=1 voice-agent
```

- Data is kept in the `/data` volume. Back up `/data/app.db` to keep accounts and memories.
- To add the local Smart Turn model, build with `--build-arg EXTRAS="--extra smart-turn"` and set `VOICE_TURN=smart`.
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
| `MAX_CALL_MINUTES` | 5 | Longest single call. |
| `CASCADE_MINUTES_PER_DAY` / `LIVE_MINUTES_PER_DAY` | 60 / 20 | Per person per day (UTC). Live costs about $0.05 a minute. |
| `COOKIE_SECURE` | empty | Set to `1` behind HTTPS. |
| `VOICE_TTS` | openai | `openai` or `cartesia`. |
| `VOICE_MARKET` | live | `live` (Yahoo daily prices) or `fixture` (frozen prices). |

## Security notes

- Session cookies are HttpOnly and SameSite=Lax; the call socket also checks that the `Origin` matches the host.
- Failed sign-ins are rate limited per address (10 per 10 minutes).
- Only one open call per person at a time.
