# Hosting factordesk

One container serves the dashboard and its API on one port. The site has no login: anyone who
can reach the address can use it.

## Build and run

```sh
docker build -t factordesk .
docker run -d --name factordesk -p 8000:8000 -v factordesk-data:/data --restart unless-stopped factordesk
```

Open `http://<server>:8000/`. The health check is `GET /api/health`.

- **Port:** the server listens on `$PORT` (default 8000). Render, Railway, Fly.io and Cloud Run set
  it themselves.
- **Data:** factor files, price caches and the nowcast live in `/data`. Mount a persistent volume
  there; without one every restart downloads everything again.
- **First start:** the IIMA and Ken French files download on the first report (seconds). The India
  nowcast builds in the background and takes several minutes the first time; a nowcast report
  waits for it and shows its progress. Open one nowcast report after deploying to warm it up.
- **HTTPS:** put the container behind the host's HTTPS (Render, Railway, Fly.io and Cloud Run do
  this for you) or a reverse proxy such as Caddy:

  ```
  factordesk.example.com {
      reverse_proxy 127.0.0.1:8000
  }
  ```

- **Size:** one small instance (1 vCPU, 2 GB RAM) is enough for a small audience. Run one
  instance only: the caches are in memory and on the local volume.
- **Optional:** set `FRED_API_KEY` for the keyed FRED API (the nowcast's short rate); without it
  the public CSV endpoint is used.

## Before going public

- Prices come from Yahoo Finance through yfinance, factors from IIM Ahmedabad and Ken French, fund
  NAVs from AMFI. Check that their terms allow a public site.
- The code is under the factordesk Noncommercial License (see `LICENSE`).
- Heavy traffic can get the server rate-limited by Yahoo; the site then shows a rate-limit error
  until it clears.
