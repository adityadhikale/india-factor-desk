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

## Free hosting on Render

Render's free web service runs the same Dockerfile. At the time of writing it gives 512 MB of
memory and a small share of one CPU, sleeps after 15 minutes without visitors and has no
persistent disk; check Render's pricing page for the current terms.

Measured on one server starting with an empty data folder: idle about 170 MB, and an India
nowcast build about 640 MB, more than the plan has. So on the free plan set `FREE_HOST=true`: the
nowcast is not offered (its option disappears from the dashboard and its reports are refused with
the India set as the way out) and fewer reports are kept in memory. With it, sixteen different
India, fund, US and validation reports peaked at about 410 MB and settled near 380 MB.

1. On Render, choose **New > Web Service** and connect the GitHub repository.
2. Runtime: **Docker** (Render finds the `Dockerfile`). Instance type: **Free**.
3. Environment variables: `FREE_HOST=true`, and `FRED_API_KEY` if you have one. Render sets
   `PORT` itself.
4. Health check path: `/api/health`.
5. Deploy. The site is at `https://<service name>.onrender.com`.

What to expect on the free plan:

- **Waking up:** after 15 idle minutes the service sleeps; the next visitor waits about a minute
  for it to start.
- **Empty disk on every start:** the factor files and prices are downloaded again after each
  sleep or deploy, so the first report after waking takes longer (tens of seconds, more on the
  small CPU).
- **Yahoo rate limits:** free hosts share IP addresses, which Yahoo limits more readily. The
  site then shows a rate-limit error for a while.

## Before going public

- Prices come from Yahoo Finance through yfinance, factors from IIM Ahmedabad and Ken French, fund
  NAVs from AMFI. Check that their terms allow a public site.
- The code is under the factordesk Noncommercial License (see `LICENSE`).
- Heavy traffic can get the server rate-limited by Yahoo; the site then shows a rate-limit error
  until it clears.
