# Immich Face Search

> Vibe coded with [Claude Code](https://claude.ai/code).

Upload a photo and find every picture of that person in your [Immich](https://immich.app) library using face recognition.

## How it works

1. Upload a photo (or take a selfie on mobile)
2. Faces are detected and you pick the one to search for
3. The app matches it against your Immich people using face embeddings
4. Every photo of that person is shown in a browsable grid with a save-to-gallery option

Face recognition uses the same **buffalo_l** model that Immich itself uses (insightface via the `immich-machine-learning` Docker service). Person embeddings are stored locally in SQLite and kept in sync with your Immich library.

## Prerequisites

- Docker + Docker Compose
- An Immich instance with face recognition enabled and people identified

## Setup

1. Copy the example env file and fill in your details:

```bash
cp .env.example .env
```

```env
IMMICH_URL=http://your-immich-host:2283
IMMICH_API_KEY=your_api_key_here
```

Generate an API key in Immich → **Account Settings → API Keys**.

2. Build and start:

```bash
docker compose up --build
```

3. Open [http://localhost:3000](http://localhost:3000)

The app will sync all recognized people from your Immich library on first start (this can take a few minutes depending on how many people you have). A status indicator in the top-right shows sync progress.

## Connecting to an existing Immich Docker network

If Immich is already running as a Docker service, you can reach it over the internal network. Add your Immich network to `docker-compose.yml`:

```yaml
services:
  immich-face-search:
    # ...
    networks:
      - immich_default

networks:
  immich_default:
    external: true
```

Then set `IMMICH_URL` to the internal service name, e.g. `http://immich-server:3001`.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `IMMICH_URL` | — | Base URL of your Immich instance (no trailing slash) |
| `IMMICH_API_KEY` | — | Immich API key |
| `PORT` | `3000` | Host port the app listens on |
| `MATCH_THRESHOLD` | `0.45` | Cosine distance threshold — lower is stricter |
| `ML_FACE_MODEL` | `buffalo_l` | InsightFace model name |

## API endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/detect` | Upload a photo, returns detected face crops + embeddings |
| `POST` | `/api/match` | Match a face encoding against the library |
| `GET` | `/api/thumbnail/{personId}` | Proxied person thumbnail from Immich |
| `GET` | `/api/photo/{assetId}?size=thumbnail\|preview` | Proxied asset photo from Immich |
| `GET` | `/api/sync/status` | Current sync status and face count |
| `POST` | `/api/sync` | Force a re-sync with Immich |

## Stack

- **Python / FastAPI** — backend API
- **Immich ML service** (`immich-machine-learning`) — face detection and embedding via buffalo_l
- **SQLite + NumPy** — local face vector storage and cosine similarity matching
- **Vanilla JS** — mobile-optimised frontend (no framework)
- **Docker Compose** — bundles the app and ML service together

## Security note

This app proxies your Immich photos and has no built-in authentication. Run it on a trusted local network or behind an authenticated reverse proxy. Do not expose it directly to the internet.
