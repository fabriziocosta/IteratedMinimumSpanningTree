# IMSTE Explorer

A self-hosted browser app for preparing datasets, fitting IMSTE, and exploring
the resulting embedding. The app is kept separate from the core Python package
and imports that package from the repository root.

## Run with Docker Compose

From this directory:

```bash
docker compose up --build
```

Then open <http://localhost:8000>. Dataset files, vectorized features, run
coordinates, and SQLite metadata are stored in `webapp/workspace/` on the host.
The default text and image preset downloads `google/embeddinggemma-2` the first
time it runs. Graph vectorization uses NSPPK.

The neighborhood grid fetches source previews by item ID and renders each cell
as an image, text excerpt, or mini graph. Preview data and graph layouts are
cached for the browser session/server process so revisiting nearby items avoids
reloading source records and recalculating graph layouts.

## Supported uploads

- **Text:** CSV or JSON array / `items` array of records. Choose the text and
  ID columns on upload (`text` and `id` by default); remaining fields become
  metadata.
- **Images:** ZIP of image files. An optional `manifest.csv` inside the ZIP can
  provide `id`, `path`, and metadata columns. Without it, relative filenames
  become IDs.
- **Graphs:** JSON object with a `graphs` array. Each graph has an `id`, a
  `nodes` array, and an `edges` array containing `source` and `target` values.

Example graph collection:

```json
{
  "graphs": [
    {
      "id": "network-01",
      "metadata": {"group": "example"},
      "nodes": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}],
      "edges": [{"source": "a", "target": "b"}]
    }
  ]
}
```

`GET /api/estimator-parameters` describes the estimator parameters exposed by
the browser. Callback hooks and the duplicate raw-input preprocessor option are
managed by the server; explicit initialization coordinates can be supplied as
JSON.

## Development

Start the API from the repository root after installing `webapp/requirements.txt`:

```bash
uvicorn webapp.backend.app.main:app --reload --port 8000
```

Start the frontend separately from `webapp/frontend/` with `npm install` and
`npm run dev`. The Vite server proxies `/api` requests to port 8000.
