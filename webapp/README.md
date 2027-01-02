# IMSTE Explorer

A self-hosted browser app for preparing datasets, fitting IMSTE, and exploring
the resulting embedding. The app is kept separate from the core Python package
and imports that package from the repository root.

## Launch

On macOS, double-click `IMSTE Explorer.command`. It opens the app in your
browser. The launcher uses the IMSTE source in the parent repository folder.
It needs Python 3.10 or newer, Node.js 20 or newer, and an internet connection
on first launch. It creates `webapp/.venv`, installs the Python dependencies,
installs frontend packages, and builds the browser app; keep the Terminal
window open while it runs.

From a terminal, run:

```bash
./run.sh
```

The launcher creates or reuses the local `webapp/.venv`, installs missing
dependencies there, builds the frontend, and launches the API. It works when
called by its path from another directory. Set `IMSTE_WEBAPP_OPEN_BROWSER=0`
to suppress automatic browser opening.

Then open <http://localhost:8000>. Dataset files, vectorized features, run
coordinates, and SQLite metadata are stored in `webapp/workspace/` on the host.
The default text preset and optional image model download `google/embeddinggemma-2` the first
time it runs. For graphs, choose **NSPPK** under **Graph method**. Set
radius, distance and connector (0 disables connector summaries). **Use
simplex features** enables **Max simplex order**; order 2 includes
triangles. Parallel is on by default for new inputs; NSPPK uses
multiple CPU processes when there are enough graphs.

The neighborhood grid fetches source previews by item ID and renders each cell
as an image, text excerpt, or mini graph. Preview data and graph layouts are
cached for the browser session/server process so revisiting nearby items avoids
reloading source records and recalculating graph layouts.

For graph datasets, **Display → Graph layout** controls the selected-item pane.
Single clicks keep the neighborhood on cached, circular previews. Double-click
a graph tile to open the full view. When Graphviz dot is selected, the server
renders and caches a native SVG on demand from the saved nodes, edges, and
labels. Typed graphs use a left-to-right diagram, with distinct colors for
node types and dashed context edges. Provenance and numeric details appear
when saved with the item. Older exports work without DOT source or reimporting. Graphviz
(`dot`) must be installed on the host; the D3 force layout is available without it. The D3 layout runs in your browser.
Drag a node to pin it and click the pinned node to release it.
In the Graphviz view, scroll or pinch to zoom and drag to pan, or use the
**−**, **+**, and **Fit** buttons. With the canvas focused, use the arrow keys
to pan, **+**/**−** to zoom, and **0** to fit. The full-size view uses the same
controls.

### Import a precomputed 2D layout

To explore coordinates produced outside the app, import an
`imste-layout-v1` JSON file from **Dataset → Data type: Graphs → Import a 2D layout**. This
creates a saved embedding using the supplied coordinates as-is; it does not
vectorize or refit them. Each point needs a unique `id`, finite numeric `x` and
`y`, a saved `graph` with `nodes` and `edges`, and optional `metadata` and
`text` fields. Metadata columns can be used with **Color by**. Double-click a neighborhood tile to open its full graph in the selected-item panel.

```json
{
  "format": "imste-layout-v1",
  "name": "Imported layout",
  "coordinate_system": "IMSTE 2D",
  "points": [
    {"id": "train-0001", "x": 0.12, "y": -0.4,
     "graph": {"directed": true, "nodes": [{"id": "n0", "label": "EVENT"}], "edges": []},
     "metadata": {"label": "benign", "split": "train"},
     "text": "Example point"}
  ]
}
```

In **Display → Global view → Map appearance**, Plotly supports a 50–300% dot
size, none/white/black marker outlines, and the Semantic Studio palettes.
**Size contrast** uses the Semantic Studio curve: zero gives equal dots
and higher values make larger items stand out. Size is word count for text,
original width × height in pixels for images, and nodes plus edges for
graphs. Use **Transparency** (0–100%) to reveal overlap in dense regions. It changes point opacity without moving the map or fading selection rings. Appearance preferences are saved in the browser.
When coloring by a category, Explorer draws the largest class behind the
others so it cannot obscure rarer labels. The order does not change as you pan
or zoom. Turn on **Neighborhood → Labels** to see the map’s selected label
on each tile. This works without a supervised target or a new fit.

Refreshing the same tab reopens the current dataset and embedding, including
the selected item, map position, display and fit settings, and pinned D3
nodes. Explorer reconnects to work already running rather than submitting it
again. Files selected but not yet imported need to be chosen again.

## Open or build an embedding

1. Under **Dataset**, select **Text**, **Images** or **Graphs**, then select a
   dataset of that type or import one.
2. Under **Embedding**, choose an existing input embedding to reuse its features
   or **Generate new input embedding** to configure the text method, image
   representation or **NSPPK** graph embedding. Text supports **EmbeddingGemma 2** and
   **TF-IDF**. TF-IDF runs locally without a model download. New TF-IDF
   embeddings use centered PCA with up to 50 dimensions by default. Change
   **PCA dimensions**, or set it to 0 to keep raw sparse TF-IDF. Image pixel
   inputs default to 28×28 grayscale without PCA. Optional image model features
   still default to centered PCA with up to 50 dimensions. Requests are limited only by the available samples and features.
   Previously saved inputs are unchanged. With raw TF-IDF on large corpora, selecting
   `mst_method=prim` avoids FAMST's dense conversion. Choosing a **saved 2D map** instead opens its
   coordinates directly, without generating features or fitting IMSTE.
3. Adjust **IMSTE parameters** and select **Fit embedding** or **Tune IMSTE**.
   **Parameters → Fit emphasis** offers five settings from **Hierarchy** to
   **Local neighbors**. The hierarchy end is an explicit short 30-epoch preset with coarse landmark charts;
   the local end uses a longer fit with PCA group placement. It sets MSTs, epochs and
   related fit parameters without using labels. Other settings and saved maps are
   unchanged. Refit and read the run scores to see the effect on that dataset.
   The slider sets the fitting strategy, not guaranteed values for the scores.
   Editing one of its parameters manually shows **Custom**, with no slider
   thumb selected and a button to apply the modality’s default preset. The same panel
   shows MSTs and epochs. Returning to a profile automatically opens the
   newest saved full map when the prepared inputs, metadata target and all fit
   parameters match. On a cache miss the previous map remains visible; no new
   fit is started until you click **Fit embedding**.
   **Parameters → Local refinement** is on by default for new fits. After IMSTE,
   OpenTSNE runs a label-free pass weighted toward input neighbours (80%) and
   IMSTE spanning-tree links (20%). It adds computation and can change hierarchy;
   it does not guarantee higher scores. Turn it off for plain IMSTE. The toggle
   is independent of Fit emphasis. Refined and plain maps are cached separately;
   old maps are not changed, and viewport refits inherit the source setting.
   Degenerate maps and maps with fewer than four points skip refinement.
   The completion title shows total runtime, with refinement time reported below.
   **Advanced Parameters** includes hierarchy levels and negative ratio. New Explorer fits
   use 2,000 epochs by default, independently of the slider. New image fits use 2 MSTs,
   one hierarchy level, and one-time PCA group placement.
   When opening an earlier map, **Reuse this map’s fit settings** restores
   its feature selection and supported parameters for a new fit. Retired
   density-compaction settings have no effect on a new fit.

Select a point to see its neighborhood. Tiles in the current grid have red
outlines on the global map; the center keeps its larger ring. Double-click
a tile to inspect it. While **Selected item** is open, clicking another point
on the global map replaces the item without closing the panel.

## Supported uploads

- **Text:** Select **Text**, then use **Choose folder** for a folder of UTF-8
  `.txt`, `.md` or `.tex` documents (including subfolders), or **Choose file** for a
  text document, ZIP, TGZ or TAR.GZ. A root `metadata.csv` is picked up
  automatically. It joins on the relative `path` (e.g. `science/paper.md`);
  `label`, `title`, `split` and other columns become document metadata.
  Under **Text dataset metadata**, you can select a separate CSV to use
  instead, or use category folder names for documents without labels.
  The limits are 25 MB compressed, 120 MB expanded, 25,000 files and 2 MB per file.
  CSV and JSON record datasets still work: set the text and ID columns
  (`text` and `id` by default); remaining fields become metadata.
- **Images:** ZIP of image files. An optional `manifest.csv` inside the ZIP can
  provide `id`, `path`, and metadata columns. Without it, relative filenames
  become IDs.
- **Graphs:** JSON object with a `graphs` array. Each graph has an `id`, a
  `nodes` array, and an `edges` array containing `source` and `target` values.
  The arrays can be on the entry itself or inside its `graph` object.
  Import these files with **Import dataset**; a 2D layout is not required.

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

Long-running vectorization and IMSTE runs can be paused, resumed, or stopped
from the progress controls beneath the app title. Progress shows elapsed time and an estimated
remaining time. A paused run can be resumed after a server restart; if its
feature matrix was saved, resuming reuses it and restarts the optimization
stage.

For image datasets, choose **EmbeddingGemma 2** or **None (raw pixels)** in the
preprocessing stage. The raw pixel option accepts mixed image dimensions, fits each image
without cropping into a square canvas, and offers 28 px or 56 px output in
grayscale or RGB. Metadata columns named
`label`, `class`, `target`, `category`, `ground_truth`, `gt`, `digit`, or `y`
(including suffixed variants such as `class_name`) are automatically selected
for map coloring and as the optional supervision target. Change them with the
map's **Color by** selector or the **Metadata target** selector in Fit settings.

### Try the app with MNIST

The repository's MNIST cache can be packed into a balanced image archive. From
the repository root:

```bash
python webapp/tools/prepare_mnist_zip.py \
  data/mnist/cache/mnist_784_v1.npz /tmp/mnist-sample.zip --per-class 100
```

Import that ZIP as **Images**, select `label` as the map color, and choose
**None (raw pixels)** in Fit settings. Each grayscale image becomes a 784-value
pixel vector; labels remain metadata for coloring and inspection. The default
sample is 1,000 images; increase `--per-class` for a
larger run.

To package every row in the cached MNIST dataset (70,000 images):

```bash
python webapp/tools/prepare_mnist_zip.py \
  data/mnist/cache/mnist_784_v1.npz webapp/workspace/mnist-full.zip --all
```

Import `webapp/workspace/mnist-full.zip` as **Images** to explore the full set.

### Try the app with 20 Newsgroups

Prepare the text corpus as an upload-ready CSV (the first run downloads the
public dataset):

```bash
python webapp/tools/prepare_news20.py
```

The output is `webapp/workspace/news20-text.csv`. Import it as **Text**, keeping
the `text` and `id` columns selected. `label` contains the stable numeric class
used for coloring, `category` contains the newsgroup name, and `split` marks
the original train/test partition. Headers, footers, quoted replies, and empty
documents are removed for cleaner text embeddings.

## Development

Start the API from the repository root after installing `webapp/requirements.txt`:

```bash
uvicorn webapp.backend.app.main:app --reload --port 8000
```

Start the frontend separately from `webapp/frontend/` with `npm install` and
`npm run dev`. The Vite server proxies `/api` requests to port 8000.

### Local server controls

The **Server** card in the sidebar shows uptime, the IMSTE package version,
and workspace counts. **Restart server** is available when using the normal
local launcher on a fixed loopback port. Active jobs, including paused jobs
still held in memory, block restart. Let them finish or choose **Stop** in the
progress controls. A reload-mode or externally hosted server must be restarted
through its launcher.


**Clear cache**, next to **Restart server**, removes unused cached inputs and
derived Explorer caches across datasets. By default it keeps saved embeddings
and the inputs those maps need. To permanently remove the saved embeddings as
well, select **Also delete all saved embeddings** before confirming. Source
datasets, model downloads and paused input jobs are kept. Finish or stop running
jobs before cleanup, and paused fits before deleting saved embeddings.


To tidy the dataset picker without deleting data, open **Manage saved items**
and choose **Hide listed datasets**. This only affects the current data type.
The same panel can show the hidden datasets again. Newly imported datasets
appear normally.


### Run quality measures

After a map is ready, the completion header reports **hierarchy agreement** (higher is better),
**false-neighbor rate** (lower is better), and **5-NN balanced accuracy** (higher is better).
Explorer scores up to 3,000 fixed points and shows the sample size and class column.
Class scores use the selected metadata color column, falling back to a categorical fit target
or a conventional label column. They do not feed back into the fit. Hover over a score to
see how it is calculated or why it is unavailable.

Hierarchy agreement compares the first merge in triples of source-defined groups; a
class can form two well-separated source groups. False neighbors are directed 2D
neighbor links whose original distance exceeds three times the source neighborhood
radius (both neighborhoods use up to 10 points, within the scored sample). 5-NN
measures class-balanced accuracy across five stratified folds on the fixed 2D map,
not the accuracy of embedding unseen points. Imported layouts without input features
can report 5-NN but cannot report the two source-space comparisons.

### Refit a viewport

Zoom or pan the **Global view**, then choose **Refit viewport** to fit IMSTE
on all items with visible labels. There is no
point-count cap. If only one item is visible, Explorer opens it on its own
without running IMSTE.
The refit uses the source map’s input features and fit parameters, not its
projected coordinates. The source map stays visible while the refit runs.
When the child is ready, its coordinates are similarity-aligned to the parent
(rotation, reflection, translation and uniform scale); matching item IDs move
to their new positions over a three-second eased transition. The new map opens
with live styling and its own neighborhoods. Zoom and refit again at any depth.
**Back one level** and **Back to global** animate back to the saved source map
and zoom. Reduced-motion preferences skip the animation. Finished
viewport refits are saved separately; their source maps are not changed.


### Tabular CSV

Choose **Tabular**, import a UTF-8 CSV, then select **Use numeric columns**.
Every row is one item. The selected ID column (default `id`) supplies row identifiers.
Prefix feature headers with `feature:` to select them explicitly, for example
`id,label,feature:PC 01,feature:PC 02`. Otherwise, fully numeric columns are used
as features except conventional labels/IDs and fields prefixed with `meta:`.
Feature values must be finite. Other columns are preserved as metadata for
colouring, not used in the fit. Normalization (standardize columns or unit-length
rows) and PCA are optional and off by default. If both are selected, normalization comes
first. The bar chart always shows the imported CSV values. Double-click
a neighbourhood tile to see a zero-centred bar chart of its signed numeric features
in **Selected item**. It shows the largest 12 by magnitude, with **Show all** available.

### Sampling later MST edges

Above ten trees, new fits keep every first-tree edge and use a fixed
budget of sampled later-tree edges per epoch. Change this under Advanced
Parameters. Saved maps keep their original coordinates and settings.


### Coarse layout and cluster colours

New fits use **one hierarchy level, MST landmark placement and local charts**,
5 MSTs, 2,000 epochs, two negatives per positive, learning rate 0.005 and
repulsion weight 0.15. Fading is off; eligible 2D feature fits use bounded
point false-neighbour repair. Open **Advanced Parameters** to adjust the landmark,
local chart and repair settings. Clear **Hierarchy levels** for Auto or set it
to 0 to skip coarsening. The older centroid repair is a different option and
remains off.

Explorer overrides these settings for new **image** runs: raw 28×28 grayscale
pixels without PCA, 2 MSTs, 2,000 epochs, one hierarchy level, PCA group placement,
learning rate 0.05, 5 negatives per positive and repulsion weight 0.5. The landmark
layout and point repair are disabled for this provisional image recipe. All other
modalities retain their existing base fit defaults. The optional OpenTSNE pass
is an Explorer feature and does not change the standalone Python estimator.
The three-MNIST benchmark does not yet show this recipe beating UMAP on every metric.

Existing maps keep their coordinates. Reusing an old map's fit settings
preserves the settings it was fit with; select **Reset defaults** to apply
the new recipe. The 1,000 km cutoff in the Nations notebook is a globe-specific
great-circle threshold, not a general Explorer default.

In the map's **Display** controls, choose **Color: cluster** on saved maps
that already have cluster assignments.
The cluster legend can still hide groups.

### Inspect viewport outliers

Switch the Neighborhood panel from **Neighbors** to **Outliers** and zoom or
pan the map to choose the region to analyze. Legend filters apply to the
candidate population as well. Explorer uses the same local outlier factor
(LOF) ranking as `notebooks/03_outlier_detection.ipynb`, on the existing 2D
coordinates. By default it ranks the top 24 candidates with 15 nearest
neighbors; both counts are adjustable. The actual number of neighbors is
bounded by the visible population. The original points retain their positions
and colors, with bold red rings identifying the listed candidates. The list
shows LOF and reciprocal-neighbor counts; double-click a candidate to inspect
its source item. A high rank identifies a candidate, not proof of an anomaly.
No refit or new saved map is created.

The **Back to global** / **Back one level** buttons return to the original
viewport. **Forward to refit** reopens the last visited saved child with the
same animated transition, without another fit; reopening the app also offers
the most recent completed direct child. Repeating **Refit viewport** with
the same selected points, source and fit settings reuses a completed map.

### Inspect neighborhood agreement

Choose **Agreement** in Inspect and select a map point. The comparison uses
the exact nearest neighbors of that point in the saved input features
(the fitted metric) and the current 2D map (Euclidean distance). It compares
the entire current map, or the saved subset for a viewport refit. With
`k=15`, the agreement score is the number of shared neighbors divided by
the effective k; the colors distinguish shared (green), map-only false
neighbors (red), and input-only missing neighbors (amber). Class legend
filters hide corresponding outlines but do not change the comparison
population. Click a preview to locate that point without changing the
anchor; double-click to inspect it. The feature requires saved input features.

### Open or create maps

**Open saved map** searches completed full-dataset maps across visible datasets by name,
dataset, date or point count. Opening a map does not prepare inputs or recompute
coordinates. Saved viewport refits remain accessible through forward/back navigation, not the full-map picker. It shows a compact current-dataset card and independent Display
controls.

**Create new map** guides you from a saved dataset or file/folder to a map.
The upload preview detects supported CSV, JSON, image ZIP, text archive or
document formats, shows a small preview and suggests ID, text and label roles.
Review ambiguous roles or override them in Column roles before importing.
Text and image folders can be selected or dropped; choose subfolder labels
where appropriate. Existing datasets show representative source previews.
Choose a feature representation (TF-IDF for text, pixels for images, numeric
columns for tables, NSPPK for graphs) or a saved feature cache. Create map
prepares features as needed and fits in one action, retaining progress,
pause/resume and cancellation. Advanced IMSTE settings are collapsed by
default; after a successful fit, the setup collapses automatically.
The Agreement and Outliers contact sheets adapt their tile counts to panel
width. Zoom in and out center on the selected instance without changing pan
behavior.

### Live fit preview

When creating a map, the Global view shows the current full-resolution
embedding at evenly spaced milestones, set by the Transitions slider (0–8 per
stage, default 4). For example, four milestones in 2,000 epochs show epochs
500, 1,000, 1,500, and 2,000; local refinement shows four real OpenTSNE states
near equally spaced iterations, including its exact result. Final resizing
interpolates the actual current and fitted viewport bounds in four steps
without changing coordinates. Absent stages or redundant motion are skipped.
Zero shows only the final refined map.
Subsequent checkpoints morph with the same three-second transition as saved
maps (or update directly when reduced motion is enabled). Optimization does
not wait for the browser. Remaining checkpoints replay in order after fitting;
a completed map then replaces the preview, including any local refinement
and resizing. An identical screen layout does not animate again. Transient
frames are bounded in memory and expire after completion; huge maps or older
checkpoints may be skipped to respect this bound.
Previews are temporary and never become saved runs. Neighborhood inspection
becomes available when the map finishes.

### Label & agreement colors

On a completed map with original input features and a label column, choose
**Color: label & agreement**. It uses the selected metadata label (or the
configured/conventional label) and the same cached local-neighborhood agreement
as continuous Agreement coloring. At 100% agreement the original label palette
color is unchanged; at 0% the label color is gray at its original HSL
lightness. Saturation increases linearly with agreement while hue and lightness
are preserved. Unavailable or not-yet-calculated scores retain the base
color rather than appearing falsely desaturated. The class legend, label
visibility filters, categorical color palette, and independent Size by
agreement control continue to work.
