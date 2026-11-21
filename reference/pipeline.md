# Pipeline

## Stages

1. **Catalog** — cache each channel's video listing from Holodex, filter for
   eligibility, and pick streams per month (`catalog.py`).
2. **Fetch** — download the stream audio with `yt-dlp` and cut the analysis
   section locally with `ffmpeg` (`fetch.py`).
3. **Window** — choose the 90-second speech window (`windows.py`).
4. **Separate** — when the clip contains competing sound, isolate the voice
   with a neural vocal separator (`isolate.py`).
5. **Measure** — extract features and apply quality checks (`acoustics.py`,
   `voice_source.py`, `quality.py`).
6. **Aggregate** — build series, similarity rankings, and the site data
   (`series_v2.py`, `similarity.py`, `site_data_v2.py`).

`densify.py` runs stages 2–5 in bulk to bring each month up to its target
number of clips.

## Commands

| Command | Does |
|---|---|
| `densify` | Fetch, window, separate, and measure new clips |
| `segment` | Measure a chosen stretch of one stream as a one-off |
| `build-v2` | Re-measure the corpus from local audio (`--features-only` reuses each clip's recorded audio choice) |
| `embed` | Compute speaker embeddings for voice similarity |
| `site-data-v2` | Write the site data (`docs/data.js`) |
| `reliability` | Report the measurement noise floor and flag disagreeing clips |
| `voice-validate` | Check how well the metrics and embeddings identify speakers |
| `bakeoff` | Compare pitch trackers and measure sensitivity to re-encoding |
| `analyse` | Career trends and era tests |
| `export` | Flat CSV tables of the corpus |
| `archive-manifest` | Write `data/measurements/archive_manifest.tsv`: every clip's stream and time range |
| `restore` | Recreate missing clips in `data/windows/` from the Drive archive or, with `--source youtube`, from YouTube |

## Raw audio and how to get it back

All audio is a copy of public streams. Nothing in it is unique, so any of it can
be deleted and fetched again, as long as the stream is still public.

- **Raw fetch**: `data/audio/<id>.wav` is minutes 15:00–30:00 of the stream.
  `densify --offload-remote` moves it to the Drive archive once its clip is
  measured. It is needed only to choose a new window.
- **Clip**: `data/windows/<clip>_raw90.wav` is the 90 seconds that were
  measured. Every record keeps the clip's offsets, so the same 90 seconds can
  be cut again: from the archived raw fetch (`restore`), or straight from
  YouTube (`restore --source youtube`). Both cut the full download locally, so
  the clip matches the original sample for sample. `yt-dlp --download-sections`
  starts seconds off and would give a different sample.
- **Stems and measurements**: `build-v2` rebuilds both from the clips.
- **Manifest**: `archive-manifest` lists every clip as stream id, the raw
  fetch range and the clip range, all in stream seconds, with a link. It is
  derived from the measurement files, so regenerate it after any run that
  changes them. It makes the clips easy to find again without the repository.

## Fetching from YouTube

Fetching is the least reliable stage.

- A "confirm you're not a bot" response affects the whole session, so a batch
  stops rather than skipping through the remaining videos.
- "Video unavailable" on a public video is a per-video check. The video is
  skipped and the month becomes a gap. The check is intermittent; the same
  request can fail and then succeed minutes later.
- Some `yt-dlp` player clients ignore `--cookies`. Using one makes requests
  unauthenticated while appearing configured.
- Cookies and a proof-of-origin token work together. The token request is
  forced, since `yt-dlp` otherwise rarely asks for one on an authenticated
  session.
- `yt-dlp` rewrites the cookie file it is given, so each call uses a temporary
  copy. Export cookies from a private browser window.
- Many early streams have been made private and cannot be recovered.

## Plots

Each plot run writes to a new timestamped directory and never overwrites an
earlier run.
