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

## Updating the corpus

1. `refresh-catalog` adds each channel's new streams to its cached listing.
   Holodex lists a channel newest first, so it reads pages until one holds a
   stream it already knows.
2. `scripts/update_corpus.py --archive <destination>` densifies every active
   talent from its latest measured month on, in the talent's language, then
   compresses each raw fetch to flac, copies it to the archive and deletes it
   locally. It logs each step to `data/logs/update-corpus.log`.
3. `build-v2 --new-only --talents <changed talents>` measures the new clips
   into the v2 corpus and keeps the existing v2 records, whose audio is
   archived away. A full `build-v2` would turn every clip without local audio
   into a legacy record.
4. `embed` adds embeddings for the new clips, then `site-data-v2` and
   `archive-manifest` regenerate the site data and the manifest.

## Commands

| Command | Does |
|---|---|
| `refresh-catalog` | Bring cached Holodex channel listings up to date |
| `densify` | Fetch, window, separate, and measure new clips (`--language`, `--since`) |
| `segment` | Measure a chosen stretch of one stream as a one-off |
| `build-v2` | Re-measure the corpus from local audio (`--features-only` reuses each clip's recorded audio choice; `--new-only` measures only clips the v2 corpus lacks) |
| `embed` | Compute speaker embeddings for voice similarity |
| `site-data-v2` | Write the site data (`docs/data.js`) |
| `reliability` | Report the measurement noise floor and flag disagreeing clips |
| `voice-validate` | Check how well the metrics and embeddings identify speakers |
| `bakeoff` | Compare pitch trackers and measure sensitivity to re-encoding |
| `analyse` | Career trends and era tests |
| `export` | Flat CSV tables of the corpus |
| `archive-manifest` | Write `data/measurements/archive_manifest.tsv`: every clip's stream and time range |
| `restore` | Recreate missing clips in `data/windows/` from the raw-audio archive (`--remote`) or, with `--source youtube`, from YouTube |

## Raw audio and how to get it back

All audio is a copy of public streams. Nothing in it is unique, so any of it can
be deleted and fetched again, as long as the stream is still public.

- **Raw fetch**: `data/audio/<id>.wav` is minutes 15:00–30:00 of the stream.
  `densify --offload-remote` moves it to the archive remote once its clip is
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
- Back-to-back requests are what provokes that check. Fetches run one at a
  time, and each starts a random 90 to 240 seconds after the previous one
  began (`densify --fetch-gap-s`). Voice separation takes about as long per
  clip, so the gap costs little.
- No player client is pinned. Each pinned client stopped yielding audio once
  YouTube's PO-token experiment reached it, and a pinned client without a token
  falls back to a muxed video several times the size of the audio.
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
- YouTube changes the player's challenge often, and a `yt-dlp` that is a few
  months old then sees only images ("Requested format is not available",
  "n challenge solving failed"). `yt-dlp[default]` is therefore a pip
  requirement, kept current in the venv, and shadows the older one the flake
  puts on `PATH`. Its challenge solver needs `deno`, which the flake provides.

## Plots

Each plot run writes to a new timestamped directory and never overwrites an
earlier run.
