# LLM Model Manager — Agent Notes

## Architecture
- **Modular app**: `src/backend/` (FastAPI) + `src/frontend/` (vanilla HTML/CSS/JS). No lint/typecheck config.
- **Test suite**: 139 tests across 9 test files — all passing. Run with `./dev.sh test` (no Docker).
- **Two-container deployment**: `llm-model-manager` (API/UI) + `llama-swap` (llama-server proxy).
- **State**: `/models/served/state.json` + `config.yaml`. **Cache**: `/models/.cache` (HF cache).
- **Frontend CSS**: compiled from `input.css` → `static/output.css` via Tailwind standalone CLI (no Node.js). Rebuild: `./tailwindcss-linux-x64 -i ./input.css -o ./static/output.css --minify`.
- **Source layout**:
  - `src/backend/app.py` — FastAPI setup, lifespan, route definitions
  - `src/backend/api.py` — all route handlers (quants, commits, models, rpc, revisions, setup, configs)
  - `src/backend/config.py` — constants, paths, QUANT_REGEX, MTP_HEAD_HINTS/is_mtp_head_file, LLAMA_SHORT_FLAGS
  - `src/backend/models.py` — Pydantic models (ModelSetup incl. mtp_head/mtp_head_repo/mtp_head_revision, RevisionDeleteReq, RpcModeReq)
  - `src/backend/state.py` — load_state, save_state (atomic write), iter_configs, format_bytes
  - `src/backend/cache.py` — scan_cache, in_use_revisions, prune_unreferenced_revisions/files
  - `src/backend/hf_hub.py` — resolve_sha, get_commits, pre_flight_size (incl. head)
  - `src/backend/sync.py` — sync_system (mmproj + MTP head symlinks, --model-draft), restart_llama_swap
  - `src/backend/download.py` — process_model (disk-based progress, stall watchdog, resume)
  - `src/backend/websocket.py` — ConnectionManager, manager singleton
  - `src/backend/tests/` — 106 pytest tests
  - `src/frontend/index.html` — SPA HTML (forms, layout, styling)
  - `src/frontend/js/*.js` — 9 modular JS files (state, utils, api, filter, localmodels, render, ws, form, app)
  - `src/frontend/tests/` — 33 pytest E2E tests (HTML structure, form, API, styling, layout)

## Running
```bash
export MODELS=/path/to/models HF_TOKEN=hf_...
# Default backend is CUDA
./up.sh
# Or pick a backend explicitly
LLAMA_BACKEND=vulkan ./up.sh
LLAMA_BACKEND=sycl ./up.sh
LLAMA_BACKEND=openvino ./up.sh
```

- `up.sh` uses `LLAMA_BACKEND` env var to pick the compose override: `cuda`, `vulkan`, `sycl`.
- Default compose file: `docker-compose.yml` + chosen override. llama-swap Dockerfile is set via `LLAMA_DOCKERFILE` env var (default: `Dockerfile.llama.cuda`).
- **Do not** run `docker compose up` directly — always use `up.sh` so the backend flag is applied consistently.
- **`up.sh` bugs**: SYCL override path is `compose.sycl.yml` (missing `docker-` prefix). `openvino` backend falls through to the error case — no case arm for it despite `docker-compose.openvino.yml` existing.
- **Tests**: `./dev.sh test` runs pytest locally (no Docker). 139 tests: 106 backend (config, models, state, cache, hf_hub, sync, websocket, api) + 33 frontend E2E (HTML structure, form elements, API routes, styling, layout, WebSocket).
- **Dev mode**: `./dev.sh dev` starts the container with selective source mounts via `docker-compose.dev.yml` (preserves compiled CSS, adds `--reload`). Backend path fixed: `COPY src/backend/ ./backend` (was overwriting `/app/`).

## Key paths & env
| Variable | Purpose |
|---|---|
| `MODELS` | Host volume mounted as `/models` inside containers |
| `HF_TOKEN` | HuggingFace token for gated models |
| `LOG_LEVEL` | Python log level (default: INFO) |
| `LLAMA_BACKEND` | GPU backend: `cuda`, `vulkan`, `sycl`, `openvino` |
| `LLAMA_DOCKERFILE` | llama-swap Dockerfile path (default: `Dockerfile.llama.cuda`) |
| `LLAMA_SWAP_CONTAINER` | llama-swap container name (default: `llama-swap`) |

## Gotchas
- **Download progress is computed from bytes-on-disk**, not stdout. huggingface_hub (≥1.x) no longer emits parseable `tqdm` byte counts, so `process_model` polls the repo's `blobs/` dir each second and reports **bytes fetched this session ÷ bytes still needed** (`expected_total = dl_total`, recorded at setup via `pre_flight_size`). A PTY (`pty.openpty()`) is still opened, but only drained in a thread to keep the child unblocked + capture errors.
- **`HfApi` must use `HF_TOKEN` (`hf_hub._api()`).** Hardcoding `token=None` was an
  availability bug, not just a gated-repo one: HF throttles unauthenticated traffic per-IP,
  and a throttled `model_info()` **hangs** rather than failing fast (measured: >60 s vs
  0.5 s authenticated on the same repo). These calls are synchronous inside `async` handlers
  on a single uvicorn worker, so one stalled call wedges the entire app — every endpoint
  times out until the container is restarted. Still worth moving to `asyncio.to_thread` +
  a timeout so a slow Hub can never wedge the event loop.
- **Download reliability**: `HF_HUB_DOWNLOAD_TIMEOUT=30` makes a dead-but-open LFS socket raise (then huggingface_hub resumes the file from its `.incomplete`); a 300 s **stall watchdog** in `process_model` aborts with status `error` if zero bytes flow, so a config never sticks at `downloading`. `hf_xet` (in requirements) accelerates Xet-backed repos transparently; LFS repos use the normal path. The old `HF_HUB_ENABLE_HF_TRANSFER` is deprecated/ignored.
- **`huggingface_hub` is unpinned on purpose — and don't plan on resume.** No tested version resumes a killed download in this environment, verified empirically with `unsloth/Qwen3.8-Flash-Next-GGUF` (an LFS repo, despite the CDN path saying `xet-bridge`): the CDN honors `Range` (206), but on resume the 1.12.0 client truncated a 2.3 GB `{etag}.incomplete` partial and restarted from 0 (hf's "server ignored Range" self-destruct), and 1.30.0 (PR #4228) is worse — random per-attempt `{uuid}.incomplete` names plus a `finally` that deletes the partial on clean failure. A killed download therefore re-fetches its in-flight shards; size stalls accordingly. `process_model` sweeps stale `.incomplete` files (untouched >10 min) in the repo's `blobs/` dir before each download so orphans from kills don't accumulate. If a specific hf release breaks the app, pin the working version in requirements.txt.
- **A sharded quant must be complete before sync links it.** `sync_system` marks a config `missing` if the snapshot has any but all of shards `1..N` (declared in the `-NNNNN-of-MMMMM` names) — llama-server loads the whole series from shard 1, so a partial set would serve a truncated model. Likewise `setup_model` re-triggers a download when the prior status is `missing` **or** `error` (redeploying a failed config used to silently write `ready` and serve whatever partial shards were on disk).
- **`save_state` is atomic** (temp file + `os.replace`). Required because the 1 Hz progress writer and the 1 Hz WebSocket broadcaster's reader race — a non-atomic rewrite caused torn reads → empty config list → UI flicker.
- **File-glob precision**: download patterns anchor the tag to a separator (`*mmproj*[-._]F16.gguf`) so `F16` doesn't also pull `BF16`. `pre_flight_size`/`sync` already use `QUANT_REGEX` (which requires a `[-._]` prefix), so keep download globs consistent or sizes won't match.
- **Revision pinning**: state stores resolved commit SHAs, not branches. Upstream `main` advances don't break pinned models. After a download completes, `refs/main` is updated to point to the downloaded SHA so `scan_cache_dir` can find it.
- **Auto-prune**: on startup and after config deletion, unreferenced cache revisions are deleted automatically. `prune_unreferenced_files` also removes orphan GGUF variants (unused quant/mmproj) inside still-referenced revisions; MTP heads are protected by `is_mtp_head_file` (name hint + <4 GB size cap).
- **RPC mode**: toggle via `/api/rpc_mode` — only models with matching `rpc` param are synced.
- **llama-swap restarts** happen asynchronously after every config change (in a background thread).
- **Quant regex** (`QUANT_REGEX`) drives file matching for GGUF variants and mmproj files. Changing it requires cache re-scan.
- **Tests mock module-level imports**: fixtures patch `backend.state`, `backend.cache`, `backend.sync`, `backend.config` attributes. API tests patch `backend.api.HfApi` (where it's imported in-function) and `backend.api.sync_system` (to avoid deep `os.path` mocking).
- **Sync tests** create mock cache objects matching `scan_cache_dir` return structure: `repos` → `repo_id`, `revisions` → `commit_hash`, `files` → `file_name`/`file_path`/`size_on_disk`.
- **Frontend tests** use httpx + BeautifulSoup (no browser required). A test server fixture starts an isolated backend with patched paths.

## RPC Mode

Toggle via `/api/rpc_mode` — only models with `"rpc": true` in their params are synced when RPC mode is active. Filtered view in the UI shows RPC or Local configs based on the toggle state.

## Performance gotchas (llama-server flags)

Two failure modes here are **silent** — the model loads, serves, and returns correct output while
running 15-45x slower than it should. Both are invisible to short-prompt smoke tests.

1. **`-fitc` without `-ngl`.** `-fitc`/`--fit-ctx` is a *minimum context floor*, not a context
   setting. With `-ngl` at its `auto` default, `--fit` honours the floor by evicting model layers
   to CPU. Measured: 3.7 tok/s vs 66 tok/s on Qwen3.8-27B. Always write `"ngl": 99` plus an
   explicit `"c"` into the params JSON; `--fit` then aborts loudly instead of degrading.
2. **Insufficient VRAM headroom.** Prompt processing needs a transient compute buffer beyond the
   weights + KV allocated at load. Below ~1.4 GB free on a 24 GB card the driver spills it to host
   RAM over PCIe and prompt processing collapses (1042 -> 23 tok/s, worsening with prompt length,
   GPU utilisation 0%). Never validate a config with a short prompt.

When changing any serving flag, benchmark with a >40k-token prompt and read `prompt eval time`
*and* `eval time` from the llama-swap logs — not just wall clock on a short request.

3. **`q5_0`/`q5_1` KV cache with `-fa on` collapses prompt processing.** Measured on
   Qwen3.8-27B: switching only `--cache-type-k/v` from `q8_0` to `q5_1` took prompt eval from
   ~1010 tok/s to **11 tok/s** (~100x), with 2.3 GB VRAM still free — so it is not a memory
   problem, it is a missing flash-attention kernel falling back to a slow path. `q8_0` and
   `q4_0` both keep full speed. Do not reach for q5 to free headroom; use `q4_0`.

### Qwen3.8-Flash-Next (UD-IQ3_XXS, 82 GB) on a 24 GB / 73 GB box

Was failing every load for days with `check_tensor_dims: tensor 'token_embd.weight' not
found` -> `upstream command exited prematurely`. Two independent causes, both fixed:

1. **`--load-mode dio` OOM-kills it.** dio reads weights into memory instead of mapping
   them, so all 82 GB must be resident against 73 GB of RAM — the kernel OOM-killer takes
   the process (bare `Killed` in the log, no llama.cpp error). **`--load-mode mmap`** makes
   pages evictable and it loads in ~33 s. The shard set is complete and byte-identical to
   upstream; shard 1 really is 10.9 MB (metadata shard), which looks like a truncated
   download but is not.
2. **MTP is impossible for this model on mainline llama.cpp.** Both head kinds fail:
   - `shared-*` heads borrow token_embd/output from the target. This build has **no**
     `borrow_shared_tensor` (grep the binary: 0 hits), so the borrow surfaces as
     `token_embd.weight not found`. Upstream docs call this error benign — on a build that
     *has* borrowing. Here it is fatal.
   - self-contained heads then fail on `output_hc_norm.weight not found`: mainline has no
     MTP graph for the `qwen4exp` arch, only the tensor names. The main model itself loads
     fine (the arch *is* supported — `qwen4exp` is in the binary), it is only the drafter.

   Needs `unslothai/llama.cpp` or ggml-org PR #28243. On the stock image serve it with
   `--spec-type ngram-mod` alone; `draft-mtp` with no loadable head just kills the server.

**Built `Dockerfile.llama.unsloth` (unslothai/llama.cpp PR #144) and tested it: MTP works but
does not pay here.** That build has `borrow_shared_tensor` (mainline: 0 hits), so the head loads
and speculation runs. Measured (`-c 16384`, q8_0 KV, `-np 1`, mmap, greedy, n-max 2):

| prompt | no spec | draft-mtp n=2 | acceptance |
|---|---|---|---|
| "count to 40" (predictable) | 17.3 | **20.9** (+21%) | 0.985, len 2.97 |
| novel prose | **15.3** | 13.6 (-11%) | 0.532, len 2.06 |

A win only on highly predictable output, a loss on ordinary text. Cause is VRAM, not the head:
only ~23 GB of the 82 GB model is resident, so the 2.8 GB draft displaces main-model layers to
CPU, and 53% acceptance on novel text does not repay that. Unsloth's own 1.3-1.7x figures are
single-stream on a B200 where the whole model is on-GPU. Keep the stock image for this model.

Two traps when testing it: the README's `-ngl 999` makes `--fit` abort on a card that cannot hold
the model (it then tries to allocate 50 GB and OOMs) — omit `-ngl` and let fit place layers. And a
`shared-` head cannot be measured standalone, so fit fills the GPU and the draft then OOMs at
load; use a self-contained head, which measures cleanly.

**Serve it with `--spec-type none`. Speculation of every kind is a net loss on this model
here**, the opposite of the 27B — measured at `-c 16384`, q8_0 KV, `-np 1`, mmap, greedy:

| spec-type | prose | copy-heavy | acceptance (copy) |
|---|---|---|---|
| **none** | 14.9 | **16.3** | — |
| `ngram-mod` n-match 12 | 15.0 | 9.6 (**-41%**) | 0.240, len 16.3 |
| `ngram-mod` n-match 24 | 15.9 | 10.5 (**-35%**) | 0.172, len 12.0 |
| `draft-mtp` n=2 (unsloth build) | 13.6 (-11%) | — | 0.532, len 2.06 |

Same cause each time, and it is the partial offload, not the drafter: only ~23 GB of the 82 GB
model is GPU-resident, so verifying a drafted batch means streaming weights from CPU RAM. A
16-64 token ngram draft at 17-24% acceptance costs far more than the hits repay. Do not carry
the 27B's `draft-mtp,ngram-mod` recipe over to this model — a config that is a 5x win there is
a 1.7x loss here. Context is the other throughput lever: the same model at `-c 65536` runs
14.7 tok/s vs 17.0 at `-c 16384`, because a smaller KV leaves room for more layers on the GPU.

**Tuning dead-end: do NOT hand-place PLE with `-ot`.** The 51B n-gram embedding is the `ple_*`
tensors plus `per_layer_token_embd`, and it occupies ~17.4 GB of the 22.9 GB llama.cpp puts on
the GPU (moving it off drops VRAM to 5.6 GB). The model card calls it "more amenable to
offloading than MoE", which suggests swapping it for expert layers. Measured, that is worse:

| placement | VRAM | prose | copy |
|---|---|---|---|
| **default (fit: PLE on GPU, `ffn_*_exps` -> host)** | 22954 MiB | **16.7** | **16.4** |
| PLE -> CPU, 18 layers of experts -> CUDA0 | 22684 MiB | 14.0 | 15.9 |
| PLE -> CPU, all experts -> CPU | 5558 MiB | 10.2 | 10.9 |

PLE is read every token and earns its VRAM; the experts are sparsely activated, so a resident
subset is rarely the one needed. The automatic fit is already right — leave it alone.

**Any `-ot` disables `--fit` entirely**, the same trap as an explicit `-ngl`:
`common_fit_params: ... model_params::tensor_buft_overrides already set by user, abort`. The
automatic expert offload then stops too, so llama.cpp tries to put all ~50 GB of experts on the
card and OOMs. If you use `-ot` at all you must specify the *complete* layout by hand.

**The "51B n-gram" in the model card is not a speculative-decoding table.** Qwen3.8-Flash-Next
is "125B with 6B activated, plus 51B n-gram embedding and 4B MTP" — an *architectural* embedding
indexed by short n-grams, a parameter-scaling axis that is part of every forward pass and a
large share of the 82 GB file. It is unrelated to `--spec-type ngram-*` (which builds a lookup
table from the running context) and to `-lcs/--lookup-cache-static` (a prebuilt speculative
table). No lookup-cache file ships in the repo; the only non-model artifact is
`imatrix_unsloth.gguf_file`, an importance matrix used when quantizing.

### Reasoning control: server flags vs per-request (measured)

`--reasoning on` and `--reasoning off` are **hard overrides** — a server started with either
ignores per-request `reasoning_effort` entirely. Only omitting the flag (default `auto`) leaves
the client in control. Measured on Qwen3.8-27B, "What is 17*23?", reasoning chars / completion
tokens:

| server | `reasoning_effort` omitted | `none` | `low` | `xhigh` |
|---|---|---|---|---|
| *(no flag)* | 139 / 52 | **0 / 4** | 85 / 57 | 114 / 63 |
| `--reasoning on` | thinks | **129 / 50** (ignored) | 110 / 62 | 116 / 47 |
| `--reasoning off` | 0 / 4 | 0 / 4 | **0 / 4** (ignored) | **0 / 4** (ignored) |

- `--reasoning-effort LEVEL` sets a *soft* default the request **can** override — unlike
  `--reasoning`. But `--reasoning-effort none` is a trap: requests that name a level work, while
  a request that **omits** the field returns **HTTP 500** from the template. Don't use it.
- With no flag, an omitting client gets the template default (`xhigh`) — the slowest mode.

**Request-level `chat_template_kwargs` is NOT deprecated; only the CLI flag is.** The binary
carries exactly one such string — `Setting 'enable_thinking' via --chat-template-kwargs is
deprecated` — and sending `chat_template_kwargs` in a **request** logs no warning. Measured with
no server flag: `{"enable_thinking":false}` -> 0/4 (works), `{"enable_thinking":true}` -> thinks,
`{"reasoning_effort":"low"}` -> 115/62, `{"reasoning_effort":"none"}` -> **HTTP 500**.

**Two clients, one server, no compromise.** Home Assistant (`skye-harris/hass_local_openai_llm`,
llama.cpp server type) sends `chat_template_kwargs {enable_thinking:false}` and gets instant
non-thinking replies (verified: 1.07 s end-to-end). opencode sends top-level `reasoning_effort`
per variant and gets full control. So the served config carries **no** `--reasoning` flag —
do not re-add one, it would silently disable opencode's reasoning variants.

Durability note: top-level `reasoning_effort` is the first-class API and the safe long-term
choice; `enable_thinking` is a template-variable idiom that could plausibly follow the CLI flag
into deprecation. That integration only exposes `reasoning_effort` for its *DeepSeek* server
type, so HA depends on the idiom for now. Failure signature: the voice assistant starts thinking.

### Measured: speculative decoding on Qwen3.8-27B (RTX 3090, 24 GB, ~39k-token prompt)

Generation tok/s. "prose" = write an explanation (nothing to copy); "copy" = reproduce a
function from the context with one rename (the agentic/code-editing case).

| spec-type | KV | ctx | prose | copy |
|---|---|---|---|---|
| `none` | q8_0 | 128k | 33.6 | — |
| `ngram-mod` only | q8_0 | 128k | 33.7 | 56.8 |
| `draft-mtp` only | q8_0 | 128k | 59.5 | — |
| **`draft-mtp,ngram-mod`** | **q8_0** | **128k** | **63.1** | **214.9** |
| `draft-dflash` only | q4_0 | 128k | 44.0 | 71.5 |
| `draft-dflash,ngram-mod` | q4_0 | 128k | 44.0 | 187.1 |

- The two drafters are **complementary**: MTP pays off on novel text, ngram-mod only when
  output repeats the context — but then it is the single biggest lever (33.7 -> 214.9).
- `--spec-draft-n-max 4` is the optimum for the MTP head. 3 ties it; **6 is a regression**
  (59.6 -> 51.1) because acceptance falls 0.64 -> 0.48 — the head drafts past its reliable
  depth and the wasted tokens cost more than the extra hits earn.
- **`--spec-ngram-mod-n-match 12` beats the default 24**: copy 166 -> 230 tok/s, warm prose
  89 -> 154, with no cold-prose regression. Plateaus at 8-12. Defaults are n-min 48 /
  n-max 64 / n-match 24; only n-match is worth changing.
- **q8_0 -> q4_0 KV costs ~5% on novel text and nothing else** (controlled A/B, same payload
  and 128k ctx, 2 runs per arm, acceptance byte-identical across repeats): prose 62.7 -> 59.5
  tok/s, entirely from MTP draft acceptance 0.673 -> 0.630 (mean draft len 3.69 -> 3.51) —
  the draft head reads the same lossier KV, so more drafts get rejected. Prompt eval is
  unchanged (~1085 tok/s both) and copy-heavy is unchanged with **byte-identical** acceptance
  (0.81871), because ngram-mod drafts are verbatim copies from context. Saves 2.0 GB
  (23778 -> 21730 MiB). Speed only — this says nothing about the output-quality cost of
  128k of q4_0 KV. Keep q8_0 while it fits; q4_0 is the fallback for headroom.
### DFlash2 on this box: works, roughly ties MTP, not worth the swap

`z-lab/Qwen3.8-27B-DFlash2-GGUF` loads and runs (`draft-dflash`, block_size 8, taps target
layers 5/19/33/47/61). Head-to-head at **identical 64k ctx / q8_0 KV**, both with ngram-mod:

| config | prose | copy | VRAM |
|---|---|---|---|
| **draft-mtp,ngram-mod n-max 4** | **61.4** | **213.0** | 20962 MiB |
| draft-dflash,ngram-mod n-max 5 | 59.9 | 198.7 | 21294 MiB |

MTP wins by ~2.5% (prose) / ~7% (copy) and uses less VRAM. Close, but no reason to switch.

Two traps that make DFlash2 look far worse than it is — **both bit the first measurement here**:

1. **`--spec-draft-n-max 7` (the model card's value) is past the peak. Use 5.** At 64k/q8_0:
   n=5 gives prose 60.6 / acceptance 0.595; n=7 gives 56.1 / 0.502. Same failure shape as the
   MTP head at n-max 6 — drafting past the reliable depth costs more than the extra hits earn.
2. **Don't benchmark it on q4_0 KV.** DFlash2's compute buffer needs ~770 MB more than MTP's,
   so 128k/q8_0 OOMs and it is tempting to drop KV precision to fit. That stacks the KV
   acceptance penalty on top, and the result is not a measurement of DFlash2.

**Why the advertised 1.96x-3.43x doesn't materialize here.** Those come from A100/H200 running
SGLang/vLLM at BF16, or an RTX PRO 6000 Blackwell (37.8 GB peak) at f16 KV and 256k ctx — the
gain also scales with context depth (1.59x -> 3.55x). On consumer Ampere against a **Q4_K_M**
target the drafter is the problem: it is BF16-trained and conditions on target hidden states
that shift under Q4 weight quantization, breaking drafter-verifier alignment. An independent
RTX 3090 test on Qwen3.6-35B-A3B-Q4 measured DFlash at **-44.6% vs baseline** (100% acceptance,
still slower). Our milder result reflects a matched target/draft pair. Revisit on a bigger card
where f16 KV and deep context are affordable.

**Reasoning effort is the biggest latency lever on Qwen3.8**, not any serving flag. Its chat
template defaults to `xhigh` (`reasoning_effort|default('xhigh')`) — the *maximum* level — so any
request omitting the field opts into the slowest mode. On a 22k agentic prompt that burned a
4000-token cap entirely on thinking and returned no answer (65 s); `medium` answers in 17 s,
`enable_thinking: false` in 13 s. Supported values are exactly `xhigh`/`medium`/`low` (`high` is
silently promoted to `xhigh`); anything else raises from the template as HTTP 500. Set it per request via the OpenAI-standard
`reasoning_effort` field — verified working through llama-swap for `xhigh`/`medium`/`low`/`none`
(`none` disables thinking entirely). Two traps: `reasoning_budget` and `thinking:{type:disabled}`
as request fields are **silently ignored** (200 OK, still thinks), and `minimal` is HTTP 500. The
served configs leave reasoning unset deliberately so clients choose; do not pin a server-side
default without asking.

Two knobs worth knowing beyond the gotchas:

- `-cram` (`--cache-ram`, default 8192 MiB) keeps evicted slot KV in host RAM. Returning to an
  earlier long prompt then costs ~1 s instead of a full re-process (43 s for 45k tokens). One
  262k conversation is ~7.2 GB, so the default holds only one — raise it for agentic use.
- `-ub` cannot be raised at max context: the compute buffer competes with KV for the same
  headroom. `-ub 2048` OOMs at load, `-ub 1024` buys +3 % PP for a headroom violation.

See README "Performance Tuning" for the measured tables, the tuning dead-ends list, and the two
Qwen3.8-27B reference configs (vision / no-vision).

## Draft heads (MTP / EAGLE3 / DFlash2 / DSpark)

Speculative decoding via llama.cpp's `--spec-type draft-*`. Three distribution patterns, all managed:

1. **Grafted** (head baked into the quant, e.g. `unsloth/Qwen3.6-27B-MTP-GGUF`): the deploy form detects an `mtp` token in the repo name and auto-injects `spec-type: draft-mtp` + `spec-draft-n-max` into the params JSON. Delete them there to disable.
2. **Separate head, same repo** (e.g. gemma-4's `mtp-gemma-4-31B-it.gguf`): `/api/quants` returns a `heads` list (detected by `is_mtp_head_file`, excluded from quants). The form shows a draft-head dropdown (mmproj-style). On deploy, `mtp_head` (rfilename) is stored in state; `download.py` fetches it, `sync.py` symlinks it to `{name}-mtp-head.gguf` and passes `--model-draft` (+ `--spec-type draft-mtp` if not already in params, skipping any `model-draft`/`md` in params).
3. **Separate head, different repo** (e.g. `z-lab/Qwen3.8-27B-DFlash2-GGUF`): managed. The form has a "Head repo" box — enter a repo, hit Load, and its heads populate the same dropdown. State gains `mtp_head_repo` + `mtp_head_revision` (pinned to a SHA of its own, so an upstream push can't swap the head under a pinned config). `download.py` fetches it with a second `snapshot_download`, `sync.py` resolves it against that repo's snapshot, and the served symlink/`--model-draft` are identical to case 2. Empty `mtp_head_repo` means "same repo as the quant", which is what every pre-existing config in state.json means.

**Both prune passes must know about the head repo.** A cross-repo head repo holds *only* the head, so it is referenced by nothing else in state: `in_use_revisions()` must include `(mtp_head_repo, mtp_head_revision)`, and the second-pass orphan **repo-dir** sweep in `prune_unreferenced_revisions()` must include `mtp_head_repo` in `expected_dirs`. Missing either one deletes the head seconds after it downloads, leaving a dangling served symlink and `failed to load model ... (No such file or directory)` at serve time. Both are covered by tests in `test_cache.py`.

`is_mtp_head_file` must match every head family (`MTP_HEAD_HINTS` includes `dflash`/`dspark`/`eagle`). An unmatched head is a double failure: it leaks into the **quant** list in `/api/quants`, and — because heads are commonly named `...-DFlash2-Q4_K_M.gguf` — `prune_unreferenced_files` classifies it as a stale quant variant and deletes it.

Notes: the grafted heuristic keys on an `mtp` token in the **repo name**, which misses repos that graft the head in without saying so — `unsloth/Qwen3.8-27B-GGUF` ships `blk.64.nextn.*` inside the main quant yet also publishes a separate `MTP/mtp-*.gguf`. Detect with `head -c 120M model.gguf | strings -n 5 | grep -c nextn`.

**The grafted head in `unsloth/Qwen3.8-27B-GGUF` DOES work without `--model-draft`.** Passing
`--spec-type draft-mtp` alone makes llama.cpp build the drafter from the tensors already inside
the main quant — the log says so explicitly and speculation runs:

```
I common_speculative_init_result: creating MTP draft context against the target model '<main>.gguf'
I slot print_timing: draft acceptance = 0.95000 ( 57 accepted / 60 generated), mean len = 2.90
```

So selecting the repo's separate `MTP/mtp-*.gguf` head spends ~1.3 GB of VRAM on a second copy
of something the quant already carries. The `model has unused tensor blk.64.nextn.* -- ignoring`
warning appears when a **separate** head is supplied (the grafted copy is then genuinely unused)
— it is not evidence that the grafted path is broken.

Verify which path you are on from the log, never by inference: `creating MTP draft context
against the target model` = grafted; `loading draft model '<path>'` = separate file. A
`draft acceptance` line proves speculation is live either way.

**Grafted beats the separate head — measured** (39k prompt, prose, `-c 131072`, q8_0 KV):

| 27B config | tok/s | acceptance | VRAM |
|---|---|---|---|
| **grafted, `--spec-draft-n-max 4`** | **56.7** | 0.593 | **23002 MiB** |
| separate 1.3 GB head, n-max 4 | 51.7 | 0.515 | 23778 MiB |
| grafted, n-max 2 | 54.1 | 0.742 | 22702 MiB |

10% faster *and* 776 MB cheaper. The served config therefore sets no `mtp_head`. Community
guides recommend `n-max 2` for 24 GB cards; measured here n-max 4 wins on the grafted path
(higher acceptance at n=2 does not repay the shorter drafts). Sweep it if the quant changes.

**ngram-mod flag tuning is essentially unexplored upstream.** Every guide and discussion found
quotes `n-match 24 / n-min 48 / n-max 64` — the defaults — so there is no external corroboration
either way. Locally, `--spec-ngram-mod-n-match 12` measured +38% on copy-heavy work with no
cold-prompt regression (see the table below). Treat that as a local result, not consensus. One
guide reports ngram-mod at 0.97x on cold prompts and calls it a net loss, which matches the
"no gain on novel text" seen here — it earns its keep only when output repeats the context.
Also reported upstream: ngram-mod combined with `-sm tensor` silently hangs the GPUs
(irrelevant single-GPU, relevant if RPC/multi-GPU is ever enabled). `mtp_head` only forces a re-download when it's a *new non-empty* head (removing one just drops `--model-draft` on the next sync). The grafted heuristic only gates auto-injection of flags; the head dropdown is driven by real file detection.

## Frontend Module Structure
The inline JS (~700 lines) has been modularized into 9 files loaded via `<script>` tags:
- `state.js` — Shared application state (configs, models, expanded sets, RPC mode)
- `utils.js` — DOM helpers, debounce, JSON validation, status display
- `api.js` — API communication (rpcMode, fetchQuants, fetchCommits, setupConfig, deleteConfig, deleteRevision)
- `filter.js` — Client-side search/filter for configs and storage
- `localmodels.js` — Local models / disk storage data fetching
- `render.js` — UI rendering (config cards incl. served symlink paths, storage cards, progress bars, quant badges)
- `ws.js` — WebSocket connection with auto-reconnect
- `form.js` — Form handling, JSON validation, mmproj + MTP draft-head wiring (grafted auto-inject / head dropdown)
- `app.js` — Main entry point, wires all modules, exposes functions for inline HTML handlers

## llama-swap backends
- `Dockerfile.llama.cuda` — NVIDIA CUDA (default)
- `Dockerfile.llama.vulkan` — Vulkan
- `Dockerfile.llama.sycl` — Intel SYCL
- `Dockerfile.llama.openvino` — OpenVINO

Each backend has a matching `docker-compose.<backend>.yml` override for GPU device reservations.
