# DeepDoc Remote Parsing (Xinference GPU Offload)

## 1. Background

xagent's KB/RAG document parsing uses DeepDoc via the external `deepdoc-lib==0.2.4`
package. The PDF pipeline (OCR detection/recognition, layout analysis, table
structure recognition) runs entirely as local ONNX inference and is the dominant
cost on CPU-only deployments — large documents take minutes.

Two facts shape this design:

- `deepdoc-lib` (0.2.2 through 0.2.4) has **no usable remote inference path**. The
  `TENSORRT_DLA_SVR` hook in `vision/layout_recognizer.py` imports
  `deepdoc.vision.dla_cli`, a module that does not ship in the package.
- Xinference now serves the whole pipeline. [xorbitsai/inference#5299][pr]
  added `task="parse"` to the DeepDoc OCR model, which runs
  `PdfParser.parse_into_bboxes()` server-side over an entire PDF and returns
  ordered document elements. That is the same function xagent calls locally, so
  remote and local results are the same kind of object rather than two things
  that have to be reconciled.

[pr]: https://github.com/xorbitsai/inference/pull/5299

## 2. Goals

- Users run DeepDoc PDF parsing on their own GPU machine through Xinference.
- xagent opts in purely through environment variables. Once configured, PDF
  parsing is routed to the remote service, one upload of the whole document per
  attempt. Within one call, waiting out a busy service and trying again happens
  in one place only: `extract_document` — the entry point of `read_file` and of
  `extract_text_from_document` (in the SaaS build, reading a file shared in
  Teams) — does it, and only with the local models off, when the service was
  just out of concurrency slots, gave a usable `Retry-After`, and the wait
  budget leaves enough for another attempt (see
  [the local-models switch](#the-local-models-switch)). A background knowledge
  base import may instead re-run the whole job later under its own retry
  policy, when the failure was one another attempt could fix.
- On remote failure, parsing automatically falls back to local inference, so an
  outage of the remote service costs a warning rather than the ingest. That is
  not a promise that the local pass succeeds: a file local parsing cannot read
  fails there too. With the local models switched off (see
  [the local-models switch](#the-local-models-switch)), the parse fails with
  the reason instead.
- Zero user-facing change: no new `ParseMethod`, no frontend change. Existing
  knowledge bases already set to `deepdoc` get the speedup for free.

## 3. Non-goals

- **Non-PDF formats.** `task="parse"` renders and merges a PDF; it consumes
  nothing else. `.docx`, `.xlsx`, `.xls`, `.csv`, `.md`, `.txt`, `.json` and
  `.html` are parsed locally whether or not a remote server is configured. Those
  paths are cheap CPU parsing, not ONNX inference, so there is little to gain —
  and attempting them remotely would only buy a failed round trip before the
  same local parse ran anyway.
- Per-KB or per-request remote configuration. The settings are process-wide
  environment variables, read when used, so containers may differ (see
  [the local-models switch](#the-local-models-switch)), but there is no
  per-knowledge-base or per-call override.
- Asynchronous job submission with progress polling (this is a single
  synchronous call).
- Any change to `deepdoc-lib` itself.

## 4. Flow

### 4.1 Routing and fallback

**Parsing a file.** `DeepDocParser` parses one file this way whoever asked for
it. The entry is a parse request. The graph ends in two places: a `ParseResult`
returned to the caller and a `DeepDocRemoteUnavailableError` raised to it. How
local parsing itself fails is not drawn, so a PDF that defeats local parsing
too ends outside this graph, as does a file the Office format check rejects
before dispatch.

```mermaid
flowchart TD
    A[parse request] --> B[Parser registry selects deepdoc]
    B --> G{ext == .pdf?}
    G -- no --> U[Existing per-format local parse<br/>docx/xlsx/xls/csv/md/txt/json/html]
    G -- yes --> C{XAGENT_DEEPDOC_XINFERENCE_URL<br/>set and valid?}
    C -- no --> N{XAGENT_DEEPDOC_LOCAL_PDF_ENABLED?}
    N -- "true (default)" --> L[Local parse_into_bboxes<br/>OCR/Layout/TSR ONNX on CPU]
    N -- "false" --> X[DeepDocRemoteUnavailableError<br/>raised to the caller]
    C -- yes --> R["POST /token when a username and password are set,<br/>then POST /v1/images/ocr<br/>kwargs={'task':'parse'}"]
    R --> S{"Request succeeded and its elements<br/>translated into a ParseResult?"}
    S -- yes --> O[ParseResult returned to the caller]
    S -- "no: the request failed (DeepDocRemoteError), or translating<br/>the 200's elements raised" --> F{XAGENT_DEEPDOC_LOCAL_PDF_ENABLED?}
    F -- "true (default)" --> W[warning log<br/>progress notice if the caller gave a callback] --> L
    F -- "false" --> X
    L --> O
    U --> O
```

The upload and the translation of its answer run inside one `try`, so either
failure takes the same branch: with the local models on, a warning and then
local parsing; with them off, a `DeepDocRemoteUnavailableError`. The reason
differs by where the failure came from — the client's own for a failed request,
the unusable-response reason for a translation that raised.

**Reading a PDF.** With the local models off, `extract_document` — the entry
point of `read_file` and of `extract_text_from_document` — parses the PDF
through the graph above and, when that fails or returns no text, answers from
the PDF's own text layer instead. Each remote parse it makes has three
outcomes: a `ParseResult`, an exception with a `DeepDocRemoteUnavailableError`
in its cause chain, and any other exception, which is raised to the caller
without the text layer being read at all.

```mermaid
flowchart TD
    A[extract_document reads a PDF<br/>with the local models off] --> B[First remote parse<br/>the DeepDocParser flow above]
    B -- "ParseResult" --> M{Any text in the result?}
    B -- "a DeepDocRemoteUnavailableError<br/>in the cause chain" --> Q{"Capacity 429 with a usable Retry-After,<br/>and 30 s of the budget left after the wait?"}
    B -- "any other exception" --> T[Raised to the caller<br/>the text layer is never read]
    M -- yes --> O[Recognition result returned<br/>complete]
    M -- no --> Y["Answer from the PDF's own text layer<br/>REASON_NO_TEXT after a textless success,<br/>the failure's own reason otherwise"]
    Q -- "no: not a capacity refusal, no usable Retry-After,<br/>or too little left" --> Y
    Q -- yes --> E[Wait Retry-After] --> Z{"30 s of the budget still left<br/>after the wake?"}
    Z -- no --> Y
    Z -- yes --> V["Second remote parse<br/>the same flow, the read and write<br/>timeout being what the wake left"]
    V -- "ParseResult" --> M
    V -- "a DeepDocRemoteUnavailableError<br/>in the cause chain" --> Y
    V -- "any other exception" --> T
    Y --> D{Text layer readable?}
    D -- "yes: pages carry text" --> P[Return the text layer with a note<br/>complete = false]
    D -- "no: reading it failed, no pages, or no readable text" --> X[Read error raised<br/>with the reason]
```

What the caller does with those outcomes is its own business. Knowledge base
import chunks the `ParseResult`, embeds the chunks and stores them in LanceDB;
on `DeepDocRemoteUnavailableError` its synchronous entries report the failure,
and a background import waits and runs the job again when the error says the
next attempt may succeed: a busy or unreachable service, a read that timed out,
an unusable response, or any 5xx other than a 502 marked final. Only a 502 is
read for that mark — it says the service's own parser gave up on the document
when it carries `pdf_parse_failed`, and `x-should-retry: false` alone marks it
final whatever the body says — and such a failure is reported at once instead. A
503 carrying that same header says nothing about the document, so it is still
retried. `extract_document` uses the parser's result as it is while the local
models are on: it joins the recognized text, each table's HTML and each figure's
real caption into one string, and an empty join is an error rather than an empty
document, except that a `.docx` gets one more try through python-docx first. The
text layer in the second graph is the local-models-off path only.

### 4.2 Sequence (remote success path)

```mermaid
sequenceDiagram
    participant W as Celery kb worker
    participant DP as DeepDocParser (xagent)
    participant RC as deepdoc_remote client
    participant XI as Xinference (GPU host)
    W->>DP: parse(file.pdf, progress_callback)
    DP->>RC: parse_document_remote(file, ext=".pdf")
    opt username/password configured
        RC->>XI: POST /token {username, password}
        XI-->>RC: {"access_token": "<JWT>"}
    end
    RC->>XI: POST /v1/images/ocr (model, image=@pdf, kwargs)
    Note over XI: DeepDocModel._process_parse<br/>parse_into_bboxes(zoomin) on GPU
    XI-->>RC: 200 {"task":"parse","elements":[...]}
    RC->>RC: base64 -> PNG saved under<br/>artifacts/providers/deepdoc/{doc_id}/images/
    RC-->>DP: elements (image replaced by local path)
    DP->>DP: _translate_remote_elements -> ParseResult
    DP-->>W: ParseResult
    Note over DP,RC: a failed request (DeepDocRemoteError), or any exception from<br/>translating the 200's elements -> warning -> local fallback. With the local<br/>models off: DeepDocRemoteUnavailableError, which carries the unusable-response<br/>reason when the translation is what raised.
```

## 5. Configuration (xagent side)

| Environment variable | Required | Default | Notes |
|---|---|---|---|
| `XAGENT_DEEPDOC_XINFERENCE_URL` | yes, to enable remote | unset (= local mode) | Xinference base URL, e.g. `http://gpu-host:9997`. Must be a bare origin (a path is fine): a query string, a fragment, or embedded `user:password@` credentials are all rejected, and a rejected value logs a warning and is ignored — the parse behaves as if the variable were unset (local with the local models on, a failure with them off). Pasting a console URL therefore silently gets you local parsing — check the log if remote appears not to engage. Trailing slashes are stripped. |
| `XAGENT_DEEPDOC_XINFERENCE_MODEL_UID` | no | `DeepDoc` | The `model` form field; must name a launched DeepDoc model. |
| `XAGENT_DEEPDOC_XINFERENCE_API_KEY` | no | falls back to bare `XINFERENCE_API_KEY`, then no auth header | Sent directly as the bearer token. |
| `XAGENT_DEEPDOC_XINFERENCE_USERNAME` / `_PASSWORD` | no | unset | Exchanged for a JWT at `POST /token`. Takes precedence over the API key when the username is set and the password is not blank. The password itself is sent unstripped, since whitespace can be significant in a secret, but a whitespace-only value is treated as unset so it cannot shadow a working API key. |
| `XAGENT_DEEPDOC_XINFERENCE_TIMEOUT_SECONDS` | no | `1800` | Read and write timeout for one whole-document parse, matching the `timeout=1800` precedent in deepdoc-lib's own MinerU API client. Connect and pool stay pinned at 10 s and the token exchange at 30 s, so an unreachable host fails fast instead of hanging for the parse budget. |
| `XAGENT_DEEPDOC_LOCAL_PDF_ENABLED` | no | `true` | Whether DeepDoc may parse a PDF with the local models. See below. |
| `XAGENT_READ_FILE_PDF_REMOTE_WAIT_SECONDS` | no | `90` | `extract_document` only (`read_file` and `extract_text_from_document`, such as reading a file shared in Teams), and only with the local models off: read and write budget shared by its remote parses. One parse uses it; a refusal for want of concurrency slots earns one more attempt when the service gave a usable `Retry-After` and at least 30 s of the budget would be left for it, measured before the wait and again when it ends. That attempt gets what is left of the budget as its HTTP read and write timeout — that bounds each wait for data, not the transfer as a whole, so a transfer that keeps data moving can outlast it. The budget covers those attempts and the wait between them; the token exchange (30 s), connecting and waiting for a pool slot have their own budgets, but whatever time the first attempt spent on them comes out of what the retry has left. The whole call can therefore take longer than the budget. |
| `XAGENT_READ_FILE_PDF_TEXT_MAX_PAGES` | no | `500` | `extract_document` only (`read_file` and `extract_text_from_document`), and only with the local models off: how many pages of a PDF's embedded text layer it reads. |
| `XAGENT_READ_FILE_PDF_TEXT_TIMEOUT_SECONDS` | no | `10` | `extract_document` only (`read_file` and `extract_text_from_document`), and only with the local models off: how long reading the embedded text layer may take. |

Authentication is whichever of the two the cluster uses: a username/password
pair mints a short-lived JWT, an API key is sent as-is, and a cluster started
without authentication needs neither. A failed token exchange is a remote
failure like any other — it falls back locally (or fails, with the local models
off) — and it happens before the upload, so a rejected credential never costs a
PDF's worth of bandwidth. A 401 or 403 there says the deployment's credentials
were rejected; any other status (a wrong endpoint path, a proxy, a broken
gateway) is reported as the service being unable to authenticate this
deployment, since the document has not been sent yet.

### The local-models switch

`XAGENT_DEEPDOC_LOCAL_PDF_ENABLED` (default `true`) says whether DeepDoc may
parse a PDF with the local models. The parser itself reads it, so one switch
covers every caller: `read_file`, other tools that read uploaded files, and
knowledge base import, including callers added later. It is read per process,
so a deployment can set it per container.

Which callers run in the same process matters, because one value covers all of
them. In a deployment with a web process and Celery workers, the web process
runs:

| Caller | With the switch off in that process |
|---|---|
| `read_file`, and anything else reading a document through `extract_text_from_document` (in the SaaS build, the tool that reads files from Teams) | answers from the PDF's text layer as soon as the remote service turns out unavailable or is not configured, after at most one wait for a capacity 429 (see below); its remote parses share the wait budget below |
| the "create a knowledge base from a file" tool (`create_knowledge_base_from_file`), which ingests in a thread of the web process | the ingest fails with the reason: a busy service, a timeout or a document over the per-request page limit fails that file. A document the failing step had already registered stays in the collection as an empty document, and the tool says so |
| the synchronous `POST /api/kb/ingest` fallback, used when no background worker is available | that upload is rolled back and the request returns a 503 carrying the reason, with `Retry-After` only when another attempt could succeed |
| `POST /api/kb/ingest-cloud` | that file's ingest is rolled back; the response is still a 200, and that file's result is `partial` (the document was registered before parsing) with the reason and `retryable` |

The Celery worker keeps its own copy of the setting: left at the default `true`,
background knowledge base ingests there still fall back to local parsing. There
is no switch that applies to `read_file` alone.

With it off, a PDF is parsed by the remote service and nothing else. When the
service fails, or when no remote URL is configured at all, the parse raises
`DeepDocRemoteUnavailableError` carrying the reason, and no local parser is
instantiated. What a read through `extract_document` does with that differs:

- Reads through `extract_document` — `read_file`, and anything else reading a
  document through `extract_text_from_document` — answer from the PDF's own text
  layer instead, using `XAGENT_READ_FILE_PDF_REMOTE_WAIT_SECONDS` (default 90)
  as the read and write budget shared by their remote parses. One parse uses it;
  a refusal that only says the service is out of concurrency slots earns one
  more attempt, which waits as long as the service's `Retry-After` asks and then
  gets what is left of the budget as its HTTP read and write timeout — that
  bounds each wait for data, not the transfer as a whole, so a document that
  keeps moving can outlast it. Both conditions have to hold for it: a usable
  `Retry-After`, and at least 30 s of the budget left for the attempt —
  measured before the wait and again when it ends, so a thread that woke late
  does not start an attempt too short to be worth making. That is not a total
  deadline: the token exchange, connecting and waiting for a pool slot add to
  it. The text
  layer is the embedded text, no OCR: at most
  `XAGENT_READ_FILE_PDF_TEXT_MAX_PAGES` pages (default 500), read within
  `XAGENT_READ_FILE_PDF_TEXT_TIMEOUT_SECONDS` seconds (default 10). The text
  handed to the model says why full recognition was unavailable, which pages
  have no readable text (scanned pages, typically), and which pages were not
  read at all; when the PDF is over the published page limit it also reminds
  the model to report that limit and the page count if asked why processing was
  incomplete.
  The reason itself is the client's own wording: a cause the service names —
  with a reason code in the error's `code`, or with one of its own fixed
  sentences on `invalid_ocr_document` — becomes a sentence naming it (too many
  pages, pixel budget, unreadable, no pages, password, damaged page structure),
  and a 400 whose cause the client could not name — an unknown code, an unknown
  gateway sentence, or a body it cannot read — becomes that same generic refusal
  plus the page count read from the text layer, with the published limit added
  when the PDF is over it. The count outlives the reason that prompted it: any
  failure on a PDF over the published 200-page limit — a generic 400, a 5xx such
  as a 503, a textless success — carries the measured count and the 200-page
  published reference beside the reason, each number stated once, while a refusal
  whose wording already gives the limit carries the measured count alone. The
  limit is the number the service publishes, not this endpoint's cap: a
  self-hosted operator sets the real one and may raise or lower it, and the
  client never asks for it. The count is therefore background, not a diagnosis —
  a PDF inside the limit may have been refused for anything at all, and one over
  it need not have been refused for that — and only an explicit page-count
  refusal with no readable text adds the advice to shrink the file and not retry
  (see below).
  The service's original message is never passed on.
  A 5xx is normally retryable, and the other 5xx stay that way. A 502 is the one
  exception: `pdf_parse_failed` is the service's own parser giving up on this
  PDF, which makes the answer final and names the parser's failure in the note,
  while `x-should-retry: false` on its own makes it final and leaves the note
  with the status's own wording. Either way the read answers from the text
  layer, and only that wording changes: `read_file` never uploads a 5xx twice,
  because only a capacity 429 earns a second attempt.
  When no page of the text layer carries readable text, the read fails with the
  same reason and count instead of answering. That error adds the advice to ask
  for a smaller PDF — and that retrying the same file will not bypass the page
  limit — only when the service itself refused this document on its page count:
  a `pdf_too_many_pages` code, or the gateway's own `too_many_ocr_pages`. That
  is the one reason that says a smaller document is what the service wants, and
  the advice stays there however the count compares with the published limit.
  Any other failure gets no such advice: the count stays context beside the
  reason that actually failed, so an outage on a long PDF does not read as a
  refusal on its size.
- Every other caller, knowledge base import included, **fails** with that
  reason: no local pass and no text-layer fallback. The parser logs the reason
  on the way out.

The default is `true`, so open-source behaviour is unchanged: remote first, then
local. Note that a malformed URL degrades to local mode with a warning rather
than failing every parse — with this switch off, "local mode" means the parse
fails.

## 6. Server API contract

```
POST {base_url}/v1/images/ocr
Authorization: Bearer <JWT or API key>   # omitted when unauthenticated

Request (multipart/form-data):
  model   str     required            launched DeepDoc model UID
  image   binary  required            the PDF itself, part typed application/pdf
  kwargs  str     required            JSON object, see below

kwargs fields:
  task         str  required          must be "parse"
  zoomin       int  default 3         render scale, capped at 6
  image_scope  str  default table_figure    table_figure | all | none

Response 200 application/json:
{
  "task": "parse",
  "elements": [
    {
      "type": "title",                 // text | title | table | figure
      "text": "Sample Document",       // complete HTML for tables
      "image_base64": "…",             // OMITTED when the element has no crop
      "metadata": {"x0": 70.666, "x1": 256.333, "top": 77.333, "bottom": 96.333,
                   "page_number": 1, "layout_type": "title",
                   "layoutno": "title-0", "col_id": 0,
                   "positions": [[1, 70.7, 256.3, 77.3, 96.3]]}
    }
  ]
}

Errors: 400 non-PDF upload, invalid kwargs, or a render exceeding the size
        budget; 401 auth failure; 5xx for a failure on the service's side,
        among them 502 with ``pdf_parse_failed`` and ``x-should-retry: false``
        when its own parser gave up on the document.
```

Details the client codes against, all verified against a live server:

- `type` is the detected layout type and `metadata.layout_type` repeats it.
- Tables carry complete HTML in `text`, including `<caption>` and `<th>`.
- `image_base64` is **omitted entirely** for elements without a crop rather than
  sent as `null`, so its absence is the normal case and not an error. With the
  default `image_scope`, only tables and figures have one — which is exactly
  what the downstream translator consumes, so the client requests
  `table_figure` explicitly rather than relying on the default staying put.
- Coordinates in `metadata` **accumulate across pages**, so `top`/`bottom` are
  document-wide rather than page-relative. This matches local
  `parse_into_bboxes` output.
- `col_id` is present only on elements the pipeline assigned to a column, so it
  can legitimately be missing (4 of 52 elements on the reference document). The
  translator defaults those to column 0, as the local path does.
- `zoomin` outside 1..6 is refused with a 400, so the client rejects it before
  uploading rather than discovering it afterwards. The local fallback accepts
  any value, so the caller's request is still honored there.
- `pages` and `dpi` are rejected for `parse`. The page and render-size limits
  are the service's to enforce, and Xinference sets and publishes them — its
  documentation is authoritative on the numbers. This client never refuses a
  document locally because of them; it keeps two of the service's numbers rather
  than discovering them: the published 200-page limit, repeated when it explains
  a refusal, and the `zoomin` range 1..6, which refuses an out-of-range request
  before it is uploaded — a request parameter, not the document's size. As
  written at the time of this document: a PDF over 200 pages, or one whose
  rendering exceeds one of several pixel budgets (per page, per document, and
  one reserved for the retry at a larger scale), is refused with a 400, and the
  operator may change those numbers.

## 7. Parity with local parsing

`task="parse"` calls the same `parse_into_bboxes()` xagent calls locally, so
this is a question of measurement rather than of design. The GPU server's output
was compared against local CPU `deepdoc-lib` on the same PDF
(`tests/resources/test_files/test.pdf`):

| Property | Result |
|---|---|
| Element count | 52 vs 52 |
| Split across kinds | 48 text segments, 2 tables, 2 figures on both sides |
| Type breakdown | `{title: 8, text: 40, table: 2, figure: 2}` on both sides |
| Element text | 0 differences, verbatim — including both tables' HTML |
| `layout_type` | 0 differences |
| `positions` structure | 0 differences; every page number matches |
| Figure captions | identical |
| Coordinates | max delta 0.0046 px across 208 compared values; none above 0.1 px |
| `col_id` | 6 elements differ — non-deterministic, see below |

Text, classification, ordering and table HTML come back identical. The only two
variations are sub-pixel coordinate noise and `col_id`.

**Coordinates agree to within 0.005 px.** Of 208 compared values (`x0`, `x1`,
`top`, `bottom` across all 52 elements) 14 differ at all, the largest by
0.004557 px and the average by 0.001 px. Nothing exceeds 0.1 px. This is
last-digit floating-point divergence between the GPU and CPU ONNX runtimes;
`positions` drive PDF highlight boxes, where it is far below one screen pixel.

**`col_id` is non-deterministic, and locally so.** `_assign_column` clusters
x-coordinates with KMeans whose initialization is unseeded (it also emits
`ConvergenceWarning: Number of distinct clusters (1) found smaller than
n_clusters` on this document). Running local CPU parsing twice back to back in
one process flips *the same six elements* between column 2 and column 3, with
zero text and zero coordinate differences between those two local runs. So the
remote path is exactly as faithful to local output as local output is to itself,
and this integration does not try to correct the instability.

One consequence worth knowing when comparing runs: because reading order is
reconstructed from the column assignment, a `col_id` flip can also swap the
order of elements sharing a line on a multi-column page. Comparing two runs
element-by-element positionally will then report text differences that are
really just a reordering. Compare by content, or normalize the order, before
concluding that text diverged.

**Remote segment metadata carries five extra keys.** The server reports each
element's coordinates in `metadata`, and those are merged through, so a remote
text segment additionally carries `x0`, `x1`, `top`, `bottom` and `layoutno`
where a local one carries none of them. Local parsing keeps those coordinates
only inside `positions`. This is deliberate — discarding them would lose
information the server took the trouble to send — but it does mean "equivalent
to local output" in section 8 means the same elements with the same text,
classification and `positions`, not byte-identical metadata dicts.

The earlier design of this document listed a capability gap — no table HTML, no
images, no paragraph merging, no cross-page coordinates — that applied to an
OCR-stitching approach built on the per-page `task="ocr"`. `task="parse"`
provides all four, so that gap no longer exists and each attempt is one upload
of the whole PDF with nothing to stitch.

## 8. Acceptance criteria

1. **Env unset** — fully local, with two deliberate differences from the
   pre-integration behavior: `ParseResult.metadata` now carries
   `deepdoc_backend="local"` on every format, and the Office magic-byte check
   was hoisted above the local dispatch, so an `.xlsx` whose BytesIO conversion
   failed is now validated where it previously went straight to
   `_parse_xlsx_rows`. Parsed content itself is unchanged.
2. **Non-PDF, env set** — parsed locally with **zero HTTP requests**.
3. **PDF, env set, service healthy** — parsed remotely in one upload of the
   whole PDF; local ONNX models are **not loaded** and no ModelScope download is
   triggered;
   text segments, tables, figures, their metadata, `positions` and saved images
   are equivalent to local output within the bounds of section 7 — same element
   count, same classification, same pages — so downstream
   chunking/embedding/retrieval is unaffected; result metadata carries
   `deepdoc_backend=remote`.
4. **PDF, env set, service unreachable / timing out / 4xx / 5xx / bad body /
   failed token exchange** — with the local models on (the default), a warning
   is logged, progress is reported when the caller gave a callback, and parsing
   is retried locally; a PDF local parsing cannot read still fails there, and a
   successful local parse carries `deepdoc_backend=local` in its metadata. With
   them off the parse fails with the reason instead (section 5).
5. **Malformed URL** — degrades to local mode with a warning, so no parse is
   refused for want of a remote server while the local models are on (local
   parsing can still fail on the file itself); with them off, "local mode" means
   the parse fails.
6. **Progress** — remote mode reports "Uploading…" and "Remote parse finished";
   on fallback the failure notice is followed by the normal local progress
   stream.
