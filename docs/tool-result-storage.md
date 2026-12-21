# Stored tool results

When a tool returns a result that is too long for the model's context, xagent
can store the long part in a file in the task workspace instead of cutting it
off. The model sees a short placeholder and a notice naming the stored file,
and reads the file back with the `read_tool_result` tool.

## When a result is stored

Storing is enabled for a tool set only when it contains a `read_tool_result`
tool bound to a real task workspace. A tool set without one -- no file tools,
the tool-listing endpoint's mock workspace, or a tool policy that removes
`read_tool_result` -- keeps the ordinary behavior: every string longer than
the limit is truncated. Building such a tool set logs one INFO line starting
with `Tool result spill disabled:`.

The limit is `XAGENT_TOOL_MAX_OUTPUT_LENGTH` (characters, default 51200).
Only dict results are stored. For a dict result:

- Each value inside it whose JSON form is longer than the limit is stored in
  its own file and replaced by a placeholder, at most
  `SPILL_MAX_FILES_PER_RESULT` (8) files per result.
- If no single value is over the limit but the whole result is, the whole
  result is stored in one file. Every key is kept; a value longer than the
  placeholder is replaced by it, except fields listed in
  `SPILL_ENVELOPE_KEYS` (such as `status`, `error` and `output`).
- Results that wait for user input, classified tool failures and file
  references are never stored. Binary values are left to ordinary filtering.

One tool set stores at most `SPILL_MAX_FILES_PER_RUN` (64) files; after
that, over-long values are truncated as before. One file holds at most
`SPILL_MAX_FILE_BYTES` (8 MiB); a longer value is cut at an item or line
boundary, and the notice says how many items were stored.

## Where files go

Files are written to `output/tool-results/` inside the task workspace, named
`<tool name>-<digest>.json` for arrays and objects and
`<tool name>-<digest>.txt` for everything else. The tool-name prefix is
reduced to letters, digits, `_` and `-` and cut to 64 characters; the digest
is the first 32 hex characters of the SHA-256 of the file's bytes. The model
refers to a file as `tool-results/<name>`. The directory belongs to the task,
so a later run of the same task can list files an earlier run stored. These
files are not part of the task's output file list.

## Reading a stored result back

The ReAct pattern offers `read_tool_result` to the model once the run has
registered at least one stored result. It has three uses:

- No `path`: list the stored files by path and size, a page of at most
  `SPILL_MAX_FILES_PER_RUN` entries; `start` and `end` pick entry numbers.
- `path` only: read the whole stored result.
- `path` with `start` and `end`: read items `start` to `end` (1-based,
  inclusive). An item is an array element, a top-level object entry, or a
  line of text, depending on the file's content. `offset` is a 0-based
  character position inside the selected text, used to continue reading an
  item longer than one reply.

One reply returns at most the smaller of `SPILL_READ_MAX_CHARS` (12000) and
`XAGENT_TOOL_MAX_OUTPUT_LENGTH` characters, and the tool description states
that number. A longer selection returns a preview that says where it starts,
how long the whole text is, and whether more follows. A file that is gone, or
whose bytes no longer match the digest in its name, is reported as
unavailable.

The reply goes through the same output filter as every other tool and is
never stored again. For any positive limit the text of one reply, in `output`
or `content_preview`, is never longer than the output limit, so the filter
does not cut it, and advancing `offset` by the number in the tool description
continues exactly where the previous reply ended. The other fields of a reply
can still be cut; see Known limitations.

## Artifact references in tool arguments

For tools in the explicit allowlist (`write_file`, `edit_file`, and
`github_update_release`), an argument whose whole value is a reference URI is
replaced by the referenced UTF-8 text once, inside `OutputFilteredToolWrapper`,
before the tool runs. All other tools receive reference-shaped strings
verbatim. Expansion uses the task's bound workspace and the tool set's
effective allowlist: `file/` references require a workspace-bound `read_file`
that survived tool-set filtering, and `spill/` references require a
workspace-bound `read_tool_result`. Either reader need not be exposed on the
current ReAct turn, and each reference kind is refused when its own reader is
missing:

- `xagent-artifact://file/<file_id>` reads a file registered to this task. The
  task's file-operation authority is revalidated first, and the file is opened
  without following any symlink component. For a policy-marked workspace the
  record must belong to exactly this task, so a sibling task's `file_id` of the
  same owner is refused; an unmarked workspace keeps the detached legacy
  lookup, which may admit an eligible same-owner record without a task
  binding.
- `xagent-artifact://spill/<spill_id>` reads a stored tool result by its bare
  file name in `output/tool-results/`, after the same authority check, and its
  bytes must match the digest in that name exactly as `read_tool_result`
  requires.

Only whole string values are expanded: prose that merely mentions
`xagent-artifact://...` stays as written, including text that starts with a
URI. One tool call expands at most 2 MiB of text in total across all
references, and the decoded text must be valid UTF-8. Approval-gated MCP tools
refuse these references when their policy would review the call -- including a
policy that widens its scope after the reference is expanded -- and
`non_idempotent` write tools refuse them unconditionally, so neither duplicate-
write detection nor an approval request sees expanded content in place of the
arguments the model submitted. Custom API tools (`api_*_call`) are outside the
allowlist and always receive literal arguments untouched.

For content above the bound, pass the stored-result path to
`read_tool_result` (spills) or a registered file to `read_file` with line
ranges. A single overlong line, such as minified JSON, cannot be narrowed by
line range; split or reformat it first, then read the pieces.

## Settings and limits

- `XAGENT_TOOL_MAX_OUTPUT_LENGTH` (environment, see `example.env`): the
  per-string truncation limit and the storing threshold. Below
  `SPILL_READ_MAX_CHARS` it is also the size of one `read_tool_result` reply.
- `SPILL_MAX_FILES_PER_RESULT`, `SPILL_MAX_FILES_PER_RUN`,
  `SPILL_MAX_FILE_BYTES` and `SPILL_READ_MAX_CHARS` are constants in
  `src/xagent/core/tools/tool_result_spill.py`, not settings.

## Known limitations

- Only dict results are stored. A tool that returns a plain string or a list
  is truncated as before.
- The output filter still cuts the short string fields of a `read_tool_result`
  preview when the output limit is shorter than the field: `instruction` (160
  characters) under a limit below 160, and `relative_path` (at most 130
  characters) under a limit below its own length.
- A listing page holds up to `SPILL_MAX_FILES_PER_RUN` (64) entries, and the
  output filter also caps every list at `XAGENT_TOOL_MAX_FIELD_COUNT` items. A
  deployment that sets that count below 64 gets a truncated listing.
