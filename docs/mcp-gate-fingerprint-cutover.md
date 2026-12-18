# MCP gate adapter connection fingerprint (v1)

The adapter-bound MCP connection fingerprint that a host freezes into an
approval ledger is introduced in this release as **v1**. Core computes it live
from the connection the adapter dispatches on and never persists it. For stdio
connectors the digest covers `command`, the ordered `args`, `cwd` and the
connector-owned non-secret destination environment (origin, store view, tenant,
workspace, region, Jira write project). Explicit credential-shaped `env` keys
(`COSMOS_KEY`, `*_API_KEY`, `*_ACCESS_KEY`, `*_AUTH_KEY`, `*_CLIENT_KEY`,
`*_ENCRYPTION_KEY`, `*_PRIVATE_KEY`, `*_SECRET_KEY`, `*_SIGNING_KEY`,
`*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `*_PASSWD`, `*_AUTH`, ...) and header
values stay excluded, so rotating a token keeps the identity while editing a
store or origin changes it. A catalog destination whose name also carries a
credential token stays included: `JIRA_TICKET_PROJECT_KEY` selects the project
the Jira Ticket connector files into, so a project edit changes the identity
while rotating `JIRA_TICKET_API_TOKEN` does not. A custom connector's routing
setting that ends in a destination word with a bare `*_KEY` (`PROJECT_KEY`,
`TENANT_KEY`, `WORKSPACE_KEY`, `ORG_KEY`, `ACCOUNT_KEY`, `SPACE_KEY`,
`SITE_KEY`, `BOARD_KEY`, `REPO_KEY`, `DATABASE_KEY`) is bound, so editing the
destination changes the identity. A bare `*_KEY` with no trusted role
(`DESTINATION_KEY`, `TARGET_KEY`, `FOO_KEY`, `SERVICE_KEY`) is ambiguous: the
proof is withheld (`None`, so the call stays on one-time approval), because
binding it could hash an unknown vendor credential while excluding it would
reuse an approval across a destination edit.

Env values the dispatcher itself wrote for the connection stay excluded by
**provenance**, recorded in the connection's `dispatcher_env_keys` metadata:
the caller id, the Jira Ticket file allowlist on the verified Jira Ticket
connector, the output budget when the loader replaced a row's value, and the
OAuth launcher's proxy, TLS, file-allowlist and task-output-directory
variables. A connector-owned value of the same name is bound like any other
destination -- a custom row's `XAGENT_JIRA_FILE_ALLOWED_DIRS`, or a
`XAGENT_TOOL_MAX_OUTPUT_LENGTH` the row set below the parent budget (which the
loader preserves) -- so editing it changes the identity. A connection built
without that metadata binds every env entry it carries; malformed metadata
withholds the proof. Any other `XAGENT_`-prefixed row-owned value is bound in
the same way. Launcher defaults are not part of the proof either: session
creation adds the process `PATH` only to the copy it hands the child, never to
the retained connection, so discovery or a replica's `PATH` cannot change the
identity. An explicitly configured `PATH` belongs to the connector row and
stays in the digest. Remote transports still hash `url`. A builtin OAuth
connection reports `builtin:<catalog app_id>` while its catalog definition is
code-owned (its launcher comes from the builtin registry and cannot change
under the same id). An admin-defined catalog app can edit its `command`,
`args`, `cwd` and the routing values forwarded from its `env_mapping` and
`static_env` without changing its id, so its proof also binds the resolved
launcher and that effective non-secret routing environment and reports
`builtin:<app_id>@<launcher digest>`.

Generated OAuth credentials are excluded by the same kind of recorded
provenance, in the connection's `oauth_credential_env_keys` metadata: the env
names whose effective value the config builder produced from the user's OAuth
token, grant or other secret field (`env_mapping` `access_token` entries, a
Composio grant, the Slack actor grant policy). They stay out of the proof
regardless of spelling, so an admin-defined `env_mapping` may call its token
`SESSION` and a rotation still keeps the identity, while a non-secret routing
value (`env_mapping` `instance_url`, a Zoho Desk data center/org id, a
`static_env` routing value) is bound and editing it changes the proof. A
configured value that overwrites a generated one takes ownership back. When
either provenance cannot be established for a populated env -- the metadata is
absent or malformed -- the mutable launcher digest is withheld (`None`) and the
call stays on one-time approval.

## v1 format

```
stdio:          sha256(transport + "\n" + json([command, args, cwd, [[env_key, env_value], ...]]))
remote:         sha256(transport + "\n" + url)
builtin OAuth:  builtin:<catalog app_id>                                  (code-owned definition)
                builtin:<catalog app_id>@sha256(launcher identity json)   (admin-defined definition)
```

The JSON is compact and UTF-8: `json.dumps(..., ensure_ascii=False,
separators=(",", ":"))` then `.encode()` (UTF-8). `args` preserve order, env
pairs are sorted by key, absent `args`/`cwd` serialize as `[]`/`null`, and env
values are hashed verbatim (only the digest is emitted, never a raw value). An
independent encoder must produce these exact bytes: compact JSON, unescaped
Unicode (`ensure_ascii=False`), UTF-8. Missing or malformed evidence returns
`None`, which means no reusable proof: the host keeps that call on the
one-time approval path. A value strict UTF-8 cannot encode (a filesystem
surrogate) also returns `None` instead of raising.

The launcher identity of an admin-defined builtin OAuth app is the same
canonical JSON array with the effective non-secret routing env pairs in the
env slot: `sha256(json.dumps([command, args, cwd, [[env_key, env_value], ...]],
ensure_ascii=False, separators=(",", ":")).encode("utf-8"))`, hex encoded.
`command`, `args`, and `cwd` select the process; the env pairs are the
`env_mapping` destination values and `static_env` routing values, ordered by
key. The generated credential values (recorded in `oauth_credential_env_keys`)
and the host-written runtime values (recorded in `dispatcher_env_keys`) are
excluded by provenance, not by name, so a token rotation, a proxy/TLS change or
a task directory change keeps the approval. A configured value that overwrites
a generated one is bound as configuration. If a populated env lacks either
provenance marker or carries one as `None`, the launcher identity is `None` and
the proof is withheld.
The `builtin:` value is opaque to a host: compare it by equality, never parse
it. A stamped app id whose launcher value is `None` (missing/blank `command`,
malformed `args`/`cwd`/`env`/provenance, an unclassified bare `*_KEY` in the
configured env, a value strict UTF-8 cannot encode, or a populated env without
the provenance markers) withholds the proof entirely.

## Upgrade and consumer alignment

- No earlier release computed a stdio fingerprint, so there is no
  production-frozen predecessor to migrate and no migration runs. A host
  adopting this release starts by recording the v1 values it receives.
- The staged `xorbitsai/xagent-saas#4218` ledger consumer must implement this
  v1 algorithm exactly before it enables standing rules: use the same
  **effective, resolved connection** the adapter dispatches on -- after the
  runtime selects and merges the configured shared and per-user values, so a
  per-user Magento store or another per-user destination is included rather
  than only the server row -- then select the endpoint by the active transport,
  hash the stdio `command`, ordered `args`, `cwd` and the same connector-owned
  non-secret `env` pairs with the same credential and catalog-destination
  rules, skip exactly the names recorded in the connection's
  `dispatcher_env_keys` (binding a row-owned value of the same name) and the
  generated credential names recorded in `oauth_credential_env_keys`, return
  `None` for an unclassified bare `*_KEY`, for malformed provenance, or when a
  populated env lacks either provenance marker or carries one as `None`, and
  honour both `builtin:`
  forms including the admin-defined form's effective non-secret routing env
  (withholding its proof when that provenance is unavailable). Keep failing
  closed while it does not. Prefer the shared helper
  `xagent.core.tools.adapters.vibe.connector_runtime.mcp_adapter_connection_fingerprint`
  over a second encoder: hashing the stored server row alone misses those
  per-user values and sends even unchanged calls back to one-time approval.
  After a remote-to-stdio edit the stored row can retain the old `url`; that
  field must not become the identity. The durable rule subject must carry the
  same proof, not only the comparison side. The pinned ledger's
  `gate_tool_key` -> `stable_connector_key` is
  `server:<name>:sha256(transport + "\n" + (url or command)):<raw operation>`,
  and its rule row has no connection-proof or version column. A host that
  updates only `_expected_connection_fingerprint` to v1 would still remember a
  rule at stdio destination A after an `args` or destination-`env` edit moves
  the connector to B: the stored `tool_key` is unchanged while both the live
  adapter and the host recompute at B and compare equal. The key used by both
  lookup and remember must therefore include the v1 proof (or the rule must
  persist the version plus proof and compare it at lookup), and a legacy or
  unknown key must count as no proof. Host regression: remember at A, edit a
  destination `env` to B and the lookup misses; rotate a token and it still
  matches.
- A host that persists a fingerprint must record the algorithm version
  alongside it. If a future release introduces v2, values recorded as v1 do
  not describe the connection that release dispatches; the host must treat an
  unknown version as no proof and fall back to one-time approval instead of
  accepting a stale equality. A mixed fleet in which some replicas do not
  compute this identity at all likewise sends those calls to one-time
  approval, which is the safe direction. This is an explicit rollout and
  version gate, not a property of digest mismatch: a remote-`url` row and a
  builtin `builtin:<app_id>` row already produce the same value under the old
  `url or command` formula, so they can compare equal even before the host
  adopts v1; only a stdio row is guaranteed to differ. Until the host records
  and checks the v1 version, every call stays on the one-time approval path
  because of this gate, not because the values happen to differ.
- Deploy all API replicas that compute or compare this value together. No raw
  endpoint, command, or environment value is emitted: a host sees only the
  digest, or `builtin:<app_id>`.
