# MCP gate adapter connection fingerprint (v1)

The adapter-bound MCP connection fingerprint that a host freezes into an
approval ledger is introduced in this release as **v1**. Core computes it live
from the connection the adapter dispatches on and never persists it. For stdio
connectors the digest covers `command`, the ordered `args`, `cwd` and the
connector-owned non-secret destination environment (origin, store view, tenant,
workspace, region). Credential-shaped `env` keys (`COSMOS_KEY`, `*_KEY`,
`*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `*_AUTH`, ...) and header values stay
excluded, so rotating a token keeps the identity while editing a store or
origin changes it. The reserved `XAGENT_` platform namespace (caller id, output
budget, allowlists) also stays excluded: the dispatcher injects it after the
row is read, it is not the connector's destination, and a host recomputing the
proof from its stored row cannot see it. Launcher defaults are not part of the
proof either: session creation adds the process `PATH` only to the copy it
hands the child, never to the retained connection, so discovery or a replica's
`PATH` cannot change the identity. An explicitly configured `PATH` belongs to
the connector row and stays in the digest. Remote transports still hash `url`,
and builtin OAuth connections still report `builtin:<catalog app_id>`.

## v1 format

```
stdio:          sha256(transport + "\n" + json([command, args, cwd, [[env_key, env_value], ...]]))
remote:         sha256(transport + "\n" + url)
builtin OAuth:  builtin:<catalog app_id>
```

The JSON is emitted without whitespace; `args` preserve order, env pairs are
sorted by key, absent `args`/`cwd` serialize as `[]`/`null`, and env values are
hashed verbatim (only the digest is emitted, never a raw value). Missing or
malformed evidence returns `None`, which means no reusable proof: the host keeps
that call on the one-time approval path.

## Upgrade and consumer alignment

- No earlier release computed a stdio fingerprint, so there is no
  production-frozen predecessor to migrate and no migration runs. A host
  adopting this release starts by recording the v1 values it receives.
- The staged `xorbitsai/xagent-saas#4218` ledger consumer must implement this
  v1 algorithm exactly before it enables standing rules: select the endpoint
  by the active transport, hash the stored stdio `command`, ordered `args`,
  `cwd` and the connector-owned non-secret `env` pairs with the same
  credential-key exclusion and `XAGENT_` exclusion, and keep failing closed
  while it does not. After a remote-to-stdio edit the stored row can retain
  the old `url`; that field must not become the identity.
- A host that persists a fingerprint must record the algorithm version
  alongside it. If a future release introduces v2, values recorded as v1 do
  not describe the connection that release dispatches; the host must treat an
  unknown version as no proof and fall back to one-time approval instead of
  accepting a stale equality. A mixed fleet in which some replicas do not
  compute this identity at all likewise sends those calls to one-time
  approval, which is the safe direction.
- Deploy all API replicas that compute or compare this value together. No raw
  endpoint, command, or environment value is emitted: a host sees only the
  digest, or `builtin:<app_id>`.
