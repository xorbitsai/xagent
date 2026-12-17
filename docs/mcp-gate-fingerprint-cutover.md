# MCP gate adapter connection fingerprint cutover

The adapter-bound MCP connection fingerprint that a host freezes into an
approval ledger changed with this release. For stdio connectors the digest now
covers `command`, the ordered `args`, `cwd` and the connector-owned non-secret
destination environment (origin, store view, tenant, workspace).
Credential-shaped `env` values and header values stay excluded, so rotating a
token keeps the identity while editing a store or origin changes it. The
reserved `XAGENT_` platform namespace (caller id, output budget, allowlists)
also stays excluded: the dispatcher injects it after the row is read, it is not
the connector's destination, and a host recomputing the proof from its stored
row cannot see it. Remote transports still hash `url`, and builtin OAuth
connections still report `builtin:<catalog app_id>`.

Two consequences for an upgrade:

- Every ordinary stdio fingerprint differs from the one the previous release
  produced, even when the command, args and working directory did not change.
  A host that compares a fingerprint frozen by the previous algorithm must not
  accept it as equal. The intended behavior is a fail-closed fall back to
  one-time approval until the host recomputes the value with the new algorithm.
  The old value does not describe the connection this release dispatches.
- No migration or stored core-side value is involved: core never persists a
  fingerprint. The comparison lives in the host's approval ledger, so only the
  host's own frozen rows are affected.

The staged `xorbitsai/xagent-saas#4218` ledger consumer must match this
algorithm before it enables standing rules: select the endpoint by the active
transport, hash the stored stdio `command`, ordered `args`, `cwd` and the
connector-owned non-secret `env` pairs with the same credential-key exclusion
and `XAGENT_` exclusion, and keep failing closed while it does not. After a
remote-to-stdio edit the stored row can retain the old `url`; that field must
not become the identity.

Deploy all API replicas that compute or compare this value together. During a
mixed-fleet rollout a value frozen by an older replica does not match the new
one and is treated as a one-time approval, which is the intended safe
direction; operators should expect stdio connector writes to ask once more
after the upgrade. No raw endpoint, command, or environment value is emitted:
a host sees only the digest, or `builtin:<app_id>`.
