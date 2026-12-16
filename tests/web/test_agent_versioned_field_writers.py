"""Versioned agent fields are written only through ``agent_versions``.

Ten columns of an ``agents`` row are versioned (``FIELDS`` below). A change
to one of them must go through
``xagent.web.services.agent_versions.apply_agent_change``; a new agent gets
version 1 from ``_record_agent_created`` (called by ``AgentStore.add_agent``),
and ``rewrite_agent_references`` rewrites a renamed reference in the agent row
and its version rows together. Any other writer changes the row without a
version row, so the history is wrong until the next ``apply_agent_change``
records an ``untracked`` baseline.

The scanner parses the source and lists every place that can write a
versioned field, construct an ``Agent`` or write ``agent_versions``, as
``file :: enclosing function :: kind :: target``. The tests require that list
to equal an allowlist, one per tree: ``src/xagent`` without migrations,
``src/xagent/migrations/versions`` and ``scripts/``. ``tests/`` is not
scanned. A new entry belongs in the same change that adds the writer, under a
comment line that gives the reason.

Recognized: attribute assignment, augmented assignment and ``del``; item
assignment and in-place mutation (``append``, ``update``, ...); ``setattr``,
``object.__setattr__``, ``set_attribute``, ``set_committed_value`` and
``flag_modified`` (a variable attribute name counts only in a module that
imports ``Agent``); ``__dict__`` stores in a module that imports ``Agent``;
``update(Agent)``, ``insert(Agent)`` and dialect ``insert`` aliases;
``Agent.__table__.update()`` and ``sa.table("agents", ...)`` statements;
``.update(...)`` on a chain that contains ``query(Agent)``; a versioned field
named literally in ``.values(...)``, ``.ordered_values(...)`` or
``on_conflict_do_update``; ``bulk_*`` calls and ``.merge(...)`` in a module
that imports ``Agent`` or whose first argument refers to the agent model or
table; ``op.bulk_insert`` into the agents table; ``Agent(...)``; SQL string
constants (also ``+`` and
f-strings) with ``UPDATE agents ... SET``, ``INSERT INTO agents`` or a
versioned field in a ``SET`` clause; ``insert``, ``update`` and ``delete``
statements on ``agent_versions`` and ``AgentVersion(...)``; aliases such as
``A = Agent`` and ``getattr(module, "Agent")``.

Not recognized, so not guaranteed here: attribute changes to a loaded
``AgentVersion``, ``session.delete`` of one, and ``.delete()`` called on the
``agent_versions`` table object; a field name or model held in a
variable in a module that does not import ``Agent``; the model passed as a
parameter to a generic helper; a query returned by a function and then
updated; SQL assembled at run time or read from a file; a model taken from a
registry; relationship cascades; copying a loaded agent with
``make_transient`` and adding it again; ``exec``. Migrations whose table and column
names come from loop variables (``20261107_split_tool_categories``) are such
a case: there the allowlist and the pairing rule rest on the author.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "xagent"
MIGRATIONS = SRC / "migrations" / "versions"
SCRIPTS = REPO / "scripts"

HOW_TO_FIX = (
    "A write to a versioned agent field must go through "
    "xagent.web.services.agent_versions.apply_agent_change (a new agent: "
    "AgentStore.add_agent, which records version 1). If the new writer is a "
    "real exception (it does not touch an agents row, or it is the versioning "
    "module itself), add it to the matching allowlist in "
    "tests/web/test_agent_versioned_field_writers.py under a comment line "
    "giving the reason. List an entry once per occurrence. Remove entries "
    "whose code is gone."
)
HOW_TO_FIX_MIGRATION = (
    "A migration cannot go through apply_agent_change. Register each listed "
    "write in MIGRATIONS_ALLOWED in tests/web/test_agent_versioned_field_writers.py "
    "with the category that describes it (see the comment above that list), once "
    "per occurrence. A migration that rewrites how a versioned field is written "
    "must apply the same transformation to agent_versions.content in the same "
    "migration ('paired'), or be registered as 'content' if it changes what the "
    "field refers to. Remove entries whose code is gone."
)

# Paths are relative to src/xagent. Every entry sits under a reason comment;
# a blank line ends the comment's scope.
SRC_ALLOWED = """
# Import bundle dataclasses, not agents rows.
migration/adapters/hermes.py :: HermesAdapter.parse :: attr_store :: bundle.skills
migration/adapters/openclaw.py :: OpenClawAdapter.parse :: attr_store :: bundle.skills

# ReActPattern's own constructor argument, not an agents row.
core/agent/pattern/react/react.py :: ReActPattern.__init__ :: attr_store :: self.tool_choice

# Task.execution_mode, not Agent.execution_mode.
web/models/task.py :: Task.execution_mode_enum :: setattr :: setattr(self, 'execution_mode', value.value if value else None)

# The only ORM constructor of agents; records version 1 via _record_agent_created.
web/services/agent_store.py :: AgentStore.add_agent :: construct :: Agent(...)

# Exception attribute, not an agents row.
web/services/agent_store.py :: UnsharedKnowledgeBasesError.__init__ :: attr_store :: self.knowledge_bases

# Versioning module: the single insert of version rows.
web/services/agent_versions.py :: _insert_version :: version_write :: insert(_VERSIONS)

# Versioning module: no-op write that takes the SQLite write lock; changes no column.
web/services/agent_versions.py :: _lock_and_read :: sql_agents :: UPDATE agents SET id = id WHERE id = :agent_id

# Versioning module: the recorded update of the versioned fields.
web/services/agent_versions.py :: apply_agent_change :: update_statement :: update(Agent)

# Versioning module: rename rewrite of the agent row and of its version rows, together.
web/services/agent_versions.py :: rewrite_agent_references :: update_statement :: update(Agent)
# Versioning module: the rename rewrite's batched write of version rows
# (one statement for SQLite, one per chunk for PostgreSQL).
web/services/agent_versions.py :: _write_version_contents :: version_write :: update(_VERSIONS)
web/services/agent_versions.py :: _write_version_contents :: version_write :: update(_VERSIONS)

# No-op write that takes the SQLite write lock; changes no column.
web/services/api_keys.py :: acquire_runtime_key_transition_fence :: sql_agents :: UPDATE agents SET id = id WHERE id = :agent_id

# Model configuration row, not an agents row.
web/services/llm_utils.py :: CoreStorage.update_model :: setattr_dynamic :: setattr(model_config, key, value)

# Widget binding row (xinference_widget_bindings), not an agents row.
web/xinference_integration.py :: bind_widget :: merge :: db.merge(XinferenceWidgetBinding(agent_id=agent_id, user_id=user_id, connector_id=request.connector_id, mcp_url=url, encrypted_secret=encrypt_value(shared_secre
"""

# Paths are relative to src/xagent/migrations/versions. Each entry starts
# with a category, checked by test_migration_writes_to_agents_are_paired:
#   predates  the migration is an ancestor of VERSIONS_REVISION (reached by
#             walking down_revision and depends_on back from it), so it ran
#             before agent_versions existed. Computed, not trusted: a branch
#             forked off before VERSIONS_REVISION and merged later is not an
#             ancestor and is not exempt.
#   paired    rewrites how a versioned field is written; the same file has a
#             'versions' entry applying the same transformation to
#             agent_versions.content.
#   content   changes what a versioned field refers to (another model,
#             another tool set), not how it is written; version rows stay as
#             recorded and the next save records an untracked baseline.
#   other     writes agents but no versioned field; not allowed for a kind
#             that names a versioned field (values_field, sql_set_field, ...).
#   versions  a write to agent_versions.
VERSIONS_REVISION = "20261119_agent_versions"
MIGRATIONS_ALLOWED = """
# Ran before agent_versions existed.
predates :: 002_update_agent_execution_mode.py :: downgrade :: sql_agents :: UPDATE agents SET execution_mode = CASE WHEN execution_mode = 'flash' THEN 'simple' WHEN execution_mode = 'balanced' THE
predates :: 002_update_agent_execution_mode.py :: upgrade :: sql_agents :: UPDATE agents SET execution_mode = CASE WHEN execution_mode = 'simple' THEN 'flash' WHEN execution_mode = 'react' THEN '
predates :: 20260611_backfill_basic_agents_web_search.py :: upgrade :: table_update :: agents.update()
predates :: 20260611_backfill_basic_agents_web_search.py :: upgrade :: values_field :: agents.update().where(agents.c.id == row['id']).values(tool_categories=[*categories, 'web_search'])
predates :: 20260703_backfill_strip_other_tool_category.py :: upgrade :: table_update :: agents.update()
predates :: 20260703_backfill_strip_other_tool_category.py :: upgrade :: values_field :: agents.update().where(agents.c.id == row['id']).values(tool_categories=[c for c in categories if c != 'other'])
predates :: 20260706_add_agent_widget_key.py :: upgrade :: table_update :: agents.update()
predates :: 20260721_backfill_strip_agent_category.py :: upgrade :: table_update :: agents.update()
predates :: 20260721_backfill_strip_agent_category.py :: upgrade :: values_field :: agents.update().where(agents.c.id == row['id']).values(tool_categories=[c for c in categories if c != 'agent'])
predates :: fix_agent_status_case.py :: downgrade :: sql_agents :: UPDATE agents SET status = UPPER(status) WHERE status IN ('published', 'draft', 'archived')
predates :: fix_agent_status_case.py :: downgrade :: sql_agents :: UPDATE agents SET status = UPPER(status::text)::agentstatus WHERE status::text IN ('published', 'draft', 'archived')
predates :: fix_agent_status_case.py :: upgrade :: sql_agents :: UPDATE agents SET status = LOWER(status) WHERE status IN ('PUBLISHED', 'DRAFT', 'ARCHIVED')
predates :: fix_agent_status_case.py :: upgrade :: sql_agents :: UPDATE agents SET status = LOWER(status::text)::agentstatus WHERE status::text IN ('PUBLISHED', 'DRAFT', 'ARCHIVED')
predates :: rename_vibe_mode_to_execution_mode.py :: downgrade :: sql_set_field :: UPDATE tasks SET vibe_mode = CASE WHEN execution_mode = 'balanced' THEN 'task' WHEN execution_mode = 'think' THEN 'proce
predates :: rename_vibe_mode_to_execution_mode.py :: upgrade :: sql_set_field :: UPDATE tasks SET execution_mode = 'balanced' WHERE execution_mode IS NULL
predates :: rename_vibe_mode_to_execution_mode.py :: upgrade :: sql_set_field :: UPDATE tasks SET execution_mode = CASE WHEN vibe_mode = 'task' THEN 'balanced' WHEN vibe_mode = 'process' THEN 'think' E
"""
CATEGORIES = frozenset({"predates", "paired", "content", "other", "versions"})

# Paths are relative to scripts/. No script writes agents today.
SCRIPTS_ALLOWED = ""

Key = tuple[str, str, str, str]


def parse_allowlist(text: str, *, categorized: bool = False) -> list[tuple[Key, str]]:
    """``(key, reason)`` per line, or ``(key, category)`` when ``categorized``.

    A key listed twice allows two occurrences."""
    entries: list[tuple[Key, str]] = []
    reason = ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            reason = ""
        elif line.startswith("#"):
            reason = line.lstrip("# ")
        else:
            parts = [p.strip() for p in line.split(" :: ", 4 if categorized else 3)]
            label, key = (parts[0], parts[1:]) if categorized else (reason, parts)
            assert len(key) == 4, f"allowlist line needs 4 fields: {line}"
            assert reason, f"allowlist entry has no reason comment above it: {line}"
            entries.append((tuple(key), label))
    return entries


# ---------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------

FIELDS = frozenset(
    "instructions execution_mode prompt_context_fields suggested_prompts"
    " skills models knowledge_bases tool_categories tool_choice reasoning_effort".split()
)
_MODEL_MODULES = frozenset({"xagent.web.models.agent", "xagent.web.models"})
_AGENT_TABLE, _VERSION_TABLE = "agents", "agent_versions"
# Methods that change a list or dict in place.
_MUTATORS = frozenset(
    "append extend insert remove pop clear update setdefault sort reverse popitem"
    " add discard __setitem__ __delitem__ __iadd__".split()
)
_SETTERS = frozenset("setattr set_attribute set_committed_value flag_modified".split())
_DML = frozenset({"update", "insert"})
_BULK = frozenset("bulk_update_mappings bulk_save_objects bulk_insert_mappings".split())
_VALUES = frozenset(
    "values ordered_values on_conflict_do_update on_duplicate_key_update".split()
)
_TABLE_ATTRS = frozenset(
    "__table__ local_table persist_selectable mapped_table __mapper__ class_ tables".split()
)
# Calls through which an expression still stands for the model or its table.
_MODEL_FACTORIES = frozenset(
    "getattr import_module table Table inspect class_mapper object_mapper type query"
    " with_entities select update insert delete filter filter_by where values"
    " ordered_values execution_options returning order_by limit join outerjoin"
    " on_conflict_do_update on_conflict_do_nothing with_for_update".split()
)
_Q = r"[\"`\[]?"
_EQ = r"[\"`\]]?"
_TABLE_REF = (
    rf"(?:only\s+)?(?:{_Q}\w+{_EQ}\.)?{_Q}(?P<table>agents|agent_versions){_EQ}"
)
_SQL_TABLE = (
    re.compile(
        rf"\bupdate\s+(?:or\s+\w+\s+)?{_TABLE_REF}(?:\s+(?:as\s+)?\w+)?\s+set\b", re.I
    ),
    re.compile(
        r"\b(?:insert\s+(?:or\s+\w+\s+)?into|replace\s+into|merge\s+into)\s+"
        + _TABLE_REF
        + r"\s*(?:\(|values\b|select\b|default\b|using\b|\{\})",
        re.I,
    ),
)
_SQL_VERSION_DELETE = re.compile(
    rf"\bdelete\s+from\s+(?:{_Q}\w+{_EQ}\.)?{_Q}agent_versions{_EQ}(?=[\s;]|$)", re.I
)
_SQL_PLACEHOLDER = re.compile(r"\b(?:update\s+\{\}\s+set|insert\s+into\s+\{\})", re.I)
_SQL_SET_FIELD = re.compile(
    rf"\bset\b[^;]*?\b(?:{'|'.join(sorted(FIELDS))})\b{_EQ}\s*=(?!=)", re.I
)


def _resolve(module: str | None, level: int, package: str) -> str:
    if not level:
        return module or ""
    parts = package.split(".")
    base = parts[: len(parts) - (level - 1)] if level > 1 else parts
    return ".".join([*base, module] if module else base)


def _fold_str(node: ast.AST) -> str | None:
    """Constant string value of ``node``: literals, ``+`` of literals, f-strings."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _fold_str(node.left), _fold_str(node.right)
        if left is not None or right is not None:
            return (left or "{}") + (right or "{}")
    if isinstance(node, ast.JoinedStr):
        return "".join(
            v.value if isinstance(v, ast.Constant) else "{}" for v in node.values
        )
    return None


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    return call.func.attr if isinstance(call.func, ast.Attribute) else None


def _chain(node: ast.AST):
    """The receiver chain of an expression: ``a.b(c).d`` -> d, b-call, b, a."""
    while True:
        yield node
        if isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        else:
            return


def _field_in_chain(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr in FIELDS for n in _chain(node))


def _literal_fields(call: ast.Call) -> bool:
    """Whether a ``values``-like call names a versioned field literally."""
    if any(k.arg in FIELDS for k in call.keywords):
        return True
    for arg in [*call.args, *(k.value for k in call.keywords)]:
        keys = arg.keys if isinstance(arg, ast.Dict) else []
        if isinstance(arg, (ast.Tuple, ast.List)):  # ordered_values((Agent.x, v), ...)
            keys = [e.elts[0] for e in arg.elts if isinstance(e, ast.Tuple) and e.elts]
        for key in keys:
            if isinstance(key, ast.Constant) and key.value in FIELDS:
                return True
            if isinstance(key, ast.Attribute) and key.attr in FIELDS:
                return True
    return False


class _Module:
    """Names in one module that stand for the agent model, its table or the version table."""

    def __init__(self, tree: ast.AST, package: str) -> None:
        self.agent: set[str] = set()
        self.version: set[str] = set()
        self.dml: dict[str, str] = {name: name for name in _DML}  # alias -> statement
        self.sa_modules: set[str] = {"sa", "sqlalchemy"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("sqlalchemy"):
                        self.sa_modules.add((alias.asname or alias.name).split(".")[0])
            if not isinstance(node, ast.ImportFrom):
                continue
            absolute = _resolve(node.module, node.level, package)
            for alias in node.names:
                bound = alias.asname or alias.name
                from_sa = absolute.startswith("sqlalchemy")
                if from_sa and alias.name in ("postgresql", "sqlite", "mysql"):
                    self.sa_modules.add(bound)
                if alias.name == "Agent" and absolute in _MODEL_MODULES:
                    self.agent.add(bound)
                elif alias.name == "AgentVersion":
                    self.version.add(bound)
                elif alias.name in _DML and from_sa:
                    self.dml[bound] = alias.name
        # A second mapping of the agents table counts as the model.
        for node in ast.walk(tree):
            for stmt in node.body if isinstance(node, ast.ClassDef) else []:
                if not isinstance(stmt, ast.Assign):
                    continue
                if any(
                    isinstance(t, ast.Name) and t.id in ("__tablename__", "__table__")
                    for t in stmt.targets
                ) and (
                    _fold_str(stmt.value) == _AGENT_TABLE or self.refers(stmt.value)
                ):
                    self.agent.add(node.name)
        self.imports_agent = bool(self.agent)
        # Names bound to the model, its table or a statement/query on it
        # (``A = Agent``, ``T = Agent.__table__``, ``q = db.query(Agent)``,
        # ``t = sa.table("agents", ...)``), and dialect insert aliases
        # (``upsert = pg_insert if pg else sqlite_insert``). Fixed point.
        changed = True
        while changed:
            changed = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    targets, value = node.targets, node.value
                elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
                    targets, value = [node.target], node.value
                else:
                    continue
                names = {t.id for t in targets if isinstance(t, ast.Name)}
                if isinstance(value, (ast.Name, ast.IfExp, ast.BoolOp)):
                    used = [n.id for n in ast.walk(value) if isinstance(n, ast.Name)]
                    origin = next((self.dml[u] for u in used if u in self.dml), None)
                    if origin and names - set(self.dml):
                        self.dml.update(dict.fromkeys(names - set(self.dml), origin))
                        changed = True
                for kind in ("agent", "version"):
                    bound = getattr(self, kind)
                    if names - bound and self.modelish(value, kind):
                        bound.update(names)
                        changed = True

    def _names(self, kind: str) -> tuple[set[str], str, str]:
        if kind == "agent":
            return self.agent, "Agent", _AGENT_TABLE
        return self.version, "AgentVersion", _VERSION_TABLE

    def refers(self, node: ast.AST | None, kind: str = "agent") -> bool:
        """Whether an expression mentions the model, its table name or a bound alias."""
        names, model, table = self._names(kind)
        return node is not None and any(
            (isinstance(sub, ast.Name) and sub.id in names)
            or (isinstance(sub, ast.Attribute) and sub.attr == model)
            or (isinstance(sub, ast.Constant) and sub.value in (model, table))
            for sub in ast.walk(node)
        )

    def modelish(self, node: ast.AST, kind: str = "agent") -> bool:
        """Whether an expression *is* the model/table or a statement/query built on it."""
        names, model, table = self._names(kind)
        for link in _chain(node):
            if isinstance(link, ast.Name):
                return link.id in names
            if isinstance(link, ast.Attribute):
                if link.attr == model:
                    return True
                if link.attr not in _TABLE_ATTRS | _MODEL_FACTORIES:
                    return False
            elif isinstance(link, ast.Call):
                if _call_name(link) not in _MODEL_FACTORIES:
                    return False
                if any(self.refers(a, kind) for a in link.args):
                    return True
            elif isinstance(link, ast.Subscript):
                if _fold_str(link.slice) in (table, model):
                    return True
            else:
                return False
        return False


class _Scanner(ast.NodeVisitor):
    def __init__(self, label: str, tree: ast.AST, package: str) -> None:
        self.label = label
        self.mod = _Module(tree, package)
        self.docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        self.scope: list[str] = []
        self.hits: list[Key] = []

    def _hit(self, kind: str, target: str) -> None:
        self.hits.append(
            (self.label, ".".join(self.scope) or "<module>", kind, target[:160])
        )

    def _visit_scope(self, node: ast.AST) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_ClassDef = visit_FunctionDef = visit_AsyncFunctionDef = _visit_scope

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # x.field = v, x.field += v, del x.field
        if node.attr in FIELDS and isinstance(node.ctx, (ast.Store, ast.Del)):
            self._hit("attr_store", ast.unparse(node))
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        # x.field[k] = v, x.__dict__[k] = v
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            if _field_in_chain(node.value):
                self._hit("item_store", ast.unparse(node))
            elif self.mod.imports_agent and any(
                isinstance(n, ast.Attribute) and n.attr in ("__dict__", "dict")
                for n in _chain(node.value)
            ):
                self._hit("dict_store", ast.unparse(node))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name, func, text = _call_name(node), node.func, ast.unparse(node)
        first = node.args[0] if node.args else None
        mod = self.mod

        if (
            isinstance(func, ast.Attribute)
            and name in _MUTATORS
            and _field_in_chain(func.value)
        ):
            self._hit("in_place", text)

        index = 1 if name in _SETTERS else None
        if isinstance(func, ast.Attribute) and name == "__setattr__":
            index = (
                1
                if isinstance(func.value, ast.Name) and func.value.id == "object"
                else 0
            )
        if index is not None and len(node.args) > index:
            value = _fold_str(node.args[index])
            if value in FIELDS:
                self._hit("setattr", text)
            elif value is None and mod.imports_agent:
                self._hit("setattr_dynamic", text)

        if name in mod.dml:
            if isinstance(func, ast.Name) or self._module_function(func):
                # update(Agent), sa.update(A), pg_insert(Agent)
                if mod.refers(first, "agent"):
                    self._hit(f"{mod.dml[name]}_statement", text)
                if mod.refers(first, "version"):
                    self._hit("version_write", text)
            elif isinstance(func, ast.Attribute):
                receiver = func.value
                if name == "update" and self._query_on(receiver, "agent"):
                    self._hit("query_update", text)
                elif mod.modelish(receiver, "agent") and not _field_in_chain(receiver):
                    # Agent.__table__.update(), agents.insert(), q.update()
                    self._hit(f"table_{name}", text)
                if mod.modelish(receiver, "version"):
                    self._hit("version_write", text)
        if name == "delete" and (
            (isinstance(func, ast.Name) and mod.refers(first, "version"))
            or (
                isinstance(func, ast.Attribute)
                and self._query_on(func.value, "version")
            )
        ):
            self._hit("version_write", text)

        # A literal versioned field on any update/insert, whatever the model.
        if (
            isinstance(func, ast.Attribute)
            and name in _VALUES
            and _literal_fields(node)
        ):
            if any(
                isinstance(n, ast.Call) and _call_name(n) in mod.dml
                for n in _chain(func.value)
            ):
                self._hit("values_field", text)

        if name in _BULK and (mod.imports_agent or mod.refers(first)):
            self._hit("bulk", text)
        if name == "bulk_insert" and mod.refers(first):  # op.bulk_insert(agents, rows)
            self._hit("bulk", text)
        if name == "merge" and isinstance(func, ast.Attribute) and first is not None:
            if mod.imports_agent or mod.refers(first):
                self._hit("merge", text)

        if isinstance(func, ast.Name) and func.id in mod.agent:
            self._hit("construct", f"{func.id}(...)")
        elif isinstance(func, ast.Attribute) and func.attr == "Agent":
            self._hit("construct", f"{ast.unparse(func)}(...)")
        elif isinstance(func, ast.Name) and func.id in mod.version:
            self._hit("version_write", f"{func.id}(...)")
        self.generic_visit(node)

    def _module_function(self, func: ast.AST) -> bool:
        """``sa.update`` / ``sqlalchemy.dialects.postgresql.insert``."""
        if not isinstance(func, ast.Attribute):
            return False
        while isinstance(func, ast.Attribute):
            func = func.value
        return isinstance(func, ast.Name) and func.id in self.mod.sa_modules

    def _query_on(self, receiver: ast.AST, kind: str) -> bool:
        return any(
            isinstance(n, ast.Call)
            and _call_name(n) in ("query", "with_entities")
            and any(self.mod.refers(a, kind) for a in n.args)
            for n in _chain(receiver)
        )

    def _check_sql(self, value: str) -> bool:
        match = _SQL_TABLE[0].search(value) or _SQL_TABLE[1].search(value)
        if match:
            # The patterns ignore case, so the captured name is compared
            # case-insensitively too: ``UPDATE AGENT_VERSIONS`` is a version write.
            kind = (
                "sql_version"
                if match.group("table").casefold() == _VERSION_TABLE
                else "sql_agents"
            )
        elif _SQL_VERSION_DELETE.search(value):
            kind = "sql_version"
        elif _SQL_SET_FIELD.search(value):
            kind = "sql_set_field"
        else:
            return False
        self._hit(kind, " ".join(value.split())[:120])
        return True

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and id(node) not in self.docstrings:
            self._check_sql(node.value)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        value = _fold_str(node)
        if value is None or not self._check_sql(value):
            self.generic_visit(node)  # otherwise do not report the parts again

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        folded = _fold_str(node) or ""
        if not self._check_sql(folded) and _SQL_PLACEHOLDER.search(folded):
            values = [v.value for v in node.values if isinstance(v, ast.FormattedValue)]
            if any(self.mod.refers(v) for v in values):
                self._hit("sql_agents", " ".join(folded.split())[:120])
        for value in node.values:
            if isinstance(value, ast.FormattedValue):
                self.visit(value)


def scan_source(label: str, source: str, package: str = "") -> list[Key]:
    tree = ast.parse(source)
    scanner = _Scanner(label, tree, package)
    scanner.visit(tree)
    return scanner.hits


def scan_tree(root: Path, prefix: str = "", exclude: tuple[str, ...] = ()) -> list[Key]:
    hits: list[Key] = []
    for path in sorted(root.rglob("*.py")):
        label = path.relative_to(root).as_posix()
        if any(label.startswith(e) for e in exclude):
            continue
        parts = path.relative_to(root).parts[:-1]
        package = ".".join([prefix, *parts] if prefix else parts)
        hits.extend(scan_source(label, path.read_text(encoding="utf-8"), package))
    return sorted(hits)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _assert_matches(
    hits: list[Key],
    allowed: list[tuple[Key, str]],
    tree: str,
    how_to_fix: str = HOW_TO_FIX,
) -> None:
    found, listed = Counter(hits), Counter(key for key, _ in allowed)
    lines = [
        f"  new writer:  {' :: '.join(k)}" for k in sorted((found - listed).elements())
    ]
    lines += [
        f"  stale entry: {' :: '.join(k)}" for k in sorted((listed - found).elements())
    ]
    assert not lines, (
        f"Writers of versioned agent fields under {tree} differ from the allowlist "
        "(file :: function :: kind :: target):\n" + "\n".join(lines) + "\n" + how_to_fix
    )


def test_src_writers_match_allowlist():
    hits = scan_tree(SRC, "xagent", ("migrations/versions/",))
    _assert_matches(hits, parse_allowlist(SRC_ALLOWED), "src/xagent")


def test_migration_writers_match_allowlist():
    hits = scan_tree(MIGRATIONS, "xagent.migrations.versions")
    allowed = parse_allowlist(MIGRATIONS_ALLOWED, categorized=True)
    _assert_matches(
        hits, allowed, "src/xagent/migrations/versions", HOW_TO_FIX_MIGRATION
    )


def test_scripts_writers_match_allowlist():
    _assert_matches(scan_tree(SCRIPTS), parse_allowlist(SCRIPTS_ALLOWED), "scripts")


def test_allowlist_counts_each_occurrence():
    key = ("a.py", "f", "construct", "Agent(...)")
    _assert_matches([key], [(key, "reason")], "sample")
    with pytest.raises(AssertionError, match="new writer"):
        _assert_matches([key, key], [(key, "reason")], "sample")


def _revisions(path: Path) -> tuple[str, tuple[str, ...]]:
    """``revision`` and its parents (``down_revision`` and ``depends_on``).

    Fails unless all three are string literals (or tuples of them, or
    ``None``), possibly through a constant assigned earlier in the file."""
    env: dict[str, object] = {}
    unknown = object()

    def value_of(node: ast.expr) -> object:
        if isinstance(node, ast.Name):
            return env.get(node.id, unknown)
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(value_of(e) for e in node.elts)
        try:
            return ast.literal_eval(node)
        except ValueError:
            return unknown

    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        target = (
            node.targets[0]
            if isinstance(node, ast.Assign)
            else getattr(node, "target", None)
        )
        if isinstance(target, ast.Name) and getattr(node, "value", None) is not None:
            env[target.id] = value_of(node.value)
    revision, parents = env.get("revision"), []
    for name in ("down_revision", "depends_on"):
        value = env.get(name)
        if isinstance(value, tuple):
            parents.extend(value)
        elif value is not None:
            parents.append(value)  # a string, or ``unknown``
    assert isinstance(revision, str) and all(isinstance(p, str) for p in parents), (
        f"{path.name}: revision, down_revision and depends_on must be string literals "
        "(or tuples of them, or None) so that this test can tell whether the "
        "migration ran before agent_versions existed. Write them as literals."
    )
    return revision, tuple(parents)


def exempt_migrations(directory: Path) -> set[str]:
    """Files that ran before agent_versions existed: the ancestors of
    VERSIONS_REVISION, reached by walking its parents back. A branch forked off
    earlier and merged later is not an ancestor, so it is not exempt."""
    files = {}
    for path in directory.glob("*.py"):
        revision, parents = _revisions(path)
        files[revision] = (path.name, parents)
    assert VERSIONS_REVISION in files, f"{VERSIONS_REVISION} not found"
    exempt, pending = set(), list(files[VERSIONS_REVISION][1])
    while pending:
        revision = pending.pop()
        if revision in files and files[revision][0] not in exempt:
            exempt.add(files[revision][0])
            pending.extend(files[revision][1])
    return exempt


# Kinds whose target names a versioned field, so the write cannot be 'other'.
_FIELD_KINDS = frozenset(
    "attr_store item_store in_place setattr values_field sql_set_field".split()
)


def check_pairing(allowed: list[tuple[Key, str]], exempt: set[str]) -> list[str]:
    """Problems with the categories of migration allowlist entries."""
    problems = []
    versions_files = {key[0] for key, category in allowed if category == "versions"}
    for key, category in sorted(allowed):
        where = " :: ".join((category, *key))
        names_field = key[2] in _FIELD_KINDS or (
            key[2] == "sql_agents" and _SQL_SET_FIELD.search(key[3])
        )
        if category not in CATEGORIES:
            problems.append(f"{where}: unknown category")
        elif (category == "predates") != (key[0] in exempt):
            problems.append(
                f"{where}: 'predates' is for, and only for, ancestors of {VERSIONS_REVISION}"
            )
        elif (category == "versions") != (key[2] in ("version_write", "sql_version")):
            problems.append(
                f"{where}: 'versions' is the category of agent_versions writes only"
            )
        elif category == "other" and names_field:
            problems.append(
                f"{where}: names a versioned field, so it cannot be 'other'"
            )
        elif category == "paired" and key[0] not in versions_files:
            problems.append(
                f"{where}: rewrites a versioned agents field but the same migration does "
                "not rewrite agent_versions.content. In this migration, apply the same "
                "transformation to the field inside agent_versions.content (read the "
                "rows in batches, rewrite the JSON, write them back), or register the "
                "entry as 'content' if it changes what the field refers to rather than "
                "how it is written."
            )
    return problems


def test_migration_writes_to_agents_are_paired():
    allowed = parse_allowlist(MIGRATIONS_ALLOWED, categorized=True)
    problems = check_pairing(allowed, exempt_migrations(MIGRATIONS))
    assert not problems, "Migration allowlist categories are wrong:\n  " + "\n  ".join(
        problems
    )


def test_pairing_rule_rejects_an_unpaired_rewrite():
    write = ("20991231_x.py", "upgrade", "values_field", "t")
    version = ("20991231_x.py", "upgrade", "sql_version", "u")
    assert check_pairing([(write, "paired")], set())
    assert not check_pairing([(write, "paired"), (version, "versions")], set())
    assert not check_pairing([(write, "content")], set())
    assert check_pairing([(write, "predates")], set())
    assert check_pairing([(write, "other")], set())


def test_pairing_accepts_a_scanned_migration_with_uppercase_history_table(tmp_path):
    (tmp_path / "20991231_x.py").write_text(
        "from alembic import op\n"
        "def upgrade():\n"
        "    op.execute(\"UPDATE agents SET skills = REPLACE(skills, 'a', 'b')\")\n"
        "    op.execute(\n"
        "        \"UPDATE AGENT_VERSIONS SET content = REPLACE(content, 'a', 'b')\"\n"
        "    )\n"
    )
    hits = scan_tree(tmp_path)
    assert len(hits) == 2
    allowed = [
        (key, "versions" if key[2] == "sql_version" else "paired") for key in hits
    ]
    assert not check_pairing(allowed, set())


def test_exemption_covers_only_ancestors(tmp_path):
    def migration(name: str, body: str) -> None:
        (tmp_path / name).write_text(body)

    migration("a.py", "revision = 'a'\ndown_revision = None\n")
    migration("d.py", "revision = 'd'\ndown_revision = None\n")
    migration(
        "v.py",
        f"revision = {VERSIONS_REVISION!r}\ndown_revision = 'a'\ndepends_on = 'd'\n",
    )
    # Forked off before agent_versions and merged after it.
    migration("b.py", "revision = 'b'\ndown_revision = 'a'\n")
    migration("m.py", f"revision = 'm'\ndown_revision = ({VERSIONS_REVISION!r}, 'b')\n")
    exempt = exempt_migrations(tmp_path)
    assert exempt == {"a.py", "d.py"}
    assert check_pairing(
        [(("b.py", "upgrade", "values_field", "t"), "predates")], exempt
    )

    migration(
        "c.py", "from elsewhere import HEAD\nrevision = 'c'\ndown_revision = HEAD\n"
    )
    with pytest.raises(AssertionError, match="Write them as literals"):
        exempt_migrations(tmp_path)


# One sample per recognized kind of writer: "kind :: source", on one line.
_SAMPLES = """
attr_store :: def f(a, v): a.instructions = v
attr_store :: def f(a, v): a.skills += [v]
attr_store :: def f(a): del a.models
item_store :: def f(a, v): a.models["general"] = v
in_place :: def f(a, v): a.knowledge_bases.append(v)
setattr :: def f(a, v): setattr(a, "suggested_prompts", v)
setattr :: def f(a, v): object.__setattr__(a, "execution_mode", v)
setattr :: def f(a): flag_modified(a, "skills")
setattr :: def f(state, v): set_committed_value(state, "models", v)
setattr_dynamic :: def f(a, k, v): {A}setattr(a, k, v)
dict_store :: def f(a, k, v): {A}a.__dict__[k] = v
update_statement :: def f(db, rows): {A}from sqlalchemy import update; db.execute(update(Agent), rows)
update_statement :: def f(db): import sqlalchemy as sa; from xagent.web.models import Agent as A; db.execute(sa.update(A))
update_statement :: def f(db): from sqlalchemy import update; M = getattr(importlib.import_module("xagent.web.models.agent"), "Agent"); db.execute(update(M))
insert_statement :: def f(db): {A}from sqlalchemy.dialects.postgresql import insert as pg_insert; db.execute(pg_insert(Agent).values(id=1))
table_update :: def f(db): {A}db.execute(Agent.__table__.update())
table_update :: def f(conn): import sqlalchemy as sa; agents = sa.table("agents", sa.column("id")); conn.execute(agents.update())
table_insert :: def f(conn): import sqlalchemy as sa; agents = sa.table("agents", sa.column("id")); conn.execute(agents.insert())
query_update :: def f(db, v): {A}db.query(Agent).filter(Agent.id == 1).update({"models": v})
values_field :: def f(db, model, v): from sqlalchemy import update; db.execute(update(model).values(tool_categories=v))
values_field :: def f(model, v): from sqlalchemy.dialects.sqlite import insert; insert(model).on_conflict_do_update(set_={"instructions": v})
bulk :: def f(db, rows): {A}db.bulk_update_mappings(Agent, rows)
bulk :: def f(): from alembic import op; import sqlalchemy as sa; op.bulk_insert(sa.table("agents", sa.column("id")), [{"id": 1}])
merge :: def f(db, a): {A}db.merge(a)
construct :: def f(db): {A}db.add(Agent(user_id=1, name="x"))
sql_agents :: def f(db, v): db.execute('UPDATE "agents" SET name = :v', {"v": v})
sql_agents :: def f(db): db.execute("INSERT INTO agents (id) VALUES (1)")
sql_set_field :: def f(cur, t, v): cur.execute("UPDATE " + t + " SET knowledge_bases = ?", (v,))
sql_set_field :: def f(cur, t): cur.execute(f"update {t} set skills = ?")
version_write :: def f(db): from sqlalchemy import delete; from xagent.web.models.agent_version import AgentVersion; db.execute(delete(AgentVersion))
version_write :: def f(db): from xagent.web.models.agent_version import AgentVersion; db.add(AgentVersion(agent_id=1))
sql_version :: def f(db): db.execute("UPDATE agent_versions SET content = NULL")
sql_version :: def f(db): db.execute("UPDATE AGENT_VERSIONS SET content = NULL")
sql_version :: def f(db): db.execute("Insert Into Agent_Versions (id) VALUES (1)")
"""


@pytest.mark.parametrize(
    ("kind", "source"),
    [line.split(" :: ", 1) for line in _SAMPLES.strip().splitlines()],
)
def test_scanner_recognizes_each_kind_of_writer(kind, source):
    source = source.replace("{A}", "from xagent.web.models.agent import Agent; ")
    assert kind in {hit[2] for hit in scan_source("sample.py", source, "pkg")}


def test_scanner_ignores_unrelated_code():
    source = (
        "from sqlalchemy import update\n"
        "def f(o, k, v, db, Task):\n"
        "    setattr(o, k, v)\n"
        "    d = {}\n    d.update(x=1)\n"
        "    db.execute(update(Task).values(status='done'))\n"
        "    '''Update agents with care.'''\n"
        "    return o.instructions\n"
    )
    assert scan_source("other.py", source, "pkg") == []
