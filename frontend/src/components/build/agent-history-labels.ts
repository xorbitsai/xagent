import type { Translate } from "@/contexts/i18n-context"
import type { TranslationKey } from "@/i18n/translations"

/** Who made a recorded change, as the history and activity endpoints return it. */
export interface RecordedActor {
  actor_kind: string
  actor_user_id: number | null
  actor_source: string | null
}

// The versioned fields, in the order the server lists them.
export const VERSIONED_FIELDS = [
  "instructions",
  "execution_mode",
  "prompt_context_fields",
  "suggested_prompts",
  "skills",
  "models",
  "knowledge_bases",
  "tool_categories",
  "tool_choice",
  "reasoning_effort",
] as const

export type VersionedField = (typeof VERSIONED_FIELDS)[number]

const FIELD_KEYS: Record<VersionedField, TranslationKey> = {
  instructions: "builds.editor.history.fields.instructions",
  execution_mode: "builds.editor.history.fields.executionMode",
  prompt_context_fields: "builds.editor.history.fields.promptContextFields",
  suggested_prompts: "builds.editor.history.fields.suggestedPrompts",
  skills: "builds.editor.history.fields.skills",
  models: "builds.editor.history.fields.models",
  knowledge_bases: "builds.editor.history.fields.knowledgeBases",
  tool_categories: "builds.editor.history.fields.toolCategories",
  tool_choice: "builds.editor.history.fields.toolChoice",
  reasoning_effort: "builds.editor.history.fields.reasoningEffort",
}

// The slots of an agent's `models` (`AGENT_MODEL_KEYS` in
// src/xagent/core/tools/adapters/vibe/agent_model_resolution.py), labelled as
// the builder's model selectors are.
export const MODEL_SLOT_KEYS: Record<string, TranslationKey> = {
  general: "builds.configForm.model.types.general",
  small_fast: "builds.configForm.model.types.smallFast",
  visual: "builds.configForm.model.types.visual",
  compact: "builds.configForm.model.types.compact",
}

const KIND_KEYS: Record<string, TranslationKey> = {
  create: "builds.editor.history.kinds.create",
  initial: "builds.editor.history.kinds.initial",
  save: "builds.editor.history.kinds.save",
  untracked: "builds.editor.history.kinds.untracked",
  rollback: "builds.editor.history.kinds.rollback",
}

const SOURCE_KEYS: Record<string, TranslationKey> = {
  web: "builds.editor.history.sources.web",
  builder_tool: "builds.editor.history.sources.builderTool",
  import: "builds.editor.history.sources.import",
  v1: "builds.editor.history.sources.api",
  baseline: "builds.editor.history.sources.system",
  workforce_prompt: "builds.editor.history.sources.workforcePrompt",
  workforce_template: "builds.editor.history.sources.workforceTemplate",
}

const ACTION_KEYS: Record<string, TranslationKey> = {
  save: "builds.editor.activity.actions.save",
  system_rewrite: "builds.editor.activity.actions.systemRewrite",
  untracked_detected: "builds.editor.activity.actions.untrackedDetected",
  create: "builds.editor.activity.actions.create",
  rename: "builds.editor.activity.actions.rename",
  avatar: "builds.editor.activity.actions.avatar",
  visibility: "builds.editor.activity.actions.visibility",
  delete: "builds.editor.activity.actions.delete",
  promote_team: "builds.editor.activity.actions.promoteTeam",
  demote_personal: "builds.editor.activity.actions.demotePersonal",
  publish: "builds.editor.activity.actions.publish",
  unpublish: "builds.editor.activity.actions.unpublish",
  rollback: "builds.editor.activity.actions.rollback",
}

export function fieldLabel(t: Translate, field: string): string {
  const key = FIELD_KEYS[field as VersionedField]
  return key ? t(key) : field
}

/** Label of a model slot; a slot it does not know shows its name. */
export function modelSlotLabel(t: Translate, slot: string): string {
  return Object.hasOwn(MODEL_SLOT_KEYS, slot) ? t(MODEL_SLOT_KEYS[slot]) : slot
}

export function kindLabel(t: Translate, kind: string): string {
  const key = KIND_KEYS[kind]
  return key ? t(key) : kind
}

export function actionLabel(t: Translate, action: string): string {
  const key = ACTION_KEYS[action]
  return key ? t(key) : action
}

/** "Who" of a recorded change; ``currentUserId`` turns the viewer into "You". */
export function actorLabel(
  t: Translate,
  actor: RecordedActor,
  currentUserId?: string | number | null,
): string {
  const userId = actor.actor_user_id
  const isViewer = userId !== null && currentUserId != null && String(userId) === String(currentUserId)
  switch (actor.actor_kind) {
    case "user":
      if (isViewer) return t("builds.editor.history.actors.you")
      return userId === null
        ? t("builds.editor.history.actors.deletedUser")
        : t("builds.editor.history.actors.user", { id: userId })
    case "api_key":
      if (isViewer) return t("builds.editor.history.actors.youWithKey")
      return userId === null
        ? t("builds.editor.history.actors.deletedUser")
        : t("builds.editor.history.actors.userWithKey", { id: userId })
    case "workspace_key":
      return t("builds.editor.history.actors.workspaceKey")
    case "system":
      return t("builds.editor.history.actors.system")
    default:
      return t("builds.editor.history.actors.unspecified")
  }
}

/** "Through which entry point" of a recorded change, or ``null`` when unknown. */
export function sourceLabel(t: Translate, actor: RecordedActor): string | null {
  const source = actor.actor_source
  if (!source) return null
  const key = SOURCE_KEYS[source]
  if (key) return t(key)
  return actor.actor_kind === "system" ? t("builds.editor.history.sources.system") : source
}
