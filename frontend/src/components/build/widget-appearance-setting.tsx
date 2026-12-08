"use client"

import React, { useEffect, useId, useRef, useState } from "react"
import { ImageIcon, MessageCircle } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import { toast } from "@/components/ui/sonner"
import { useI18n } from "@/contexts/i18n-context"
import {
  EMPTY_WIDGET_APPEARANCE,
  WidgetAppearanceRequestError,
  type WidgetAppearance,
} from "@/lib/agent-widget-config"
import { getApiUrl, resolveAgentLogoUrl } from "@/lib/utils"

export const WELCOME_MESSAGE_MAX_LENGTH = 500
export const IMAGE_MAX_BYTES = 1024 * 1024
const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"]
const HEX_COLOR = /^#[0-9a-fA-F]{6}$/

// The widget's own defaults, shown when a color is left empty.
const DEFAULT_LAUNCHER_COLOR = "#000000"
const DEFAULT_LAUNCHER_ICON_COLOR = "#ffffff"
const DEFAULT_HEADER_COLOR = "#ffffff"

type ColorField = "launcher_color" | "launcher_icon_color" | "header_color"
type ImageField = "launcher_icon_url" | "header_logo_url"

interface WidgetAppearanceSettingProps {
  // The agent's (or workforce's) own name and logo, which the widget shows
  // when no header logo is set.
  agentName: string
  agentLogoUrl?: string | null
  load: () => Promise<WidgetAppearance>
  save: (appearance: WidgetAppearance) => Promise<WidgetAppearance>
  upload: (file: File) => Promise<string>
}

type LoadState =
  | { status: "loading" }
  | { status: "failed" }
  | { status: "ready" }

// The form keeps colors as typed; an empty one means the default.
type Draft = Omit<WidgetAppearance, ColorField | "welcome_message"> & {
  welcome_message: string
  launcher_color: string
  launcher_icon_color: string
  header_color: string
}

function toDraft(appearance: WidgetAppearance): Draft {
  return {
    ...appearance,
    welcome_message: appearance.welcome_message ?? "",
    launcher_color: appearance.launcher_color ?? "",
    launcher_icon_color: appearance.launcher_icon_color ?? "",
    header_color: appearance.header_color ?? "",
  }
}

function fromDraft(draft: Draft): WidgetAppearance {
  const color = (value: string) => (value.trim() ? value.trim().toLowerCase() : null)
  return {
    welcome_message: draft.welcome_message.trim() || null,
    launcher_color: color(draft.launcher_color),
    launcher_icon_color: color(draft.launcher_icon_color),
    header_color: color(draft.header_color),
    // The widget pulses only for an explicit "pulse"; null keeps it still.
    launcher_animation: draft.launcher_animation === "pulse" ? "pulse" : null,
    launcher_icon_url: draft.launcher_icon_url,
    header_logo_url: draft.header_logo_url,
  }
}

function sameAppearance(a: WidgetAppearance, b: WidgetAppearance) {
  return (Object.keys(EMPTY_WIDGET_APPEARANCE) as (keyof WidgetAppearance)[])
    .every((key) => (key === "launcher_animation"
      ? (a[key] === "pulse") === (b[key] === "pulse")
      : a[key] === b[key]))
}

function validColor(value: string) {
  return !value.trim() || HEX_COLOR.test(value.trim())
}

function channel(value: number) {
  const c = value / 255
  return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
}

// Black or white, whichever reads better on `hex`, as the widget picks it.
function readableTextColor(hex: string) {
  const value = parseInt(hex.slice(1), 16)
  const luminance = 0.2126 * channel((value >> 16) & 255)
    + 0.7152 * channel((value >> 8) & 255)
    + 0.0722 * channel(value & 255)
  return 1.05 / (luminance + 0.05) >= (luminance + 0.05) / 0.05 ? "#ffffff" : "#000000"
}

function imageSrc(path: string | null) {
  return path ? `${getApiUrl()}${path}` : null
}

// The server counts the welcome message in code points (Python len), not
// UTF-16 units, so an emoji counts once.
function codePointLength(value: string) {
  return [...value].length
}

// The server's own message when it sent one as text; otherwise the localized
// fallback, so a validation list, an error page or a network failure is not
// shown in English.
function failureMessage(error: unknown, fallback: string) {
  return error instanceof WidgetAppearanceRequestError && error.serverMessage
    ? error.serverMessage
    : fallback
}

/**
 * The owner's settings for how the embedded chat widget looks: the welcome
 * message, the launcher and header colors, the launcher animation and the two
 * images, with a preview. Nothing changes for visitors until Save; images are
 * uploaded when picked and only used once saved.
 */
export function WidgetAppearanceSetting({
  agentName,
  agentLogoUrl = null,
  load,
  save,
  upload,
}: WidgetAppearanceSettingProps) {
  const { t } = useI18n()
  const id = useId()
  const [state, setState] = useState<LoadState>({ status: "loading" })
  const [attempt, setAttempt] = useState(0)
  const [saved, setSaved] = useState<WidgetAppearance>(EMPTY_WIDGET_APPEARANCE)
  const [draft, setDraft] = useState<Draft>(toDraft(EMPTY_WIDGET_APPEARANCE))
  const [isSaving, setIsSaving] = useState(false)
  const [uploading, setUploading] = useState<ImageField | null>(null)
  const [agentLogoFailed, setAgentLogoFailed] = useState(false)
  const loadRef = useRef(load)
  const mountedRef = useRef(true)

  useEffect(() => {
    loadRef.current = load
  }, [load])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    setState({ status: "loading" })
    void (async () => {
      try {
        const appearance = await loadRef.current()
        if (cancelled) return
        setSaved(appearance)
        setDraft(toDraft(appearance))
        setState({ status: "ready" })
      } catch (error) {
        if (cancelled) return
        console.error(error)
        setState({ status: "failed" })
      }
    })()
    return () => {
      cancelled = true
    }
  }, [attempt])

  const ready = state.status === "ready"
  const busy = !ready || isSaving || uploading !== null
  const colorsValid = validColor(draft.launcher_color)
    && validColor(draft.launcher_icon_color)
    && validColor(draft.header_color)
  const welcomeLength = codePointLength(draft.welcome_message.trim())
  const welcomeValid = welcomeLength <= WELCOME_MESSAGE_MAX_LENGTH
  const next = fromDraft(draft)
  const dirty = ready && !sameAppearance(next, saved)
  const isDefault = sameAppearance(next, EMPTY_WIDGET_APPEARANCE)

  const update = (changes: Partial<Draft>) => setDraft((current) => ({ ...current, ...changes }))

  const handleSave = async () => {
    setIsSaving(true)
    try {
      const appearance = await save(next)
      if (!mountedRef.current) return
      setSaved(appearance)
      setDraft(toDraft(appearance))
      toast.success(t("widget_appearance_setting.saved"))
    } catch (error) {
      if (!mountedRef.current) return
      console.error(error)
      toast.error(failureMessage(error, t("widget_appearance_setting.save_failed")))
    } finally {
      if (mountedRef.current) setIsSaving(false)
    }
  }

  const handleImage = async (field: ImageField, file: File | undefined) => {
    if (!file) return
    // Some platforms report no type for a valid image; the server checks the
    // bytes, so only a type that is known to be wrong is refused here.
    if (file.type && !IMAGE_TYPES.includes(file.type)) {
      toast.error(t("widget_appearance_setting.image_type"))
      return
    }
    if (file.size > IMAGE_MAX_BYTES) {
      toast.error(t("widget_appearance_setting.image_too_large"))
      return
    }
    setUploading(field)
    try {
      const url = await upload(file)
      if (!mountedRef.current) return
      update({ [field]: url })
    } catch (error) {
      if (!mountedRef.current) return
      console.error(error)
      toast.error(failureMessage(error, t("widget_appearance_setting.upload_failed")))
    } finally {
      if (mountedRef.current) setUploading(null)
    }
  }

  const colorRow = (field: ColorField, label: string, fallback: string) => {
    const value = draft[field]
    const valid = validColor(value)
    const inputId = `${id}-${field}`
    return (
      <div className="space-y-1">
        <Label htmlFor={inputId}>{label}</Label>
        <div className="flex items-center gap-2">
          <input
            type="color"
            aria-label={t("widget_appearance_setting.pick_color", { name: label })}
            value={HEX_COLOR.test(value.trim()) ? value.trim().toLowerCase() : fallback}
            onChange={(event) => update({ [field]: event.target.value })}
            disabled={busy}
            className="h-9 w-10 shrink-0 cursor-pointer rounded border bg-transparent p-1 disabled:cursor-not-allowed"
          />
          <Input
            id={inputId}
            value={value}
            placeholder={t("widget_appearance_setting.default_placeholder")}
            onChange={(event) => update({ [field]: event.target.value })}
            disabled={busy}
            aria-invalid={!valid}
            className="w-28 shrink-0 font-mono"
          />
          {value && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              aria-label={t("widget_appearance_setting.use_default_for", { name: label })}
              onClick={() => update({ [field]: "" })}
              disabled={busy}
            >
              {t("widget_appearance_setting.use_default")}
            </Button>
          )}
        </div>
        {!valid && (
          <p className="text-xs text-destructive">{t("widget_appearance_setting.color_invalid")}</p>
        )}
      </div>
    )
  }

  const imageRow = (field: ImageField, label: string, hint: string) => {
    const src = imageSrc(draft[field])
    const inputId = `${id}-${field}`
    return (
      <div className="space-y-1">
        <Label htmlFor={inputId}>{label}</Label>
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center overflow-hidden rounded-full border bg-muted">
            {src ? (
              <img src={src} alt="" className="h-full w-full object-cover" />
            ) : (
              <ImageIcon className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
            )}
          </div>
          <Input
            id={inputId}
            type="file"
            accept={IMAGE_TYPES.join(",")}
            disabled={busy}
            onChange={(event) => {
              const file = event.target.files?.[0]
              event.target.value = ""
              void handleImage(field, file)
            }}
            className="min-w-0 max-w-xs flex-1"
          />
          {draft[field] && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              aria-label={t("widget_appearance_setting.remove_image_for", { name: label })}
              onClick={() => update({ [field]: null })}
              disabled={busy}
            >
              {t("widget_appearance_setting.remove_image")}
            </Button>
          )}
        </div>
        <p className="text-xs text-muted-foreground">
          {uploading === field ? t("widget_appearance_setting.uploading") : hint}
        </p>
        {draft[field] !== saved[field] && draft[field] && (
          <p className="text-xs text-muted-foreground">{t("widget_appearance_setting.image_unsaved")}</p>
        )}
      </div>
    )
  }

  const launcherColor = HEX_COLOR.test(draft.launcher_color.trim()) ? draft.launcher_color.trim() : DEFAULT_LAUNCHER_COLOR
  const launcherIconColor = HEX_COLOR.test(draft.launcher_icon_color.trim())
    ? draft.launcher_icon_color.trim()
    : DEFAULT_LAUNCHER_ICON_COLOR
  const headerColor = HEX_COLOR.test(draft.header_color.trim()) ? draft.header_color.trim() : null
  const launcherIconSrc = imageSrc(draft.launcher_icon_url)
  // As the widget does: the header logo, else the agent's own logo.
  const agentLogoSrc = agentLogoFailed ? null : resolveAgentLogoUrl(agentLogoUrl, getApiUrl())
  const headerLogoSrc = imageSrc(draft.header_logo_url) ?? agentLogoSrc

  return (
    <div className="space-y-4 rounded-lg border p-4">
      <div className="space-y-0.5">
        <Label className="text-base">{t("widget_appearance_setting.title")}</Label>
        <div className="text-sm text-muted-foreground">{t("widget_appearance_setting.description")}</div>
      </div>

      {state.status === "loading" && (
        <div className="text-sm text-muted-foreground">{t("widget_appearance_setting.loading")}</div>
      )}
      {state.status === "failed" && (
        <div className="flex items-center gap-2 text-sm text-destructive">
          <span>{t("widget_appearance_setting.load_failed")}</span>
          <Button variant="outline" size="sm" onClick={() => setAttempt((value) => value + 1)}>
            {t("widget_appearance_setting.retry")}
          </Button>
        </div>
      )}

      {ready && (
        // One column at any width: the form sits in narrow dialogs, and a
        // viewport breakpoint cannot tell how wide its container is.
        <div className="space-y-6">
          <div className="space-y-4">
            <div className="space-y-1">
              <Label htmlFor={`${id}-welcome`}>{t("widget_appearance_setting.welcome_message")}</Label>
              <Textarea
                id={`${id}-welcome`}
                value={draft.welcome_message}
                placeholder={t("widgetChat.messages.welcome")}
                onChange={(event) => update({ welcome_message: event.target.value })}
                disabled={busy}
                aria-invalid={!welcomeValid}
                rows={3}
              />
              <p className="text-xs text-muted-foreground">
                {t("widget_appearance_setting.welcome_message_hint", {
                  count: welcomeLength,
                  max: WELCOME_MESSAGE_MAX_LENGTH,
                })}
              </p>
              {!welcomeValid && (
                <p className="text-xs text-destructive">
                  {t("widget_appearance_setting.welcome_message_too_long", { max: WELCOME_MESSAGE_MAX_LENGTH })}
                </p>
              )}
            </div>

            {colorRow("launcher_color", t("widget_appearance_setting.launcher_color"), DEFAULT_LAUNCHER_COLOR)}
            {colorRow("launcher_icon_color", t("widget_appearance_setting.launcher_icon_color"), DEFAULT_LAUNCHER_ICON_COLOR)}
            {imageRow(
              "launcher_icon_url",
              t("widget_appearance_setting.launcher_icon"),
              t("widget_appearance_setting.launcher_icon_hint"),
            )}
            <div className="flex items-center justify-between gap-4">
              <Label htmlFor={`${id}-pulse`}>{t("widget_appearance_setting.launcher_pulse")}</Label>
              <Switch
                id={`${id}-pulse`}
                checked={draft.launcher_animation === "pulse"}
                onCheckedChange={(checked) => update({ launcher_animation: checked ? "pulse" : null })}
                disabled={busy}
              />
            </div>

            {colorRow("header_color", t("widget_appearance_setting.header_color"), DEFAULT_HEADER_COLOR)}
            {imageRow(
              "header_logo_url",
              t("widget_appearance_setting.header_logo"),
              t("widget_appearance_setting.header_logo_hint"),
            )}

          </div>

          <div className="max-w-sm space-y-2" aria-label={t("widget_appearance_setting.preview")} role="group">
            <div className="text-xs font-medium text-muted-foreground">{t("widget_appearance_setting.preview")}</div>
            <div className="overflow-hidden rounded-lg border bg-background shadow-sm" data-testid="appearance-preview">
              <div
                className={headerColor ? "flex items-center gap-2 px-3 py-2" : "flex items-center gap-2 border-b bg-card px-3 py-2"}
                style={headerColor ? { backgroundColor: headerColor, color: readableTextColor(headerColor) } : undefined}
                data-testid="preview-header"
              >
                <div className="flex h-6 w-6 shrink-0 items-center justify-center overflow-hidden rounded-full bg-primary/10">
                  {headerLogoSrc && (
                    <img
                      src={headerLogoSrc}
                      alt=""
                      className="h-full w-full object-cover"
                      onError={headerLogoSrc === agentLogoSrc ? () => setAgentLogoFailed(true) : undefined}
                    />
                  )}
                </div>
                <span className="truncate text-xs font-semibold" data-testid="preview-agent-name">{agentName}</span>
              </div>
              <div className="space-y-2 p-3">
                <div
                  className="w-fit max-w-full whitespace-pre-wrap break-words rounded-2xl rounded-tl-sm bg-muted px-3 py-2 text-xs"
                  data-testid="preview-welcome"
                >
                  {draft.welcome_message.trim() || t("widgetChat.messages.welcome")}
                </div>
              </div>
            </div>
            <div className="flex justify-end">
              <div
                className="flex h-12 w-12 items-center justify-center overflow-hidden rounded-full shadow-md"
                style={{
                  backgroundColor: launcherColor,
                  color: launcherIconColor,
                  boxShadow: draft.launcher_animation === "pulse" ? `0 0 0 6px ${launcherColor}33` : undefined,
                }}
                data-testid="preview-launcher"
              >
                {launcherIconSrc ? (
                  <img src={launcherIconSrc} alt="" className="h-full w-full object-cover" />
                ) : (
                  <MessageCircle className="h-6 w-6" aria-hidden="true" />
                )}
              </div>
            </div>
          </div>

          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <Button type="button" onClick={() => void handleSave()} disabled={busy || !dirty || !colorsValid || !welcomeValid}>
                {isSaving ? t("widget_appearance_setting.saving") : t("widget_appearance_setting.save")}
              </Button>
              <Button
                type="button"
                variant="outline"
                onClick={() => setDraft(toDraft(EMPTY_WIDGET_APPEARANCE))}
                disabled={busy || isDefault}
              >
                {t("widget_appearance_setting.reset")}
              </Button>
              {dirty && (
                <span className="text-xs text-muted-foreground">{t("widget_appearance_setting.unsaved")}</span>
              )}
            </div>
            <p className="text-xs text-muted-foreground">{t("widget_appearance_setting.refresh_note")}</p>
          </div>
        </div>
      )}
    </div>
  )
}
