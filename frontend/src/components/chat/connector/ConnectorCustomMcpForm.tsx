import React, { useEffect, useId, useRef, useState } from "react"
import { useI18n } from "@/contexts/i18n-context"
import type { TranslationKey } from "@/i18n/translations"
import {
  listCustomMcpOAuthTools, saveCustomMcpOAuth, saveCustomMcpServer, startCustomMcpOAuth, testCustomMcpServer,
} from "@/lib/connector-connect"
import { openMcpServerOAuthPopup } from "@/lib/oauth-connect"
import type {
  ConnectorConnectResult, ConnectorErrorCode, CustomMcpAuth, CustomMcpOAuthStartResult, CustomMcpServerInput, CustomMcpTestResult,
  CustomMcpTool,
} from "@/lib/page-extension-contracts"
import { LockIcon } from "./ConnectorConnectedBody"

// "oauth" has no credential to type: the user signs in at the server, in a popup.
type AuthType = CustomMcpAuth["type"] | "oauth"
type TestState = "idle" | "testing" | "ok" | "failed"

const ERROR_KEYS: Record<ConnectorErrorCode, TranslationKey> = {
  auth_failed: "connector.connect.errorAuthFailed",
  unreachable: "connector.connect.errorUnreachable",
  timeout: "connector.connect.errorTimeout",
  no_tools: "connector.connect.errorNoTools",
  invalid_field: "connector.connect.errorInvalidField",
  oauth_unsupported: "connector.connect.errorOauthUnsupported",
  oauth_incomplete: "connector.connect.errorOauthIncomplete",
}
const INPUT =
  "w-full rounded-[10px] border border-[#E7E7EC] bg-white px-[11px] py-[9px] text-[14px] text-[#1A1A1F] outline-none placeholder:text-[#6E6E7A] focus:border-[#BFC6FA] focus:shadow-[0_0_0_3px_#EEF1FE]"
// RFC 7230 token: what a header name may be made of.
const HEADER_TOKEN = /^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/
const LABEL = "grid gap-[5px] text-[12px] font-[550] text-[#3D3D46]"
const BUTTON = "inline-flex items-center justify-center gap-[7px] rounded-[10px] px-[15px] py-[9px] text-[13px] font-[600] disabled:opacity-60"

/** The host of an https address without embedded credentials, or null when it is not one. */

export function serverHost(value: string): string | null {
  try {
    const url = new URL(value.trim())
    return url.protocol === "https:" && url.host && !url.username && !url.password ? url.host : null
  } catch {
    return null
  }
}

interface Props {
  /** Name of the agent the server is added to; null when the host did not say. */
  agentName: string | null
  /** The card cannot act right now (busy, or the task is not waiting on it). */
  locked: boolean
  /** Called when the user starts a save, so a late state restore cannot overwrite it. */
  onActed: () => void
  onUnavailable: () => void
  onSaved: (result: ConnectorConnectResult) => void
  onSaveFailed: (code: ConnectorErrorCode | null) => void
  /** The user changed the input or started a test: a failure shown for the last save no longer applies. */
  onEdited: () => void
  onSkip: () => void
  interactionId: string
  saving: boolean
  skipError: boolean
}

/**
 * Form of a `custom_mcp` card. The server address and credentials are only what
 * the user types here: nothing is prefilled from the model, a tool or the
 * card payload.
 */
export function ConnectorCustomMcpForm({
  agentName, locked, onActed, onUnavailable, onSaved, onSaveFailed, onEdited, onSkip, interactionId, saving, skipError,
}: Props) {
  const { t } = useI18n()
  const errorId = useId()
  const [url, setUrl] = useState("")
  const [authType, setAuthType] = useState<AuthType>("none")
  const [token, setToken] = useState("")
  const [headerName, setHeaderName] = useState("")
  const [headerValue, setHeaderValue] = useState("")
  const [testState, setTestState] = useState<TestState>("idle")
  const [testError, setTestError] = useState<ConnectorErrorCode | "generic" | "popup_blocked" | null>(null)
  // The backend's own reason a sign-in could not start, when it gave one.
  const [testMessage, setTestMessage] = useState<string | null>(null)
  // The provisional server the sign-in popup connected; the host checks it against the card.
  const [oauthServerId, setOauthServerId] = useState<number | null>(null)
  const [tools, setTools] = useState<CustomMcpTool[]>([])
  const [selected, setSelected] = useState<string[]>([])
  const [invalid, setInvalid] = useState(false)
  const mountedRef = useRef(true)
  // Bumped on every edit so the answer to an earlier test cannot apply to new input.
  const generationRef = useRef(0)
  useEffect(() => { mountedRef.current = true; return () => { mountedRef.current = false } }, [])

  const host = serverHost(url)
  const trimmedHeaderName = headerName.trim()
  const oauth = authType === "oauth"
  const auth: CustomMcpAuth | null =
    authType === "none" || oauth ? { type: "none" }
    : authType === "bearer" ? (token.trim() ? { type: "bearer", token: token.trim() } : null)
    : HEADER_TOKEN.test(trimmedHeaderName) && headerValue.trim() ? { type: "header", headerName: trimmedHeaderName, headerValue: headerValue.trim() } : null
  const input: CustomMcpServerInput | null = host && auth ? { url: url.trim(), auth } : null
  const stale = () => {
    generationRef.current += 1
    onEdited()
    setTestState("idle"); setTestError(null); setTestMessage(null); setOauthServerId(null); setTools([]); setSelected([])
  }
  const edit = (set: (v: string) => void) => (e: React.ChangeEvent<HTMLInputElement>) => {
    set(e.target.value)
    setInvalid(false)
    stale()
  }

  // Shows the tools a test or a sign-in listed; false when there is nothing to pick from.
  const show = (res: CustomMcpTestResult, generation: number): boolean => {
    if (!mountedRef.current || generation !== generationRef.current) return false
    if (res.state === "unavailable") { onUnavailable(); return false }
    if (res.state !== "ok" || res.tools.length === 0) {
      setTestError(res.state === "ok" ? "no_tools" : res.errorCode ?? "generic")
      setTestState("failed")
      return false
    }
    return true
  }

  // OAuth: the host prepares a provisional server, the popup signs the user in
  // at the server, and the host then lists the tools. The popup is only a hint:
  // the host decides whether a usable sign-in exists.
  const signIn = async () => {
    if (!host) { setInvalid(true); return }
    const generation = (generationRef.current += 1)
    const isCurrent = () => mountedRef.current && generation === generationRef.current
    onEdited()
    setTestState("testing"); setTestError(null); setTestMessage(null); setOauthServerId(null)
    try {
      const popup = await openMcpServerOAuthPopup<CustomMcpOAuthStartResult>({
        isCurrent,
        prepare: async () => {
          const res = await startCustomMcpOAuth(interactionId, { url: url.trim() })
          return res.state === "ok" && res.serverId !== null ? { serverId: res.serverId } : { rejected: res }
        },
      })
      if (!isCurrent()) return
      if (popup.popupBlocked) { setTestError("popup_blocked"); setTestState("failed"); return }
      if (popup.rejected?.state === "unavailable") { onUnavailable(); return }
      if (!popup.started || popup.serverId === undefined) {
        setTestError(popup.rejected?.state === "failed" && popup.rejected.errorCode ? popup.rejected.errorCode : "generic")
        setTestMessage(popup.message ?? null)
        setTestState("failed")
        return
      }
      const res = await listCustomMcpOAuthTools(interactionId, { serverId: popup.serverId })
      if (!show(res, generation)) return
      setOauthServerId(popup.serverId)
      listTools(res)
    } catch {
      if (!isCurrent()) return
      setTestError("generic"); setTestState("failed")
    }
  }

  const test = async () => {
    if (locked || testState === "testing") return
    if (oauth) { await signIn(); return }
    if (!input) { setInvalid(true); return }
    const generation = (generationRef.current += 1)
    onEdited()
    setTestState("testing"); setTestError(null)
    try {
      const res = await testCustomMcpServer(interactionId, input)
      if (!show(res, generation)) return
      listTools(res)
    } catch {
      if (!mountedRef.current || generation !== generationRef.current) return
      setTestError("generic"); setTestState("failed")
    }
  }

  const listTools = (res: CustomMcpTestResult) => {
    // A host need not have deduplicated: names are the checkbox keys.
    const seen = new Set<string>()
    const listed = res.tools.filter((tool) => {
      if (!tool.name.trim() || seen.has(tool.name)) return false
      seen.add(tool.name)
      return true
    })
    if (listed.length === 0) { setTestError("no_tools"); setTestState("failed"); return }
    setTools(listed)
    // The server's read-only hint is untrusted: it only pre-ticks a box.
    setSelected(listed.filter((tool) => tool.readOnlyHint).map((tool) => tool.name))
    setTestState("ok")
  }

  const toggle = (name: string) =>
    setSelected((cur) => (cur.includes(name) ? cur.filter((n) => n !== name) : [...cur, name]))

  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    if (locked) return
    if (!input || selected.length === 0) return
    if (oauth && oauthServerId === null) return
    onActed()
    // Only names the test listed, in the server's order.
    const allowedTools = tools.filter((tool) => selected.includes(tool.name)).map((tool) => tool.name)
    try {
      const res = oauth && oauthServerId !== null
        ? await saveCustomMcpOAuth(interactionId, { serverId: oauthServerId, allowedTools })
        : await saveCustomMcpServer(interactionId, { ...input, allowedTools })
      if (!mountedRef.current) return
      if (res.state === "unavailable") onUnavailable()
      else if (res.state === "connected") onSaved(res)
      else onSaveFailed(res.errorCode)
    } catch {
      if (mountedRef.current) onSaveFailed(null)
    }
  }

  const tested = testState === "ok"
  const canSave = tested && selected.length > 0
  const errorText = testError
    ? testError === "generic" && testMessage ? testMessage : t(testError === "generic" ? "connector.connect.errorGeneric" : testError === "popup_blocked" ? "connector.connect.nativePopupBlocked" : ERROR_KEYS[testError])
    : null
  const agent = agentName ?? ""

  return (
    <form autoComplete="off" onSubmit={submit} className="grid gap-[10px] rounded-[12px] border border-[#E7E7EC] bg-[#FAFAFA] p-[12px]">
      <label className={LABEL}>
        {t("connector.custom.urlLabel")}
        <input
          name="mcp_server_url"
          type="text"
          inputMode="url"
          placeholder="https://mcp.example.com/mcp"
          autoComplete="off"
          spellCheck={false}
          disabled={locked || testState === "testing"}
          value={url}
          aria-invalid={invalid && !host ? true : undefined}
          aria-describedby={invalid && !host ? `${errorId}-url` : undefined}
          onChange={edit(setUrl)}
          className={INPUT}
        />
      </label>
      {invalid && !host && <span id={`${errorId}-url`} role="alert" className="text-[11.5px] text-[#C0322E]">{t("connector.custom.urlInvalid")}</span>}

      <label className={LABEL}>
        {t("connector.custom.authLabel")}
        <select
          name="mcp_auth_type"
          disabled={locked || testState === "testing"}
          value={authType}
          onChange={(e) => { setAuthType(e.target.value as AuthType); setInvalid(false); stale() }}
          className={INPUT}
        >
          <option value="none">{t("connector.custom.authNone")}</option>
          <option value="bearer">{t("connector.custom.authBearer")}</option>
          <option value="header">{t("connector.custom.authHeader")}</option>
          <option value="oauth">{t("connector.custom.authOauth")}</option>
        </select>
      </label>
      {oauth && <span className="text-[11.5px] leading-[1.45] text-[#6B6B76]">{t("connector.custom.oauthNote")}</span>}
      {authType === "bearer" && (
        <label className={LABEL}>
          {t("connector.custom.tokenLabel")}
          <input
            name="mcp_bearer_token" type="password" autoComplete="new-password" spellCheck={false}
            disabled={locked} value={token} onChange={edit(setToken)} className={INPUT}
          />
        </label>
      )}
      {authType === "header" && (
        <>
          <label className={LABEL}>
            {t("connector.custom.headerNameLabel")}
            <input
              name="mcp_header_name" type="text" autoComplete="off" spellCheck={false} placeholder="X-Api-Key"
              disabled={locked} value={headerName} onChange={edit(setHeaderName)} className={INPUT}
            />
          </label>
          <label className={LABEL}>
            {t("connector.custom.headerValueLabel")}
            <input
              name="mcp_header_value" type="password" autoComplete="new-password" spellCheck={false}
              disabled={locked} value={headerValue} onChange={edit(setHeaderValue)} className={INPUT}
            />
          </label>
        </>
      )}
      {invalid && host && !auth && (
        <span role="alert" className="text-[11.5px] text-[#C0322E]">
          {authType === "header" && trimmedHeaderName && !HEADER_TOKEN.test(trimmedHeaderName) ? t("connector.custom.headerNameInvalid") : t("connector.connect.fieldRequired")}
        </span>
      )}

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button" disabled={locked || testState === "testing"} onClick={() => void test()}
          className={`${BUTTON} border border-[#BFC6FA] bg-white text-[#2536E0]`}
        >
          {testState === "testing"
            ? t(oauth ? "connector.custom.signingIn" : "connector.custom.testing")
            : t(oauth ? "connector.custom.signIn" : "connector.custom.test")}
        </button>
        {errorText && <span role="alert" className="text-[11.5px] text-[#C0322E]">{errorText}</span>}
      </div>

      {tested && (
        <fieldset className="m-0 grid gap-[6px] border-0 p-0" disabled={locked}>
          <legend className="mb-[2px] p-0 text-[12px] font-[650] text-[#3D3D46]">{t("connector.custom.toolsTitle", { count: tools.length })}</legend>
          {tools.map((tool) => (
            <label key={tool.name} className="flex items-start gap-2 rounded-[9px] border border-[#E7E7EC] bg-white px-[10px] py-[7px] text-[12.5px] text-[#3D3D46]">
              <input
                type="checkbox" className="mt-[3px]" checked={selected.includes(tool.name)} onChange={() => toggle(tool.name)}
              />
              <span className="min-w-0">
                <span className="block break-words font-[600]">{tool.name}</span>
                {tool.description && <span className="line-clamp-2 block break-words text-[12px] text-[#6B6B76]">{tool.description}</span>}
              </span>
            </label>
          ))}
          <span className="text-[11.5px] text-[#6B6B76]">{t("connector.custom.hintNote")}</span>
          {selected.length === 0 && <span role="alert" className="text-[11.5px] text-[#C0322E]">{t("connector.custom.pickOne")}</span>}
        </fieldset>
      )}

      {canSave && host && (
        <div className="grid gap-[4px] rounded-[10px] bg-white p-[10px] text-[12.5px] leading-[1.45] text-[#3D3D46]" data-testid="custom-mcp-summary">
          <b className="text-[12px] font-[650]">{t("connector.custom.summaryTitle", { host })}</b>
          <span>{t("connector.custom.summaryTools", { count: selected.length })}</span>
          <span>{agent ? t("connector.custom.summaryAgent", { agent }) : t("connector.custom.summaryAgentDefault")}</span>
          <span>{t("connector.custom.summaryPrivate")}</span>
          <span>{t("connector.custom.summaryOnlySelected")}</span>
        </div>
      )}

      <div className="flex items-start gap-[7px] text-[11.5px] leading-[1.45] text-[#6B6B76]">
        <LockIcon size={14} className="mt-[1px] shrink-0 basis-[14px] fill-none stroke-[#15804A] stroke-2 [stroke-linecap:round] [stroke-linejoin:round]" />
        <span>{t("connector.connect.lock")}</span>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="submit" disabled={locked || !canSave}
          className={`${BUTTON} bg-[#2536E0] text-white`}
        >
          {saving ? t("connector.connect.saving") : t("connector.connect.save")}
        </button>
        <button type="button" disabled={locked || testState === "testing"} onClick={onSkip} className="rounded-[9px] px-[11px] py-[8px] text-[12.5px] text-[#6B6B76] hover:bg-[#F5F5F7]">
          {t("connector.connect.skip")}
        </button>
      </div>
      {skipError && <p role="alert" className="m-0 text-[11.5px] text-[#C0322E]">{t("connector.connect.skipFailed")}</p>}
    </form>
  )
}
