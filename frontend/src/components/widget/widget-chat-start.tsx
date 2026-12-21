"use client"

import React, { useRef, useState } from "react"
import { Bot } from "lucide-react"
import {
  ChatInput,
  type ComposerAutoSendRequest,
} from "@/components/chat/ChatInput"
import { VoiceOrb } from "@/components/chat/voice-call-ui"
import { useI18n } from "@/contexts/i18n-context"
import { useVoiceCallView } from "@/contexts/voice-call-store"

type WidgetWelcomeMessageProps = {
  text: string
  agentName: string
  avatarUrl: string | null
  onAvatarError?: () => void
  children?: React.ReactNode
}

// The greeting a widget conversation opens with, drawn as the agent's first
// message. It is only shown: it is never sent, stored in the task or given to
// the model.
export function WidgetWelcomeMessage({ text, agentName, avatarUrl, onAvatarError, children }: WidgetWelcomeMessageProps) {
  return (
    <div className="flex items-start gap-3" data-testid="widget-welcome-message">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center overflow-hidden rounded-full bg-primary/10 text-primary">
        {avatarUrl ? (
          <img src={avatarUrl} alt="" className="h-full w-full object-cover" onError={onAvatarError} />
        ) : (
          <Bot className="h-4 w-4" aria-hidden="true" />
        )}
      </div>
      <div className="min-w-0 flex-1 space-y-2">
        <p className="text-xs text-muted-foreground">{agentName}</p>
        <div className="w-fit max-w-full whitespace-pre-wrap break-words rounded-2xl rounded-tl-sm bg-muted px-4 py-2.5 text-sm text-foreground">
          {text}
        </div>
        {children}
      </div>
    </div>
  )
}

type WidgetChatStartScreenProps = {
  welcomeMessage: string
  agentName: string
  avatarUrl: string | null
  onAvatarError?: () => void
  prompts: string[]
  onSend: (
    message: string,
    files: File[],
    config?: React.ComponentProps<typeof ChatInput>["taskConfig"],
  ) => void | Promise<void>
  isSending: boolean
  // Left out, the composer keeps its own draft.
  inputValue?: string
  onInputChange?: (value: string) => void
  files: File[]
  onFilesChange: (files: File[]) => void
  voiceInputEnabled: boolean
  onVoiceConversation?: () => void
  // Passed to the composer as they are; see ChatInput. A session widget uses
  // them for its upload-only attachments.
  filesDisabled?: boolean
  attachments?: ChatInputProps["attachments"]
  attachmentStatuses?: ChatInputProps["attachmentStatuses"]
  onRetryAttachment?: ChatInputProps["onRetryAttachment"]
  attachmentsBusy?: boolean
  autoFocus?: boolean
}

type ChatInputProps = React.ComponentProps<typeof ChatInput>

// The embedded widget's empty conversation, laid out like the chat it turns
// into: the welcome message at the top with the suggested prompts under it as
// quick replies, and the composer at the bottom.
export function WidgetChatStartScreen({
  welcomeMessage,
  agentName,
  avatarUrl,
  onAvatarError,
  prompts,
  onSend,
  isSending,
  inputValue,
  onInputChange,
  files,
  onFilesChange,
  voiceInputEnabled,
  onVoiceConversation,
  filesDisabled = false,
  attachments,
  attachmentStatuses,
  onRetryAttachment,
  attachmentsBusy = false,
  autoFocus = true,
}: WidgetChatStartScreenProps) {
  const { t } = useI18n()
  // As in ChatStartScreen: files closed with no upload-only attachments
  // means no file control at all.
  const filesBlocked = filesDisabled && !attachments
  const enabledFiles = filesBlocked ? [] : files
  const [autoSendRequest, setAutoSendRequest] = useState<ComposerAutoSendRequest | null>(null)
  const nextAutoSendIdRef = useRef(0)
  const voiceCall = useVoiceCallView()
  const inCall = Boolean(voiceCall && onVoiceConversation)

  // A quick reply is sent from the composer as if the visitor had typed it,
  // so it goes out with any attached files and through the same checks.
  const sendPrompt = (prompt: string) => {
    nextAutoSendIdRef.current += 1
    setAutoSendRequest({ id: nextAutoSendIdRef.current, text: prompt })
  }

  return (
    <div className="flex h-full flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto">
        <main className="mx-auto max-w-4xl space-y-6 px-4 py-6">
          <WidgetWelcomeMessage
            text={welcomeMessage}
            agentName={agentName}
            avatarUrl={avatarUrl}
            onAvatarError={onAvatarError}
          >
            {prompts.length > 0 && (
              <div
                role="group"
                aria-label={t("chatPage.sections.startingPrompts")}
                className={inCall ? "pointer-events-none flex flex-wrap gap-2 opacity-50" : "flex flex-wrap gap-2"}
                {...(inCall ? { inert: true, "aria-hidden": true } : {})}
              >
                {prompts.map((prompt, index) => (
                  <button
                    key={index}
                    type="button"
                    disabled={isSending || inCall}
                    onClick={() => sendPrompt(prompt)}
                    className="max-w-full rounded-full border border-border bg-background px-3 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-muted disabled:pointer-events-none disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            )}
          </WidgetWelcomeMessage>
          {inCall && voiceCall && (
            <div className="flex justify-center" data-testid="voice-orb-hero">
              <VoiceOrb call={voiceCall} className="h-[68px] w-[68px]" />
            </div>
          )}
        </main>
      </div>
      <div className="relative z-10 flex-shrink-0 pb-2 sm:pb-6 glass">
        <div className="container mx-auto max-w-4xl px-4">
          <ChatInput
            onSend={(message, config) => onSend(message, enabledFiles, config)}
            isLoading={isSending}
            files={enabledFiles}
            onFilesChange={filesBlocked ? undefined : onFilesChange}
            showModeToggle={false}
            inputValue={inputValue}
            onInputChange={onInputChange}
            readOnlyConfig={true}
            hideConfig={true}
            compact={true}
            deferFileUpload={true}
            filesDisabled={filesDisabled}
            hideFileUpload={filesBlocked}
            attachments={attachments}
            attachmentStatuses={attachmentStatuses}
            onRetryAttachment={onRetryAttachment}
            attachmentsBusy={attachmentsBusy}
            voiceInputEnabled={voiceInputEnabled}
            onVoiceConversation={onVoiceConversation}
            voiceConversationSource={onVoiceConversation ? "provided" : "account"}
            autoFocus={autoFocus}
            minHeightClass="min-h-[44px]"
            autoSendRequest={autoSendRequest}
          />
        </div>
      </div>
    </div>
  )
}
