import React, { useState, useRef, useEffect, useCallback } from "react"
import { Bot } from "lucide-react"
import { ChatMessage } from "@/components/chat/ChatMessage"
import { ChatInput } from "@/components/chat/ChatInput"
import { ScrollArea } from "@/components/ui/scroll-area"
import { useAuth } from "@/contexts/auth-context"
import { getApiUrl, getUploadApiUrl } from "@/lib/utils"
import { apiRequest, getUploadErrorMessage, isJsonRecord, parseApiResponse, UPLOAD_ERROR_MESSAGES } from "@/lib/api-wrapper"
import { normalizeTaskCompletedMessage } from "@/lib/task-completion"
import {
  normalizeTraceProcessStatus,
  type TraceProcessStatus,
} from "@/lib/trace-process-status"
import { useI18n } from "@/contexts/i18n-context"
import { toast } from "@/components/ui/sonner"
import { getBrandingFromEnv } from "@/lib/branding"
import { normalizeUploadFileIds } from "@/lib/upload-file-ids"
import { websocketAuthProtocols } from "@/lib/websocket-auth"
import {
  createClarificationSendFailure,
  type ClarificationSendMetadata,
} from "@/components/chat/clarification-delivery"

import { Interaction } from "@/contexts/app-context-chat"

import { FileAttachment } from "@/components/file/file-attachment"

interface Message {
  role: "user" | "assistant" | "system"
  content: string | React.ReactNode
  traceEvents?: any[]
  timestamp?: number
  interactions?: Interaction[]
  processStatus?: TraceProcessStatus
}

const updateLastAssistantMessage = (
  messages: Message[],
  update: (message: Message) => Message
): Message[] => {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === "assistant") {
      const updated = [...messages]
      updated[i] = update(messages[i])
      return updated
    }
  }
  return messages
}

export interface AgentConfig {
  id?: number | string
  // Only on a create_agent result: the id names a new agent rather than one being updated.
  created?: boolean
  // Only on a tool result: the server stored the update (status "success"); a "proposed" result stored nothing.
  saved?: boolean
  // Only on a tool result: the name the tool reported for the agent that `id` names.
  reportedAgentName?: string
  name: string
  description: string
  instructions: string
  executionMode: string
  suggestedPrompts: string[]
  modelConfig?: {
    general: number | null
    small_fast: number | null
    visual: number | null
    compact: number | null
  }
  selectedKbs?: string[]
  selectedSkills?: string[]
  selectedToolCategories?: string[]
}

interface BuildChatPayload {
  message: string
  id?: number | string
  name: string
  description: string
  instructions: string
  executionMode: string
  suggestedPrompts: string[]
  selectedKbs?: string[]
  selectedSkills?: string[]
  tool_categories: string[]
  models: {
    general?: number | null
    small_fast?: number | null
    visual?: number | null
    compact?: number | null
  }
  files?: { file_id: string; name: string; size: number; type: string }[]
}

type UploadedBuildFile = {
  file_id: string
  name: string
  size: number
  type: string
}

interface AgentBuilderChatProps {
  agentConfig: AgentConfig
  onUpdateConfig: (config: Partial<AgentConfig>) => void
  availableOptions?: any
  toolCategories?: string[]
  /**
   * Called with true when a message is sent and with false when the
   * assistant's turn ends, so the page knows whether a reply is running.
   */
  onReplyingChange?: (replying: boolean) => void
  /**
   * True while the user's own Create is in flight on the create page. The
   * chat sends nothing then, from the input or from a clarification form.
   */
  sendBlocked?: boolean
}

export function AgentBuilderChat({ agentConfig, onUpdateConfig, availableOptions, toolCategories = [], onReplyingChange, sendBlocked = false }: AgentBuilderChatProps) {
  const { t } = useI18n()
  const { token } = useAuth()
  const [messages, setMessages] = useState<Message[]>([])
  const [files, setFiles] = useState<File[]>([])
  const branding = getBrandingFromEnv()

  // Set initial message on mount to avoid hydration mismatch and get translation
  useEffect(() => {
    setMessages(prev => {
      if (prev.length > 0) return prev;
      return [
        {
          role: "assistant",
          content: t("builds.configForm.chat.initialMessage", { appName: branding.appName }),
          timestamp: Date.now()
        }
      ]
    })
  }, [t])

  const [isLoading, setIsLoadingState] = useState(false)
  const onReplyingChangeRef = useRef(onReplyingChange)
  onReplyingChangeRef.current = onReplyingChange
  // Every change of the busy state is reported to the page in the same
  // synchronous step. An effect would report it one scheduler task later,
  // after a click could already have landed.
  // The page is called only while the chat is mounted. React may run the
  // effect cleanup and setup again on the same instance, so the callback ref
  // stays in place and this flag is what gates the calls.
  const mountedRef = useRef(false)
  const setReplying = useCallback((replying: boolean) => {
    setIsLoadingState(replying)
    if (mountedRef.current) onReplyingChangeRef.current?.(replying)
  }, [])
  const scrollRef = useRef<HTMLDivElement>(null)
  const wsRef = useRef<WebSocket | null>(null)

  // Clean up WebSocket on unmount. The page is told once that no reply is
  // running, and is not called again afterwards.
  useEffect(() => {
    mountedRef.current = true
    return () => {
      onReplyingChangeRef.current?.(false)
      mountedRef.current = false
      if (wsRef.current) {
        wsRef.current.close()
        wsRef.current = null
      }
    }
  }, [])

  // Auto-scroll to bottom
  useEffect(() => {
    if (scrollRef.current) {
      const scrollElement = scrollRef.current.querySelector('[data-radix-scroll-area-viewport]')
      if (scrollElement) {
        scrollElement.scrollTop = scrollElement.scrollHeight
      } else {
        scrollRef.current.scrollTop = scrollRef.current.scrollHeight
      }
    }
  }, [messages])

  const handleSendMessage = useCallback(async (text: string, files?: File[], metadata?: ClarificationSendMetadata) => {
    if ((!text.trim() && (!files || files.length === 0)) || isLoading || sendBlocked) return false

    let displayMessage: string | React.ReactNode = text || t("chatPage.clarification.uploadedFiles")
    if (files && files.length > 0) {
      displayMessage = (
        <div className="space-y-2">
          <div className="whitespace-pre-wrap max-h-60 overflow-y-auto">{text || t("chatPage.clarification.uploadedFiles")}</div>
          <FileAttachment
            files={files.map(f => ({ name: f.name, type: f.type, size: f.size, path: '' }))}
            variant="user-message"
          />
        </div>
      )
    }

    const newMessages: Message[] = [...messages, { role: "user", content: displayMessage, timestamp: Date.now() }]
    setMessages(newMessages)
    setReplying(true)

    // Add empty assistant message for streaming
    setMessages(prev => [...prev, { role: "assistant", content: "", traceEvents: [], timestamp: Date.now() }])

    let currentReply = ""
    let finalMessage = text;
    let uploadedFileIds: UploadedBuildFile[] = [];

    if (files && files.length > 0) {
      try {
        const filesToUpload = files.filter((file) => typeof (file as File & { file_id?: string }).file_id !== "string")
        uploadedFileIds = files
          .map((file) => {
            const fileId = (file as File & { file_id?: string }).file_id
            if (typeof fileId !== "string") return null
            return {
              file_id: fileId,
              name: file.name,
              size: file.size,
              type: file.type || "",
            }
          })
          .filter((file): file is UploadedBuildFile => file !== null)

        if (filesToUpload.length > 0) {
          const formData = new FormData();
          filesToUpload.forEach(f => formData.append('files', f));
          formData.append('task_type', 'task');

          const uploadResponse = await apiRequest(`${getUploadApiUrl()}/api/files/upload`, {
            method: 'POST',
            body: formData,
          });
          const parsed = await parseApiResponse(uploadResponse);
          if (!uploadResponse.ok) {
            throw new Error(getUploadErrorMessage(uploadResponse, parsed, {
              generic: "Failed to upload files",
              ...UPLOAD_ERROR_MESSAGES,
            }));
          }
          const uploadData = parsed.data;
          if (isJsonRecord(uploadData) && uploadData.success && Array.isArray(uploadData.files)) {
            const normalizedFileIds = normalizeUploadFileIds(
              uploadData.files.map((file) => isJsonRecord(file) ? file.file_id : undefined),
              filesToUpload.length,
            )
            if (!normalizedFileIds) {
              throw new Error("Failed to upload files")
            }
            uploadedFileIds.push(
              ...uploadData.files.map((f: any, index) => ({
                file_id: normalizedFileIds[index],
                name: f.filename || '',
                size: f.file_size || 0,
                type: f.mime_type || '',
              }))
            );
          }
        }

        const normalizedFileIds = normalizeUploadFileIds(
          uploadedFileIds.map((file) => file.file_id),
          files.length,
        )
        if (!normalizedFileIds) {
          throw new Error("Failed to upload files")
        }
        uploadedFileIds = uploadedFileIds.map((file, index) => ({
          ...file,
          file_id: normalizedFileIds[index],
        }))
      } catch (err) {
        console.error("Failed to upload files", err);
        toast.error(err instanceof Error ? err.message : "Failed to upload files");
        setReplying(false);
        // Nothing was sent, so the optimistic user bubble comes back out with
        // the assistant placeholder - otherwise a resubmit (which the form's
        // "not sent" hint now invites) shows the same answer twice.
        setMessages(prev => prev.slice(0, -2));
        return false;
      }
    } else if (metadata?.url) {
      const url = metadata.url;
      finalMessage += `\n\n[System Note: The user has provided the website URL: ${url}. Do not ask for the URL again. Before deciding whether to create a new knowledge base, you MUST first call \`list_knowledge_bases\` to check whether a relevant knowledge base for this website/domain already exists. Only if no relevant knowledge base exists should you call \`create_knowledge_base_from_url\`, then create/update the agent with that knowledge base.]`;
    }

    const sendPayload = (ws: WebSocket) => {
      const finalToolCategories = [...(agentConfig.selectedToolCategories || [])];
      toolCategories.forEach(server => {
        finalToolCategories.push(`mcp:${server}`);
      });

      const { modelConfig, selectedToolCategories, ...restConfig } = agentConfig
      const payload: BuildChatPayload = {
        message: finalMessage,
        ...restConfig,
        tool_categories: finalToolCategories,
        models: modelConfig || {}
      }
      if (uploadedFileIds.length > 0) {
        payload.files = uploadedFileIds;
      }
      ws.send(JSON.stringify(payload))
    }

    try {
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        // Reuse existing connection
        sendPayload(wsRef.current)
      } else {
        // Create new connection if none exists or it was closed
        const wsUrl = getApiUrl().replace(/^http/, "ws") + "/ws/build/chat"
        const ws = new WebSocket(wsUrl, token ? websocketAuthProtocols(token) : undefined)
        wsRef.current = ws

        ws.onopen = () => {
          sendPayload(ws)
        }

        ws.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data)

            if (data.type === "trace_event") {
              // Update the last message (assistant) with the new trace event
              setMessages(prev => {
                return updateLastAssistantMessage(prev, lastMsg => ({
                  ...lastMsg,
                    traceEvents: [...(lastMsg.traceEvents || []), data]
                }))
              })

              if (data.event_type === "ai_message") {
                if (data.data?.message_type === "reasoning") {
                  // Do not update the main message content for reasoning.
                  // TraceEventRenderer will handle displaying it in the execution logs.
                } else {
                  currentReply = data.data.content || ""

                  let displayReply = currentReply.replace(/```json[\s\S]*?(```|$)/gi, "").trim()
                  let interactions = undefined;

                  // First check if data has structured chat_response (new backend format)
                  if (data.data?.chat_response?.interactions) {
                    interactions = data.data.chat_response.interactions;
                    if (data.data.chat_response.message) {
                      displayReply = data.data.chat_response.message;
                    }
                  } else {
                    // Fallback to checking if currentReply is directly a JSON object
                    try {
                      const parsed = JSON.parse(currentReply);
                      if (parsed.type === 'chat' && parsed.chat?.interactions) {
                        displayReply = parsed.chat.message || "";
                        interactions = parsed.chat.interactions;
                      }
                    } catch (e) {
                      // Check if there is a JSON block for clarification form
                      const jsonMatch = currentReply.match(/```json\s*([\s\S]*?)\s*```/);
                      if (jsonMatch) {
                        try {
                          const parsed = JSON.parse(jsonMatch[1]);
                          if (parsed.type === 'chat' && parsed.chat?.interactions) {
                            interactions = parsed.chat.interactions;
                            if (parsed.chat.message && !displayReply) {
                              displayReply = parsed.chat.message;
                            }
                          }
                        } catch (e) {
                          // ignore parse errors
                        }
                      }
                    }
                  }

                  setMessages(prev => {
                    const updated = [...prev]
                    updated[updated.length - 1].content = displayReply
                    if (interactions) {
                      updated[updated.length - 1].interactions = interactions;
                    }
                    return updated
                  })
                }
              } else if (data.event_type === "agent_message") {
                const displayReply = data.data?.message || ""
                const interactions = data.data?.metadata?.interactions
                if (!data.data?.expect_response && data.data?.message_type !== "question") {
                  return
                }
                // Only a message that waits for the user's answer ends the busy
                // state here; the turn keeps running after any other message.
                if (data.data?.expect_response) setReplying(false)
                setMessages(prev => {
                  const updated = [...prev]
                  const lastMsg = updated[updated.length - 1]
                  if (!lastMsg || lastMsg.role !== 'assistant') {
                    return updated
                  }
                  updated[updated.length - 1] = {
                    ...lastMsg,
                    content: displayReply,
                    interactions: Array.isArray(interactions) ? interactions : lastMsg.interactions
                  }
                  return updated
                })
              } else if (data.event_type === "tool_execution_start") {
                // Update state to indicate tool is running if needed
                console.log("Tool execution started:", data.data)
              } else if (data.event_type === "tool_execution_end") {
                // Tool finished
                console.log("Tool execution ended:", data.data)
                if (data.data && (data.data.tool_name === "create_agent" || data.data.tool_name === "update_agent")) {
                  // Extract configuration updates from tool_args/tool_params and agent_id from result
                  const toolArgs = data.data.tool_args || data.data.tool_params;

                  if (toolArgs && typeof toolArgs === 'object') {
                    const result = data.data.result || {};

                    if (result.status === "success" || result.status === "proposed") {
                      const configUpdates: Partial<AgentConfig> = {};
                      // A proposed result carries what the server validated and
                      // normalised (e.g. a wrapped list split into names); the
                      // form takes that, never the model's raw arguments.
                      const source = result.status === "proposed" ? (result.proposed ?? {}) : toolArgs;
                      if (source.name) configUpdates.name = source.name;
                      if (source.description) configUpdates.description = source.description;
                      if (source.instructions) configUpdates.instructions = source.instructions;
                      if (source.knowledge_bases) {
                        const kbs = Array.isArray(source.knowledge_bases) ? source.knowledge_bases : [source.knowledge_bases];
                        configUpdates.selectedKbs = kbs.map((kb: any) => typeof kb === 'string' ? kb : kb.name || kb.value).filter(Boolean);
                      }
                      if (source.skills) {
                        const skills = Array.isArray(source.skills) ? source.skills : [source.skills];
                        configUpdates.selectedSkills = skills.map((skill: any) => typeof skill === 'string' ? skill : skill.name || skill.value).filter(Boolean);
                      }
                      if (
                        typeof source.execution_mode === "string" &&
                        ["flash", "balanced", "think", "auto"].includes(source.execution_mode)
                      ) {
                        configUpdates.executionMode = source.execution_mode;
                      }
                      // Null args leave the form alone; the result, not the args, is what was stored.
                      if (source.tool_categories != null && Array.isArray(result.tool_categories)) {
                        configUpdates.selectedToolCategories = result.tool_categories;
                      }
                      if (source.suggested_prompts) {
                        const sp = Array.isArray(source.suggested_prompts) ? source.suggested_prompts : [source.suggested_prompts];
                        configUpdates.suggestedPrompts = sp.map((p: any) => typeof p === 'string' ? p : p.value || p.prompt).filter(Boolean);
                      }
                      if (result.agent_id) {
                        configUpdates.id = result.agent_id;
                        if (typeof result.agent_name === "string" && result.agent_name) {
                          configUpdates.reportedAgentName = result.agent_name;
                        }
                        if (data.data.tool_name === "create_agent") configUpdates.created = true;
                      }
                      if (Object.keys(configUpdates).length > 0) {
                        configUpdates.saved = result.status === "success";
                        onUpdateConfig(configUpdates);
                      }
                    }
                  }
                }
              }
            } else if (data.type === "task_completed") {
              setReplying(false)
              const taskCompletion = normalizeTaskCompletedMessage(data)

              // The backend no longer sends config_updates in task_completed.
              // We handle it in tool_execution_end.

              let finalContent = taskCompletion.result && typeof taskCompletion.result === 'object' ? (taskCompletion.result as any).content : taskCompletion.result;
              finalContent = finalContent || currentReply;

              let cleanReply = typeof finalContent === 'string' ? finalContent.replace(/```json[\s\S]*?(```|$)/gi, "").trim() : "";
              let interactions = undefined;
              const resultRecord = taskCompletion.result && typeof taskCompletion.result === 'object'
                ? taskCompletion.result as any
                : null;

              // Check if we have chat_response structure
              if (taskCompletion.chatResponse && typeof taskCompletion.chatResponse === 'object') {
                interactions = (taskCompletion.chatResponse as any).interactions;
                if ((taskCompletion.chatResponse as any).message) {
                  cleanReply = (taskCompletion.chatResponse as any).message;
                }
              } else if (resultRecord?.chat_response) {
                interactions = resultRecord.chat_response.interactions;
                if (resultRecord.chat_response.message) {
                  cleanReply = resultRecord.chat_response.message;
                }
              }

              // Fallback to checking finalContent if interactions is still undefined
              if (!interactions && typeof finalContent === 'string') {
                try {
                  const parsed = JSON.parse(finalContent);
                  if (parsed.type === 'chat' && parsed.chat?.interactions) {
                    cleanReply = parsed.chat.message || cleanReply;
                    interactions = parsed.chat.interactions;
                  }
                } catch (e) {
                  const jsonMatch = finalContent.match(/```json\s*([\s\S]*?)\s*```/);
                  if (jsonMatch) {
                    try {
                      const parsed = JSON.parse(jsonMatch[1]);
                      if (parsed.type === 'chat' && parsed.chat?.interactions) {
                        interactions = parsed.chat.interactions;
                        if (parsed.chat.message && !cleanReply) {
                          cleanReply = parsed.chat.message;
                        }
                      }
                    } catch (e) {
                      // ignore
                    }
                  }
                }
              }

              setMessages(prev => {
                return updateLastAssistantMessage(prev, message => ({
                  ...message,
                  content: cleanReply || t("builds.configForm.chat.defaultReply") || "I have updated the configuration based on your request.",
                  interactions: interactions || message.interactions,
                  processStatus: taskCompletion.status,
                }))
              })

              currentReply = ""
            } else if (data.type === "error" || data.type === "task_error") {
              setReplying(false)
              const processStatus =
                normalizeTraceProcessStatus(data.task?.status) ||
                normalizeTraceProcessStatus(data.status) ||
                "failed"
              setMessages(prev => {
                return updateLastAssistantMessage(prev, message => ({
                  ...message,
                  processStatus,
                }))
              })
              toast.error(data.message || data.error || t("builds.configForm.chat.errorCommunicate", { appName: branding.appName }))
              ws.close()
            }
          } catch (e) {
            console.error("Error parsing WebSocket message:", e)
          }
        }

        ws.onerror = (error) => {
          console.error("WebSocket error:", error)
          setReplying(false)
          toast.error(t("builds.configForm.chat.errorConnection", { appName: branding.appName }))
        }

        ws.onclose = () => {
          setReplying(false)
          wsRef.current = null
        }
      }
    } catch (error) {
      console.error(error)
      toast.error(t("builds.configForm.chat.errorInit") || "Failed to initialize connection.")
      setReplying(false)
      // Same rollback as the upload failure above: nothing was sent, so both
      // optimistic bubbles come back out - the "not sent" hint invites a
      // resubmit that must not stack a duplicate answer over a blank
      // placeholder.
      setMessages(prev => prev.slice(0, -2))
      return false
    }
    return true
  }, [messages, isLoading, sendBlocked, token, agentConfig, onUpdateConfig, setReplying])

  const handleStop = () => {
    if (wsRef.current) {
      wsRef.current.close()
      setReplying(false)
    }
  }

  return (
    <div className="flex flex-col flex-1 min-h-0 h-full bg-muted/10 border-r">
      <div className="flex items-center gap-2 px-4 py-3 border-b bg-background">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary/10 text-primary">
          <Bot className="h-5 w-5" />
        </div>
        <div>
          <h3 className="font-semibold text-sm">{t("builds.configForm.chat.title", { appName: branding.appName })}</h3>
          <p className="text-xs text-muted-foreground">{t("builds.configForm.chat.subtitle")}</p>
        </div>
      </div>

      <ScrollArea className="flex-1 min-h-0 p-4" ref={scrollRef}>
        <div className="flex flex-col gap-4 pb-4">
          {messages.map((msg, index) => (
            <ChatMessage
              key={index}
              role={msg.role}
              content={msg.content}
              traceEvents={msg.traceEvents}
              showProcessView={true}
              processStatus={msg.processStatus}
              timestamp={msg.timestamp}
              interactions={msg.interactions}
              onSendInteraction={async (text, files, meta) => {
                const didSend = await handleSendMessage(text, files, meta)
                if (!didSend) {
                  // Every false return means the payload never went out -
                  // empty input, a send already in flight, the page blocking
                  // sends, upload failure, or a connection setup throw - so
                  // "not_sent" is accurate and the visitor can resubmit
                  // safely. The message is a developer diagnostic, so it
                  // stays non-user-facing.
                  throw createClarificationSendFailure(
                    "Failed to send interaction",
                    "not_sent",
                  )
                }
              }}
            />
          ))}
        </div>
      </ScrollArea>

      <div className="p-4 bg-background border-t">
        <ChatInput
          onSend={async (text) => {
            const didSend = await handleSendMessage(text, files)
            if (didSend) {
              setFiles([])
            }
          }}
          isLoading={isLoading || sendBlocked}
          hideConfig={true}
          compact={true}
          files={files}
          onFilesChange={setFiles}
        />
      </div>
    </div>
  )
}
