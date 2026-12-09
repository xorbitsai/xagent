import React from "react"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { VoiceCallStoreProvider, usePublishVoiceCall } from "@/contexts/voice-call-store"
import type { VoiceCall } from "@/hooks/use-voice-call"

const chatInputProps = vi.hoisted(() => ({
  current: null as null | {
    onSend: (message: string, config?: unknown) => void
    autoSendRequest?: { id: number; text: string } | null
    files?: File[]
    isLoading?: boolean
    onVoiceConversation?: () => void
    voiceConversationSource?: string
    inputValue?: string
    onFilesChange?: (files: File[]) => void
    hideFileUpload?: boolean
    filesDisabled?: boolean
    attachments?: unknown
    autoFocus?: boolean
  },
}))

vi.mock("@/contexts/i18n-context", () => ({
  useI18n: () => ({ t: (key: string) => key }),
}))

vi.mock("@/components/chat/ChatInput", () => ({
  ChatInput: (props: NonNullable<typeof chatInputProps.current>) => {
    chatInputProps.current = props
    return <div data-testid="chat-input" />
  },
}))

import { WidgetChatStartScreen, WidgetWelcomeMessage } from "./widget-chat-start"

function renderStart(overrides: Partial<React.ComponentProps<typeof WidgetChatStartScreen>> = {}) {
  const props: React.ComponentProps<typeof WidgetChatStartScreen> = {
    welcomeMessage: "Hi there!\nAsk me anything.",
    agentName: "Support Agent",
    avatarUrl: null,
    prompts: ["Track my order", "Talk to a human"],
    onSend: vi.fn(),
    isSending: false,
    inputValue: "",
    onInputChange: vi.fn(),
    files: [],
    onFilesChange: vi.fn(),
    voiceInputEnabled: false,
    ...overrides,
  }
  return { props, ...render(<WidgetChatStartScreen {...props} />) }
}

afterEach(() => {
  cleanup()
  chatInputProps.current = null
  vi.restoreAllMocks()
})

describe("WidgetWelcomeMessage", () => {
  it("shows the text as written, with the agent's name and avatar", () => {
    render(
      <WidgetWelcomeMessage text={"<b>Hi</b>\nthere"} agentName="Support Agent" avatarUrl="https://api.example/a.png" />,
    )

    const message = screen.getByTestId("widget-welcome-message")
    expect(message).toHaveTextContent("Support Agent")
    // Shown as text, never as markup.
    expect(message.querySelector("b")).toBeNull()
    expect(screen.getByText(/<b>Hi<\/b>/)).toHaveClass("whitespace-pre-wrap")
    expect(message.querySelector("img")).toHaveAttribute("src", "https://api.example/a.png")
    expect(message.querySelector("img")).toHaveAttribute("alt", "")
  })

  it("draws a placeholder without an avatar", () => {
    render(<WidgetWelcomeMessage text="Hi" agentName="Support Agent" avatarUrl={null} />)

    expect(screen.getByTestId("widget-welcome-message").querySelector("img")).toBeNull()
    expect(screen.getByTestId("widget-welcome-message").querySelector("svg")).not.toBeNull()
  })
})

describe("WidgetChatStartScreen", () => {
  it("opens with the welcome message, the prompts as quick replies and the composer", () => {
    renderStart()

    expect(screen.getByTestId("widget-welcome-message")).toHaveTextContent("Hi there!")
    const group = screen.getByRole("group", { name: "chatPage.sections.startingPrompts" })
    expect(group).toHaveTextContent("Track my order")
    expect(group).toHaveTextContent("Talk to a human")
    expect(screen.getByTestId("chat-input")).toBeInTheDocument()
  })

  it("sends a quick reply from the composer", () => {
    renderStart()

    fireEvent.click(screen.getByRole("button", { name: "Talk to a human" }))
    expect(chatInputProps.current?.autoSendRequest).toEqual({ id: 1, text: "Talk to a human" })
    fireEvent.click(screen.getByRole("button", { name: "Track my order" }))
    expect(chatInputProps.current?.autoSendRequest).toEqual({ id: 2, text: "Track my order" })
  })

  it("offers no file control when files are closed and no upload-only attachments are given", () => {
    const { props } = renderStart({ filesDisabled: true, files: [new File(["x"], "a.pdf")] })

    expect(chatInputProps.current?.hideFileUpload).toBe(true)
    expect(chatInputProps.current?.files).toEqual([])
    expect(chatInputProps.current?.onFilesChange).toBeUndefined()
    // A file held from before is not sent either.
    act(() => chatInputProps.current?.onSend("hello"))
    expect(props.onSend).toHaveBeenCalledWith("hello", [], undefined)
  })

  it("keeps upload-only attachments and focus choice for a session composer", () => {
    const attachments = { accept: ".pdf", maxFiles: 3, maxFileBytes: 1024 }
    const file = new File(["x"], "a.pdf")
    const { props } = renderStart({ filesDisabled: true, attachments, files: [file], autoFocus: false })

    expect(chatInputProps.current?.hideFileUpload).toBe(false)
    expect(chatInputProps.current?.filesDisabled).toBe(true)
    expect(chatInputProps.current?.attachments).toBe(attachments)
    expect(chatInputProps.current?.files).toEqual([file])
    expect(chatInputProps.current?.onFilesChange).toBe(props.onFilesChange)
    expect(chatInputProps.current?.autoFocus).toBe(false)
  })

  it("leaves out the quick replies when there are no prompts", () => {
    renderStart({ prompts: [] })

    expect(screen.queryByRole("group")).toBeNull()
  })

  it("disables the quick replies while a message is being sent", () => {
    renderStart({ isSending: true })

    expect(screen.getByRole("button", { name: "Track my order" })).toBeDisabled()
    expect(chatInputProps.current?.isLoading).toBe(true)
  })

  it("hands the composer's message, the draft files and the config to onSend", () => {
    const file = new File(["x"], "a.txt")
    const { props } = renderStart({ files: [file] })

    act(() => {
      chatInputProps.current?.onSend("hello", { mode: "balanced" })
    })

    expect(props.onSend).toHaveBeenCalledWith("hello", [file], { mode: "balanced" })
  })

  it("passes a provided voice call to the composer", () => {
    const openVoice = vi.fn()
    renderStart({ onVoiceConversation: openVoice })

    expect(chatInputProps.current?.onVoiceConversation).toBe(openVoice)
    expect(chatInputProps.current?.voiceConversationSource).toBe("provided")
  })

  it("shows the orb and locks the quick replies during a call", () => {
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null)
    vi.spyOn(console, "error").mockImplementation(() => {})
    function Published() {
      const call: VoiceCall = {
        open: true, phase: "listening", active: true, caption: "", muted: false, status: "Listening",
        settingsLink: false, retryable: true, retryDisabled: false,
        level: () => 0, retry: vi.fn(), end: vi.fn(), toggleMute: vi.fn(),
      }
      usePublishVoiceCall(call)
      return null
    }
    render(
      <VoiceCallStoreProvider>
        <Published />
        <WidgetChatStartScreen
          welcomeMessage="Hi"
          agentName="Support Agent"
          avatarUrl={null}
          prompts={["Track my order"]}
          onSend={vi.fn()}
          isSending={false}
          inputValue=""
          onInputChange={vi.fn()}
          files={[]}
          onFilesChange={vi.fn()}
          voiceInputEnabled={false}
          onVoiceConversation={vi.fn()}
        />
      </VoiceCallStoreProvider>,
    )

    expect(screen.getByTestId("voice-orb-hero")).toBeInTheDocument()
    expect(screen.getByText("Track my order").closest("[aria-hidden='true']")).not.toBeNull()
    expect(screen.getByText("Track my order")).toBeDisabled()
  })
})
