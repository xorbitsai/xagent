"use client"

import { usePublishVoiceCall } from "@/contexts/voice-call-store"
import { useHostVoiceCall, type HostVoiceOptions } from "@/components/widget/use-host-voice-call"

/**
 * Runs an embedded chat's voice call and hands what it shows to the composer,
 * like VoiceConversation does for the signed-in call. It draws nothing.
 */
export function WidgetVoiceConversation(props: HostVoiceOptions) {
  usePublishVoiceCall(useHostVoiceCall(props))
  return null
}
