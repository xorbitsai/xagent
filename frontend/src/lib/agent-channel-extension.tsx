import type {
  AgentChannelHeaderActionComponent,
  AgentChannelOptionComponent,
  AgentChannelProfileSectionComponent,
  AgentChannelViewComponent,
} from "@/lib/page-extension-contracts"

// Extension point for extra deployment channels, each identified by a key the
// extension chooses. The OSS build has none, so every piece renders nothing and
// the Deploy dialog never enters the channel view.
export const AgentChannelHeaderAction: AgentChannelHeaderActionComponent = () => null

export const AgentChannelOption: AgentChannelOptionComponent = () => null

export const AgentChannelView: AgentChannelViewComponent = () => null

export const AgentChannelProfileSection: AgentChannelProfileSectionComponent = () => null
