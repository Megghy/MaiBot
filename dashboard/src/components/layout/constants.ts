import { createElement } from 'react'
import {
  Activity,
  Box,
  BrainCircuit,
  FileText,
  HardDrive,
  Home,
  MessageCircle,
  MessagesSquare,
  Puzzle,
  ScrollText,
  Settings,
  SlidersHorizontal,
  Smile,
} from 'lucide-react'

import { createStreamlineIcon } from '@/components/ui/streamline-menu-icon'

import type { MenuIcon, MenuSection } from './types'

const HomeIcon = createStreamlineIcon('allergens-fish-remix', Home)
const BotConfigIcon = createStreamlineIcon('page-setting-remix', Settings)
const ModelIcon = createStreamlineIcon('module-remix', Box)
const PromptIcon = createStreamlineIcon('script-1-remix', FileText)
const PluginConfigIcon = createStreamlineIcon('application-add-remix', Puzzle)
const ChatMemoryIcon = createStreamlineIcon('chat-two-bubbles-oval-remix', MessagesSquare)
const EmojiIcon = createStreamlineIcon('sticker-circle-remix', Smile)
const LocalChatIcon = createStreamlineIcon('desktop-chat-remix', MessageCircle)
const DataTransferIcon: MenuIcon = (props) => createElement(HardDrive, props)
const MonitorIcon: MenuIcon = (props) => createElement(Activity, props)
const ReasoningIcon: MenuIcon = (props) => createElement(BrainCircuit, props)
const LogsIcon: MenuIcon = (props) => createElement(ScrollText, props)
const SystemSettingsIcon: MenuIcon = (props) => createElement(SlidersHorizontal, props)

export const menuSections: MenuSection[] = [
  {
    title: 'sidebar.groups.overview',
    items: [
      {
        icon: HomeIcon,
        label: 'sidebar.menu.home',
        path: '/',
      },
    ],
  },
  {
    title: 'sidebar.groups.coreConfig',
    items: [
      {
        icon: BotConfigIcon,
        label: 'sidebar.menu.botMainConfig',
        path: '/config/bot',
      },
      {
        icon: ModelIcon,
        label: 'sidebar.menu.modelManagement',
        path: '/config/model',
      },
      {
        icon: PromptIcon,
        label: 'sidebar.menu.promptManagement',
        path: '/config/prompts',
      },
      {
        icon: PluginConfigIcon,
        label: 'sidebar.menu.pluginConfig',
        path: '/plugin-config',
      },
    ],
  },
  {
    title: 'sidebar.groups.memoryResources',
    items: [
      {
        icon: ChatMemoryIcon,
        label: 'sidebar.menu.chatMemory',
        path: '/resource/chat-memory',
      },
      {
        icon: EmojiIcon,
        label: 'sidebar.menu.emojiManagement',
        path: '/resource/emoji',
      },
      {
        icon: DataTransferIcon,
        label: 'sidebar.menu.dataTransfer',
        path: '/data-transfer',
      },
    ],
  },
  {
    title: 'sidebar.groups.observability',
    items: [
      {
        icon: MonitorIcon,
        label: 'sidebar.menu.maisakaMonitor',
        path: '/planner-monitor',
      },
      {
        icon: ReasoningIcon,
        label: 'sidebar.menu.reasoningProcess',
        path: '/reasoning-process',
      },
      {
        icon: LogsIcon,
        label: 'sidebar.menu.logViewer',
        path: '/logs',
      },
      {
        icon: LocalChatIcon,
        label: 'sidebar.menu.localChat',
        path: '/chat',
      },
    ],
  },
  {
    title: 'sidebar.groups.system',
    items: [
      {
        icon: SystemSettingsIcon,
        label: 'sidebar.menu.settings',
        path: '/settings',
      },
    ],
  },
]
