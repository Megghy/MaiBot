import { BarChart3 } from 'lucide-react'

import type { MenuSection } from './types'

/**
 * 侧栏菜单之外、手机「管理」页补充的入口：
 * 详细统计在桌面端位于日志工作区顶栏切换器内。
 */
export const MOBILE_EXTRA_MANAGE_SECTIONS: MenuSection[] = [
  {
    title: 'manage.groups.runtime',
    items: [
      {
        icon: (props) => <BarChart3 strokeWidth={1.7} {...props} />,
        label: 'sidebar.menu.statistics',
        path: '/statistics',
      },
    ],
  },
]
