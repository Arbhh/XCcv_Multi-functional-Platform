/**
 * 主题接线：把桌面端 ui_style.py 的 Token 表映射到组件库主题与 CSS 变量。
 *
 * 两侧共用一套视觉语言（主色青蓝 #5ec6dd / 深青 #11809c / 背景三层 /
 * 边框两级 / 圆角栅格），本模块是 Web 侧的唯一出口——页面与样式表只认
 * `var(--xc-*)`，不各自写死颜色。取值与 xccv/ui_style.py 逐项一致，
 * 由 tests/test_webapp_style.py 跨语言核对。
 */
import type { ThemeConfig } from 'antd'
import { theme as antdTheme } from 'antd'
import '../styles/tokens.css'

export type ThemeMode = 'light' | 'dark'

/** 与 tokens.css 同源的取值表（供组件库主题与内联样式取数）。 */
export const TOKENS = {
  surface: '#f4f7fb',
  panel: '#ffffff',
  card: '#ffffff',
  border: '#e3ecf4',
  borderStrong: '#cfe0ec',
  divider: '#e9eff7',
  primary: '#5ec6dd',
  primaryHover: '#74d0e4',
  primaryPressed: '#41b0c9',
  primaryDeep: '#11809c',
  primaryTint: '#e4f6fa',
  primaryTintDeep: '#cfeef6',
  success: '#2fbf71',
  successDeep: '#1d8a53',
  warn: '#f59e0b',
  warnDeep: '#b45309',
  danger: '#e05252',
  dangerDeep: '#b02a2a',
  text1: '#1f2937',
  text2: '#5f7086',
  text3: '#93a3b5',
  onPrimary: '#ffffff',
} as const

const DARK = {
  surface: '#1c2634',
  panel: '#232f3e',
  border: '#33445c',
  borderStrong: '#3f5674',
  divider: '#2b3a4d',
  primaryDeep: '#7cd7ea',
  primaryTint: '#1d3d4a',
  primaryTintDeep: '#25505f',
  successDeep: '#5fd99b',
  warnDeep: '#e8a23c',
  dangerDeep: '#f08c8c',
  text1: '#e7eef7',
  text2: '#a6b6ca',
  text3: '#708299',
} as const

/** 组件库主题：品牌主色与圆角栅格跟桌面端走，其余沿用算法。 */
export function antdThemeFor(mode: ThemeMode): ThemeConfig {
  const dark = mode === 'dark'
  return {
    algorithm: dark ? antdTheme.darkAlgorithm : antdTheme.defaultAlgorithm,
    token: {
      colorPrimary: TOKENS.primary,
      colorInfo: TOKENS.primary,
      colorSuccess: TOKENS.success,
      colorWarning: TOKENS.warn,
      colorError: TOKENS.danger,
      colorLink: dark ? DARK.primaryDeep : TOKENS.primaryDeep,
      borderRadius: 8,
      borderRadiusLG: 14,
      borderRadiusSM: 6,
      fontSize: 16,
      fontFamily: "'Microsoft YaHei', 'Segoe UI', system-ui, sans-serif",
      colorBgContainer: dark ? DARK.panel : TOKENS.panel,
      colorBorder: dark ? DARK.border : TOKENS.border,
      colorBorderSecondary: dark ? DARK.divider : TOKENS.divider,
      colorText: dark ? DARK.text1 : TOKENS.text1,
      colorTextSecondary: dark ? DARK.text2 : TOKENS.text2,
      colorTextTertiary: dark ? DARK.text3 : TOKENS.text3,
      colorBgLayout: dark ? DARK.surface : TOKENS.surface,
    },
  }
}

/** 页面根节点的内联 CSS 变量（暗色由 tokens.css 的 [data-theme] 覆盖）。 */
export function applyThemeAttr(mode: ThemeMode): void {
  document.documentElement.setAttribute('data-theme', mode)
}
