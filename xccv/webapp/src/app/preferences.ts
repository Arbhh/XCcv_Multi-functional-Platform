/** 界面偏好（语言/主题）：本地记忆兜底，桥自举后以平台共享偏好为准。 */
import { useSyncExternalStore } from 'react'
import type { Lang } from '../i18n'
import { changeLang } from '../i18n'
import { annotateApi, systemApi } from '../bridge/api'
import { setHostPlatform } from '../lib/platform'
import { defaultAnnotCardIds, isAnnotCardId } from '../pages/annotate/console/registry'
import {
  DEFAULT_AI_SETTINGS, DEFAULT_BINDINGS, KEY_ACTION_DEFS,
  type AnnotAiSettings,
} from '../pages/annotate/settings/defaults'

export type ThemeMode = 'light' | 'dark'

const THEME_KEY = 'xccv.webapp.theme'

interface Prefs {
  lang: Lang
  theme: ThemeMode
}

function readStoredTheme(): ThemeMode {
  try {
    return window.localStorage.getItem(THEME_KEY) === 'dark' ? 'dark' : 'light'
  } catch {
    return 'light'
  }
}

let prefs: Prefs = {
  lang: document.documentElement.lang === 'en' ? 'en' : 'zh',
  theme: readStoredTheme(),
}
const listeners = new Set<() => void>()

function emit(): void {
  for (const fn of listeners) fn()
}

function subscribe(cb: () => void): () => void {
  listeners.add(cb)
  return () => listeners.delete(cb)
}

export function getPrefs(): Prefs {
  return prefs
}

export function usePrefs(): Prefs {
  return useSyncExternalStore(subscribe, getPrefs, getPrefs)
}

function update(next: Partial<Prefs>): void {
  prefs = { ...prefs, ...next }
  emit()
}

function persistTheme(theme: ThemeMode): void {
  try {
    window.localStorage.setItem(THEME_KEY, theme)
  } catch {
    // 存储不可用不影响本次会话
  }
}

/** 用户在页面内切换语言：本地即时生效，并写回平台共享偏好 */
export async function setLang(lang: Lang): Promise<void> {
  update({ lang })
  await changeLang(lang)
  systemApi.setLang(lang).catch(() => undefined)
}

/** 其它窗口切换了语言（桥推送）：本地跟随 */
export function applyRemoteLang(lang: Lang): void {
  update({ lang })
  void changeLang(lang)
}

/** 其它窗口切换了主题（桥推送）：本地跟随 */
export function applyRemoteTheme(theme: ThemeMode): void {
  update({ theme })
  persistTheme(theme)
}

/** 用户在页面内切换主题：本地即时生效，并写回平台共享偏好 */
export function setTheme(theme: ThemeMode): void {
  update({ theme })
  persistTheme(theme)
  systemApi.setTheme(theme).catch(() => undefined)
}

/** 桥自举：以平台共享偏好为准（其它窗口切换过的语言/主题） */
export async function applyBootstrap(): Promise<void> {
  try {
    const info = await systemApi.bootstrap()
    if (info.platform) setHostPlatform(info.platform)
    void changeLang(info.lang)
    update({ lang: info.lang, theme: info.theme })
    persistTheme(info.theme)
  } catch {
    // 桥未连接：沿用本地记忆
  }
}

// ---- 标注平台布局偏好（§3.5）：分栏/控制台卡片显隐折叠持久化 ----

export interface AnnotateLayout {
  treeCollapsed: boolean
  cards: string[]
  collapsedCards: string[]
}

const ANNOT_LAYOUT_KEY = 'xccv.webapp.annotate.layout'

function defaultAnnotLayout(): AnnotateLayout {
  return {
    treeCollapsed: false,
    cards: defaultAnnotCardIds(),
    collapsedCards: [],
  }
}

function sanitizeAnnotLayout(raw: unknown): AnnotateLayout {
  const base = defaultAnnotLayout()
  if (!raw || typeof raw !== 'object') return base
  const r = raw as Partial<AnnotateLayout>
  const cards = Array.isArray(r.cards)
    ? r.cards.filter((id): id is string => typeof id === 'string' && isAnnotCardId(id))
    : base.cards
  const collapsed = Array.isArray(r.collapsedCards)
    ? r.collapsedCards.filter((id): id is string => typeof id === 'string' && isAnnotCardId(id))
    : base.collapsedCards
  return {
    treeCollapsed: typeof r.treeCollapsed === 'boolean' ? r.treeCollapsed : base.treeCollapsed,
    cards: Array.from(new Set(cards)),
    collapsedCards: Array.from(new Set(collapsed)),
  }
}

function readAnnotLayout(): AnnotateLayout {
  try {
    const raw = window.localStorage.getItem(ANNOT_LAYOUT_KEY)
    return sanitizeAnnotLayout(raw ? JSON.parse(raw) : null)
  } catch {
    return defaultAnnotLayout()
  }
}

let annotLayout: AnnotateLayout = readAnnotLayout()
const annotListeners = new Set<() => void>()

function emitAnnot(): void {
  for (const fn of annotListeners) fn()
}

function subscribeAnnot(cb: () => void): () => void {
  annotListeners.add(cb)
  return () => annotListeners.delete(cb)
}

export function getAnnotateLayout(): AnnotateLayout {
  return annotLayout
}

export function useAnnotateLayout(): AnnotateLayout {
  return useSyncExternalStore(subscribeAnnot, getAnnotateLayout, getAnnotateLayout)
}

export function setAnnotateLayout(patch: Partial<AnnotateLayout>): void {
  annotLayout = sanitizeAnnotLayout({ ...annotLayout, ...patch })
  try {
    window.localStorage.setItem(ANNOT_LAYOUT_KEY, JSON.stringify(annotLayout))
  } catch {
    // 存储不可用不影响本次会话
  }
  emitAnnot()
}

// ---- 标注平台偏好（键位绑定 + AI 参数）：本地记忆 + 桥同步 ----

export interface AnnotPrefs {
  keybindings: Record<string, string>
  ai: AnnotAiSettings
}

const ANNOT_PREFS_KEY = 'xccv.webapp.annotate.prefs'

function sanitizeKeybindings(raw: unknown): Record<string, string> {
  const out: Record<string, string> = { ...DEFAULT_BINDINGS }
  if (!raw || typeof raw !== 'object') return out
  const r = raw as Record<string, unknown>
  for (const def of KEY_ACTION_DEFS) {
    const value = r[def.id]
    if (typeof value === 'string') out[def.id] = value.trim()
  }
  return out
}

function sanitizeAiSettings(raw: unknown): AnnotAiSettings {
  const out: AnnotAiSettings = { ...DEFAULT_AI_SETTINGS }
  if (!raw || typeof raw !== 'object') return out
  const r = raw as Record<string, unknown>
  if (typeof r.model === 'string') out.model = r.model
  if (r.device === 'auto' || r.device === 'cpu' || r.device === 'cuda') out.device = r.device
  if (typeof r.half === 'boolean') out.half = r.half
  if (r.pick === 'auto' || r.pick === 'anchor' || r.pick === 'score') out.pick = r.pick
  if (typeof r.mask_threshold === 'number' && Number.isFinite(r.mask_threshold)) {
    out.mask_threshold = r.mask_threshold
  }
  if (typeof r.max_points === 'number' && Number.isFinite(r.max_points)) {
    out.max_points = Math.min(2000, Math.max(3, Math.round(r.max_points)))
  }
  if (typeof r.tolerance === 'number' && Number.isFinite(r.tolerance)) {
    out.tolerance = Math.min(0.5, Math.max(0.00005, r.tolerance))
  }
  if (typeof r.largest_only === 'boolean') out.largest_only = r.largest_only
  if (typeof r.hover === 'boolean') out.hover = r.hover
  if (typeof r.hover_ms === 'number' && Number.isFinite(r.hover_ms)) {
    out.hover_ms = Math.min(1000, Math.max(30, Math.round(r.hover_ms)))
  }
  if (typeof r.smart_weights === 'string') out.smart_weights = r.smart_weights
  if (typeof r.batch_weights === 'string') out.batch_weights = r.batch_weights
  if (typeof r.review_weights === 'string') out.review_weights = r.review_weights
  if (typeof r.review_conf === 'number' && Number.isFinite(r.review_conf)) {
    out.review_conf = Math.min(1, Math.max(0.01, r.review_conf))
  }
  return out
}

function defaultAnnotPrefs(): AnnotPrefs {
  return { keybindings: { ...DEFAULT_BINDINGS }, ai: { ...DEFAULT_AI_SETTINGS } }
}

function readAnnotPrefs(): AnnotPrefs {
  try {
    const raw = window.localStorage.getItem(ANNOT_PREFS_KEY)
    if (!raw) return defaultAnnotPrefs()
    const parsed = JSON.parse(raw) as { keybindings?: unknown; ai?: unknown }
    return {
      keybindings: sanitizeKeybindings(parsed.keybindings),
      ai: sanitizeAiSettings(parsed.ai),
    }
  } catch {
    return defaultAnnotPrefs()
  }
}

let annotPrefs: AnnotPrefs = readAnnotPrefs()
const annotPrefsListeners = new Set<() => void>()

function emitAnnotPrefs(): void {
  for (const fn of annotPrefsListeners) fn()
}

function subscribeAnnotPrefs(cb: () => void): () => void {
  annotPrefsListeners.add(cb)
  return () => annotPrefsListeners.delete(cb)
}

function persistAnnotPrefs(): void {
  try {
    window.localStorage.setItem(ANNOT_PREFS_KEY, JSON.stringify(annotPrefs))
  } catch {
    // 存储不可用不影响本次会话
  }
}

export function getAnnotPrefs(): AnnotPrefs {
  return annotPrefs
}

export function useAnnotPrefs(): AnnotPrefs {
  return useSyncExternalStore(subscribeAnnotPrefs, getAnnotPrefs, getAnnotPrefs)
}

/** 用户修改标注偏好：即时生效、本地持久化并写回桥端（跨窗口/重启保留） */
export function setAnnotPrefs(patch: Partial<AnnotPrefs>): void {
  const next: AnnotPrefs = {
    keybindings: patch.keybindings ? sanitizeKeybindings(patch.keybindings) : annotPrefs.keybindings,
    ai: patch.ai ? sanitizeAiSettings(patch.ai) : annotPrefs.ai,
  }
  annotPrefs = next
  persistAnnotPrefs()
  emitAnnotPrefs()
  annotateApi.prefsSet({ keybindings: next.keybindings, ai: next.ai }).catch(() => undefined)
}

/** 把 AI 引擎参数同步到后端 SAM 引擎（worker/direct 同源） */
export async function applyAnnotAiEngineParams(ai: AnnotAiSettings = annotPrefs.ai): Promise<void> {
  try {
    await annotateApi.samParams({
      mask_threshold: ai.mask_threshold ?? 0, pick: ai.pick,
      device: ai.device, half: ai.half,
    })
  } catch {
    // 桥未连接：参数保留在本地，恢复连接后由下次保存同步
  }
}

/** 桥就绪后与后端偏好文件对齐（远端有值以远端为准，否则把本地写上去） */
export async function syncAnnotPrefsWithBridge(): Promise<void> {
  try {
    const res = await annotateApi.prefsGet()
    const remote = res.prefs && typeof res.prefs === 'object' ? res.prefs : {}
    const hasRemote = Object.keys(remote).length > 0
    if (hasRemote) {
      annotPrefs = {
        keybindings: sanitizeKeybindings(remote.keybindings),
        ai: sanitizeAiSettings(remote.ai),
      }
      persistAnnotPrefs()
      emitAnnotPrefs()
    } else {
      await annotateApi.prefsSet({ keybindings: annotPrefs.keybindings, ai: annotPrefs.ai })
    }
  } catch {
    // 桥未连接：沿用本地记忆
  }
  await applyAnnotAiEngineParams()
}
