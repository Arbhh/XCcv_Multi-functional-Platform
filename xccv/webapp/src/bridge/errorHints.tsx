import { message } from 'antd'
import i18next from 'i18next'

/** 错误提示可操作化：UI 异常侧统一出口。
 *
 * 与服务侧 xccv/error_hints.py 共用同一套 code 口径（桥 code + 服务
 * error_<status> + 消息片段兜底归因）；高频 20+ 类命中时在原文下方追加
 * 「原因 / 排查步骤」可操作提示（中英随当前语言），未命中原样展示。 */

function partsOf(err: unknown): { code: string; text: string } {
  const e = err as { code?: string; message?: string } | undefined
  return { code: String(e?.code ?? 'error'), text: String(e?.message ?? err ?? '') }
}

// 消息片段 → 归一 code（与 xccv/error_hints.py _PATTERNS 同源；顺序即优先级）。
const PATTERNS: [RegExp, string][] = [
  [/out of memory|显存|VRAM/i, 'gpu_oom'],
  [/API Key/i, 'error_401'],
  [/队列已满|queue is full/i, 'error_429'],
  [/服务繁忙|bridge_overflow|queue overflow/i, 'bridge_overflow'],
  [/端口|port \d+ is already in use/i, 'port_conflict'],
  [/未加载|权重|not loaded|weights .*not found/i, 'model_missing'],
  [/不存在|No such file|not found/i, 'file_missing'],
  [/解码|cannot identify image|损坏|decode failed/i, 'decode_failed'],
  [/超时|timed out|timeout/i, 'timeout'],
  [/权限|Access is denied|permission denied/i, 'permission_denied'],
]

function pick(key: string): { reason: string; steps: string } | null {
  // 模板串拼键（契约扫描器只核对字面键，动态段由 i18n_audit B' 双语对账
  // 与 defaultValue 兜底；键表 = common.json error.hints.*）
  const reason = i18next.t(`common:error.hints.${key}.reason`, { defaultValue: '' })
  const steps = i18next.t(`common:error.hints.${key}.steps`, { defaultValue: '' })
  return reason ? { reason, steps } : null
}

function resolveHint(code: string, text: string): { reason: string; steps: string } | null {
  const exact = pick(code)
  if (exact) return exact
  for (const [re, key] of PATTERNS) {
    if (re.test(text)) {
      const hit = pick(key)
      if (hit) return hit
    }
  }
  return null
}

/** 错误提示统一出口：catch 块里的裸 message.error 换成它即可。 */
export function showBridgeError(err: unknown): void {
  const { code, text } = partsOf(err)
  const hint = resolveHint(code, text)
  const body = text || i18next.t('common:error.title')
  if (!hint) {
    void message.error(body)
    return
  }
  void message.error(
    <span>
      {body}
      <span style={{ display: 'block', color: '#8a94a6', fontSize: 12, marginTop: 2 }}>
        {i18next.t('common:error.hintReason')}{hint.reason}
        {i18next.t('common:error.hintSteps')}{hint.steps}
      </span>
    </span>, 8)
}
