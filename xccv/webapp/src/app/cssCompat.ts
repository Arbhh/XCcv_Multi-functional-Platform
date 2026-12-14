/**
 * Chromium 83 兼容垫片：CSS 逻辑属性 → 物理属性翻译。
 *
 * antd 5 的 cssinjs 大量产出逻辑属性（margin-inline-start /
 * inset-inline-start / padding-inline-end / border-inline-* 等，
 * Chrome 87+ 才支持）——壳内核 83 把整条声明丢弃，复选框文字贴边、
 * 悬浮高亮错位等由此而来。本垫片监听样式注入，把逻辑属性翻译为
 * 等价物理属性（LTR 无差异；RTL 本应用不使用）。
 *
 * 事故案例（影响所有 Modal 的视口外弹窗）：antd 5.27 的
 * `.ant-modal-wrap { inset: 0 }` 是 87+ 短手写，83 解析器直接丢弃——
 * wrap 失去全屏定位回落到文档流末尾（y≈1040，视口之外），全部弹窗
 * 「DOM 存在但屏幕不可见」。实测 83 的 CSSOM（cssRules）里 inset 已被
 * 丢弃（1575 条规则 0 命中），基于 cssRules 的补规则途径无效——
 * 因此改写必须发生在解析前的**原始文本层**：监听 <style> 元素的插入
 * 与 textContent 更新，按文本级正则展开（textContent 是原始文本，
 * 不受 CSSOM 丢弃影响），重赋触发重解析即生效。
 *
 * 两层防线：
 * 1. rewriteStyleElement——<style> 的原始文本转写（覆盖被 83 丢弃的
 *    inset 与一切逻辑属性；重赋幂等：转写后无命中即不再改动）；
 * 2. sweep（cssRules 补规则）——兜底处理运行时 insertRule 等路径下
 *    尚可解析的逻辑属性（83 下多数已被丢弃，保留无害）。
 * `CSS.supports('inset','0')` 为 false 是 83 的指纹之一。
 */

/** 逻辑属性 → 物理属性（含简写拆分） */
const PAIRS: Array<[string, string, string]> = [
  ['margin-inline-start', 'margin-left', ''],
  ['margin-inline-end', 'margin-right', ''],
  ['padding-inline-start', 'padding-left', ''],
  ['padding-inline-end', 'padding-right', ''],
  ['inset-inline-start', 'left', ''],
  ['inset-inline-end', 'right', ''],
  ['inset-inline', 'left', 'right'],
  ['margin-inline', 'margin-left', 'margin-right'],
  ['padding-inline', 'padding-left', 'padding-right'],
  ['border-inline', 'border-left', 'border-right'],
  ['border-inline-width', 'border-left-width', 'border-right-width'],
  ['border-inline-start', 'border-left', ''],
  ['border-inline-end', 'border-right', ''],
  ['border-inline-start-width', 'border-left-width', ''],
  ['border-inline-end-width', 'border-right-width', ''],
  ['border-inline-start-color', 'border-left-color', ''],
  ['border-inline-end-color', 'border-right-color', ''],
  ['margin-block-start', 'margin-top', ''],
  ['margin-block-end', 'margin-bottom', ''],
  ['padding-block-start', 'padding-top', ''],
  ['padding-block-end', 'padding-bottom', ''],
  ['inset-block-start', 'top', ''],
  ['inset-block-end', 'bottom', ''],
  ['inset-block', 'top', 'bottom'],
  ['border-block', 'border-top', 'border-bottom'],
]

const LOGICAL_RE = /(?:margin|padding|border)-(?:inline|block)[a-z-]*\s*:|\binset\s*:/
const DECL_RE = /([a-z-]+)\s*:\s*([^;{}]+)/g

/** 按空白切分声明值（忽略括号内空白，如 calc(10px + 2px)） */
function splitValues(value: string): string[] {
  const out: string[] = []
  let depth = 0
  let cur = ''
  for (const ch of value) {
    if (ch === '(') depth += 1
    else if (ch === ')') depth -= 1
    if (ch === ' ' && depth === 0) {
      if (cur) out.push(cur)
      cur = ''
      continue
    }
    cur += ch
  }
  if (cur) out.push(cur)
  return out
}

/**
 * 一条逻辑属性声明 → 等价物理属性列表。
 * inset 为 1~4 值简写（top right bottom left，缺省对边复制）；
 * 其余双属性对在两值时按“第 1 值=start、第 2 值=end”分配（此前
 * 单值同写会产生非法声明被浏览器丢弃，一并修正）。
 */
function expandLogical(prop: string, value: string): Array<[string, string]> {
  const parts = splitValues(value)
  if (parts.length === 0) return []
  if (prop === 'inset') {
    const t = parts[0] ?? 'auto'
    const r = parts[1] ?? t
    const b = parts[2] ?? t
    const l = parts[3] ?? r
    return [['top', t], ['right', r], ['bottom', b], ['left', l]]
  }
  const pair = PAIRS.find(([logical]) => logical === prop)
  if (!pair) return []
  if (pair[2] && parts.length >= 2) {
    return [[pair[1], parts[0]], [pair[2], parts[1]]]
  }
  const out: Array<[string, string]> = [[pair[1], parts[0]]]
  if (pair[2]) out.push([pair[2], parts[0]])
  return out
}

/** CSS 文本级转写：逻辑属性声明 → 物理属性（无命中时原样返回，幂等） */
function rewriteStyleText(text: string): string {
  if (!LOGICAL_RE.test(text)) return text
  return text.replace(DECL_RE, (raw, prop: string, val: string) => {
    const expanded = expandLogical(prop, val.trim())
    if (!expanded.length) return raw
    return expanded.map(([p, v]) => `${p}: ${v}`).join('; ')
  })
}

/** 解析前预改写一个 <style> 元素（重赋触发重解析；幂等） */
function rewriteStyleElement(el: HTMLStyleElement): void {
  const text = el.textContent || ''
  const next = rewriteStyleText(text)
  if (next !== text) el.textContent = next
}

function translateBody(cssText: string): string {
  const m = cssText.match(/\{([\s\S]*)\}/)
  if (!m) return ''
  const out: string[] = []
  for (const decl of m[1].split(';')) {
    const dm = decl.match(/^\s*([a-z-]+)\s*:\s*(.+?)\s*$/)
    if (!dm) continue
    for (const [prop, val] of expandLogical(dm[1], dm[2])) {
      out.push(`${prop}: ${val}`)
    }
  }
  return out.join('; ')
}

function processSheet(sheet: CSSStyleSheet, seen: WeakSet<CSSStyleSheet>): void {
  if (seen.has(sheet)) return
  seen.add(sheet)
  let rules: CSSRuleList
  try {
    rules = sheet.cssRules
  } catch {
    return // 跨源样式表读不到，跳过
  }
  for (let i = 0; i < rules.length; i++) {
    const rule = rules[i] as CSSStyleRule & { cssRules?: CSSRuleList }
    if (rule.cssRules) {
      processSheet(rule as unknown as CSSStyleSheet, seen) // @media 等嵌套层
      continue
    }
    const selector = (rule as CSSStyleRule).selectorText
    const text = rule.cssText || ''
    if (!selector || !LOGICAL_RE.test(text)) continue
    const body = translateBody(text)
    if (body) {
      try {
        sheet.insertRule(`${selector} { ${body} }`, i + 1)
        i += 1 // 跳过刚插入的翻译规则
      } catch {
        // 选择器含 83 不认识的伪类等：翻译规则插不进去即放弃该条
      }
    }
  }
}

/** 入口：能力检测（现代浏览器直接跳过）+ 首扫 + 监听后续注入（cssinjs 按组件懒注入） */
export function installCssCompat(): void {
  if (typeof window === 'undefined') return
  // 指纹必须用 inset：83 支持老版 margin-inline-start（检测会放行），
  // 但不支持 inset（Modal 视口外事故）——两个都测，任一缺失即启用
  const css = window.CSS?.supports?.bind(window.CSS)
  const supported = css
    ? css('margin-inline-start: 1px') && css('inset', '0')
    : true
  if (supported) return
  const seen = new WeakSet<CSSStyleSheet>()
  // 兼容标记类：CSS 里按 body.xc-compat 做 83 专项降级（弹窗动画瞬时化等）。
  // 浏览器开发态（现代内核）不进本分支，样式保持原样。
  document.body.classList.add('xc-compat')
  const sweep = () => {
    for (const sheet of Array.from(document.styleSheets)) processSheet(sheet, seen)
  }
  // 首扫：页面已有的 <style>（原始文本层，覆盖 83 已丢弃的 inset 等）
  for (const el of Array.from(document.querySelectorAll('style'))) {
    rewriteStyleElement(el)
  }
  sweep()
  const mo = new MutationObserver((muts) => {
    for (const m of muts) {
      for (const n of m.addedNodes) {
        // 新 style 元素（cssinjs 新组件首次注入）
        if (n instanceof HTMLStyleElement) rewriteStyleElement(n)
        // 关键：textContent 赋值 = 「删旧文本节点 + 插新文本节点」（childList
        // 而非 characterData）——cssinjs 对既有样式表的每次全量更新走这条
        // 路径，必须拦下新文本节点对其父 style 重写
        else if (n.nodeType === Node.TEXT_NODE) {
          const el = n.parentElement
          if (el instanceof HTMLStyleElement) rewriteStyleElement(el)
        }
      }
      // 真正的 characterData 变化（直接改文本节点 data 的少数路径）
      if (m.type === 'characterData') {
        const el = m.target.parentElement
        if (el instanceof HTMLStyleElement) rewriteStyleElement(el)
      }
    }
    sweep()
  })
  mo.observe(document.head, { childList: true, subtree: true, characterData: true })
}
