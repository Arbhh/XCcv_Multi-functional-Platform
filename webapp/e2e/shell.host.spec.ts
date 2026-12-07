import { readFileSync, readdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { test, expect } from '@playwright/test'

const WEBAPP = fileURLToPath(new URL('..', import.meta.url))
const DIST = `${WEBAPP}dist`

// 桌面壳按 ?route= 直达功能域（承载窗口用 file:// + ?route=testing）
test('桌面壳路由参数直达测试平台', async ({ page }) => {
  await page.goto('/?bridge=mock&route=testing')
  await expect(page).toHaveURL(/#\/testing$/)
  await expect(page.getByTestId('params-panel')).toBeVisible()
})

// 构建产物形态：桌面壳以 file:// 承载，产物必须能直接加载
test('构建产物为经典脚本且语法降级到壳层内核', () => {
  const html = readFileSync(`${DIST}/index.html`, 'utf8')
  const tag = html.match(/<script[^>]*src="\.\/assets\/[^"]+"[^>]*>/)?.[0] ?? ''
  expect(tag, '未找到产物脚本标签').not.toBe('')
  expect(tag).not.toContain('type="module"')
  expect(tag, '经典脚本放 head 须带 defer').toContain('defer')
  expect(html, 'qrc 资源须静态引入').toContain('qrc:///qtwebchannel/qwebchannel.js')

  // QtWebEngine 5.15.2 = Chromium 83，不认 ES2021 逻辑赋值
  for (const name of readdirSync(`${DIST}/assets`).filter((f) => f.endsWith('.js'))) {
    const code = readFileSync(`${DIST}/assets/${name}`, 'utf8')
    for (const op of ['??=', '||=', '&&=']) {
      expect(code.split(op).length - 1, `${name} 含 ${op}`).toBe(0)
    }
  }
})

// 83 兼容标记类与弹窗动画瞬时化规则必须随产物落地（弹窗卡顿修复）；
// 源码层指纹路径（83 才走）必须添加标记类，否则 CSS 规则永不生效。
// 注：本仓 CSS 由 JS 产物运行时注入（无独立 .css 文件），故扫全部产物文件
test('构建产物含 83 兼容标记与弹窗动画瞬时化规则', () => {
  const files = [
    readFileSync(`${DIST}/index.html`, 'utf8'),
    ...readdirSync(`${DIST}/assets`).map((f) => readFileSync(`${DIST}/assets/${f}`, 'utf8')),
  ].join('\n')
  expect(files, 'body.xc-compat 标记选择器缺失').toContain('body.xc-compat')
  expect(files, '弹窗动画瞬时化规则缺失').toContain('.ant-modal')
  const compat = readFileSync(`${WEBAPP}src/app/cssCompat.ts`, 'utf8')
  expect(compat, "cssCompat 83 指纹路径未添加 xc-compat 标记类").toContain("classList.add('xc-compat')")
})
