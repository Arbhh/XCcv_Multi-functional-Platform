import { readFileSync, readdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { test, expect } from '@playwright/test'

const WEBAPP = fileURLToPath(new URL('..', import.meta.url))
const DIST = `${WEBAPP}dist`

// 桌面壳按 ?route= 直达功能域（承载窗口用 ?route=testing）
test('桌面壳路由参数直达测试平台', async ({ page }) => {
  await page.goto('/?bridge=mock&route=testing')
  await expect(page).toHaveURL(/#\/testing$/)
  await expect(page.getByTestId('params-panel')).toBeVisible()
})

// 构建产物形态：标准 ESM 单入口，无旧桌面壳遗留资源
test('构建产物为现代模块且无遗留兼容垫片', () => {
  const html = readFileSync(`${DIST}/index.html`, 'utf8')
  const tag = html.match(/<script[^>]*src="\.\/assets\/[^"]+"[^>]*>/)?.[0] ?? ''
  expect(tag, '未找到产物脚本标签').not.toBe('')
  expect(tag).toContain('type="module"')
  const legacyScheme = 'qrc' + ':/'
  expect(html).not.toContain(legacyScheme)

  const files = [
    html,
    ...readdirSync(`${DIST}/assets`).map((f) => readFileSync(`${DIST}/assets/${f}`, 'utf8')),
  ].join('\n')
  expect(files).not.toContain(legacyScheme)
  expect(files).not.toContain('body.xc-compat')
})
