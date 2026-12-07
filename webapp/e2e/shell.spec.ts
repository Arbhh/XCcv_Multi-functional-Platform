import { test, expect, type Page } from '@playwright/test'

async function openStandard(page: Page) {
  await page.goto('/?bridge=mock')
  await page.locator('.card[data-domain="testing"]').click()
  await expect(page.getByTestId('params-panel')).toBeVisible()
}

test('语言切换即时生效且文案走资源表', async ({ page }) => {
  await openStandard(page)
  await expect(page.getByTestId('params-panel')).toContainText('预测参数')
  await page.locator('.shell-tools .seg-btn', { hasText: 'English' }).click()
  await expect(page.getByTestId('params-panel')).toContainText('Predict Params')
  await expect(page.locator('.shell-subtitle')).toHaveText('Web frontend · domains open up as the migration progresses')
  await expect(page.locator('html')).toHaveAttribute('lang', 'en')
  // 切回中文
  await page.locator('.shell-tools .seg-btn', { hasText: '中文' }).click()
  await expect(page.getByTestId('params-panel')).toContainText('预测参数')
})

test('主题切换到深色并同步平台偏好', async ({ page }) => {
  await page.goto('/?bridge=mock')
  const shell = page.locator('.shell')
  // 背景色 = 总样式库令牌（tokens.css 与桌面端 ui_style.py 对账，见
  // tests/test_webapp_style.py）：浅色 surface #f4f7fb / 深色 #1c2634
  await expect(shell).toHaveCSS('background-color', 'rgb(244, 247, 251)')
  await page.locator('.shell-tools .ant-switch').click()
  await expect(shell).toHaveCSS('background-color', 'rgb(28, 38, 52)')
  await page.reload()
  await expect(shell).toHaveCSS('background-color', 'rgb(28, 38, 52)')
})

test('本地桥不可达时给出启动指引且首页可用', async ({ page }) => {
  const errors: string[] = []
  page.on('console', (m) => {
    // 代理返回 502 是预期的"未启动桥服务"形态，只拦截页面脚本异常
    if (m.type() === 'error' && !/502|Failed to load resource/.test(m.text())) errors.push(m.text())
  })
  page.on('pageerror', (e) => errors.push(String(e)))
  await page.goto('/')
  await expect(page.locator('.domain-grid .card')).toHaveCount(9)
  await expect(page.locator('.shell-tools .bridge-status-dot')).toHaveCount(1)
  await expect(page.locator('.shell-tools .bridge-status-dot')).toHaveAttribute('data-state', /error|unavailable|connecting/)
  expect(errors).toEqual([])
})
