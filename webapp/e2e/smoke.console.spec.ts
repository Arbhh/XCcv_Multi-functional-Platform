import { test, expect } from '@playwright/test'

// 冒烟 3：加载全程无控制台错误 / 页面异常。
// 页面经开发服务器加载时无本地桥（health 不通）：桥进入 error 态并给出指引，
// 这是预期状态而非缺陷；首页不依赖桥，控制台不得出现错误。
test('加载无控制台错误', async ({ page }) => {
  const errors: string[] = []
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text())
  })
  page.on('pageerror', (e) => errors.push(String(e)))
  await page.goto('/?bridge=mock')
  await expect(page.locator('.domain-grid .card')).toHaveCount(9)
  await expect(page.locator('.shell-tools .bridge-status-dot[data-state="ready"]')).toHaveCount(1)
  expect(errors).toEqual([])
})
