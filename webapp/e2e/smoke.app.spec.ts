import { test, expect } from '@playwright/test'

// 冒烟 1：首页骨架渲染（标题按钮/副标题）。
test('首页渲染标题与副标题', async ({ page }) => {
  await page.goto('/')
  await expect(page.locator('.shell-title')).toHaveText('XCcv 多功能视觉平台')
  await expect(page.locator('.shell-subtitle')).toBeVisible()
})
