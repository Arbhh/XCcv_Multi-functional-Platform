import { test, expect } from '@playwright/test'

// 冒烟 1：主界面骨架渲染（二十轮对齐 Qt：品牌角块 + 页标题 + 服务胶囊）。
test('主界面渲染品牌与页标题', async ({ page }) => {
  await page.goto('/')
  await expect(page.locator('.home-shell')).toHaveCount(1)
  await expect(page.locator('.home-brand-big')).toHaveText('XCcv')
  await expect(page.locator('.home-brand-small')).toHaveText('视觉多功能平台')
  await expect(page.locator('.home-page-title')).toHaveText('AI 平台')
})
