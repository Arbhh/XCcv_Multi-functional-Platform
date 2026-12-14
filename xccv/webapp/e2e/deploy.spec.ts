import { test, expect } from '@playwright/test'

// 部署平台回归：三子功能独立窗 = 纯视图（对齐 Qt ServiceWindow /
// ModelLoadWindow / CSharpWindow），不再套主界面壳（image-20 套娃根因）。
// 主窗部署页保留 Qt 完整形态：左导航 + 顶栏 + 三卡。
for (const [view, testid] of [
  ['service', 'service-view'],
  ['models', 'models-view'],
  ['csharp', 'csharp-view'],
] as const) {
  test(`部署子窗 ?view=${view} 只渲染纯视图，不套主界面壳`, async ({ page }) => {
    await page.goto(`/?route=deploy&view=${view}&bridge=mock`)
    await expect(page.locator(`[data-testid="${testid}"]`)).toBeVisible()
    await expect(page.locator('.home-shell')).toHaveCount(0)
    await expect(page.locator('.home-nav')).toHaveCount(0)
    await expect(page.locator('.deploy-card')).toHaveCount(0)
  })
}

test('主窗部署页仍为 Qt 完整形态（左导航+三卡）', async ({ page }) => {
  await page.goto('/?route=deploy&bridge=mock')
  await expect(page.locator('.home-shell')).toHaveCount(1)
  await expect(page.locator('.home-nav .home-nav-btn')).toHaveCount(4)
  await expect(page.locator('[data-testid="deploy-home"]')).toBeVisible()
  await expect(page.locator('[data-testid="deploy-card"]')).toHaveCount(3)
  await expect(page.locator('.deploy-home-foot')).toContainText('系统托盘')
})
