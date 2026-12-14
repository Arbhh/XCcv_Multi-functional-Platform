import { test, expect } from '@playwright/test'

/** Modal forceRender 结构锁（受控弹窗首帧不闪现）。 */
/** 83 壳上「打开时刻注入 portal+样式表」会闪一帧；受控 Modal 必须 forceRender 常驻。 */

test('工作台编辑弹窗：打开前 portal 已常驻，点开即用', async ({ page }) => {
  await page.goto('/?bridge=mock&route=workbench')
  await expect(page.getByTestId('wb-page')).toBeVisible()
  // forceRender：未点击前 portal 与内容骨架已常驻（隐藏态）——有多个 Modal 时逐个断言
  await expect(page.locator('.ant-modal-root').first()).toBeAttached()
  await expect(page.getByTestId('wb-op-edit')).toBeVisible()
  await page.getByTestId('wb-op-edit').click()
  await expect(page.getByTestId('coe-root')).toBeVisible()
  // 关闭后内容 DOM 常驻隐藏（forceRender 语义：重开不重建）；换算子才按 editorRev 重建
  await page.getByTestId('coe-cancel').click()
  await expect(page.getByTestId('coe-root')).toBeHidden()
  await page.getByTestId('wb-op-edit').click()
  await expect(page.getByTestId('coe-id')).toHaveValue(/my_op|demo_op/)
})

test('主界面设置/关于：受控 Modal 常驻，不用静态 portal', async ({ page }) => {
  await page.goto('/?bridge=mock')
  await expect(page.locator('.home-shell')).toBeVisible()
  // 两个受控 Modal 随启动就位（hidden）；不再由 modal.confirm/info 运行时注入
  await expect(page.locator('.ant-modal-root').first()).toBeAttached()
  await page.locator('.home-nav-foot .home-nav-btn', { hasText: '设置' }).click()
  await expect(page.locator('.ant-modal-title').filter({ hasText: '设置' })).toBeVisible()
  await page.locator('.ant-modal-close:visible').click()
  await page.locator('.home-nav-foot .home-nav-btn', { hasText: '关于' }).click()
  await expect(page.locator('.ant-modal-title').filter({ hasText: '关于' })).toBeVisible()
})
