import { test, expect } from '@playwright/test'

/** 自定义算子补齐 + 流程页检出结果归位。 */

test('工作台：自定义算子导入/编辑/刷新按钮排 + 四页签编辑器保存热重载', async ({ page }) => {
  await page.goto('/?bridge=mock&route=workbench')
  await expect(page.getByTestId('wb-page')).toBeVisible()
  for (const id of ['wb-op-import', 'wb-op-edit', 'wb-op-reload']) {
    await expect(page.getByTestId(id)).toBeVisible()
  }
  // 无占位注释：长段自定义算子说明已从界面移到使用文档
  await expect(page.locator('.wb-custom-hint')).toHaveCount(0)

  await page.getByTestId('wb-op-edit').click()
  await expect(page.getByTestId('coe-root')).toBeVisible()
  await expect(page.getByTestId('coe-id')).toHaveValue('my_op')
  for (const tab of ['信息', '参数', '端口', '实现']) {
    await expect(page.getByRole('tab', { name: tab })).toBeVisible()
  }
  await page.getByTestId('coe-id').fill('demo_op')
  await page.getByTestId('coe-save').click()
  await expect(page.getByTestId('coe-root')).toBeHidden()
  await expect(page.locator('.ant-message-notice').filter({ hasText: 'demo_op' }))
    .toHaveCount(1, { timeout: 5000 })
  // 保存后热重载：自定义算子进入节点库分类
  await expect(page.locator('[data-testid="wb-op-item"][data-op="custom/demo_op"]'))
    .toHaveCount(1, { timeout: 5000 })
})

test('工作台：刷新算子库回传自定义算子数量', async ({ page }) => {
  await page.goto('/?bridge=mock&route=workbench')
  await expect(page.getByTestId('wb-page')).toBeVisible()
  await page.getByTestId('wb-op-reload').click()
  await expect(page.locator('.ant-message-notice').filter({ hasText: '算子库已刷新' }))
    .toHaveCount(1, { timeout: 5000 })
})

test('流程页：检出结果面板在右栏底部，不堆在预览下方', async ({ page }) => {
  await page.goto('/?bridge=mock&route=flow')
  await expect(page.getByTestId('flow-page')).toBeVisible()
  await page.getByTestId('flow-pick-model').click()
  await expect(page.getByTestId('flow-select').locator('.ant-select-selection-item'))
    .toContainText('检出流程.json', { timeout: 5000 })
  await page.getByTestId('flow-run').click()
  await expect(page.getByTestId('flow-result-panel')).toBeVisible({ timeout: 5000 })
  await expect(page.getByTestId('flow-summary')).toBeVisible()
  // 结构断言：结果面板是右栏后代，且不在中栏
  const inRight = await page.locator('.flow-right').evaluate((right) =>
    Boolean(right.querySelector('[data-testid="flow-result-panel"]')))
  const inCenter = await page.locator('.flow-center').evaluate((center) =>
    Boolean(center.querySelector('[data-testid="flow-result-panel"]')))
  expect(inRight).toBe(true)
  expect(inCenter).toBe(false)
})
