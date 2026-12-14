import { test, expect, type Page } from '@playwright/test'

/** 传统算子工作台页 + 流程图页（Web 三栏）。 */

async function openWorkbench(page: Page) {
  await page.goto('/?bridge=mock&route=workbench')
  await expect(page.getByTestId('wb-page')).toBeVisible()
}

async function openFlow(page: Page) {
  await page.goto('/?bridge=mock&route=flow')
  await expect(page.getByTestId('flow-page')).toBeVisible()
}

test('工作台：算子库渲染 + 单算子参数表单按 schema 生成', async ({ page }) => {
  await openWorkbench(page)
  // 算子库列表（mock 节点库 3 个）
  await expect(page.getByTestId('wb-op-item')).toHaveCount(3)
  // 点选 binarize → int/bool 参数控件出现
  await page.locator('[data-testid="wb-op-item"][data-op="binarize"]').click()
  await expect(page.getByTestId('wb-param-block')).toBeVisible()
  await expect(page.getByTestId('wb-param-invert')).toBeVisible()
  // 只读说明区给出参数定义
  await expect(page.getByTestId('wb-op-detail')).toContainText('块大小')
})

test('工作台：单算子 mock 试跑出预览与运行日志', async ({ page }) => {
  await openWorkbench(page)
  await page.locator('[data-testid="wb-op-item"][data-op="binarize"]').click()
  await page.getByTestId('wb-image').fill('E:/demo/images/压伤凹坑/D1_1.jpg')
  await page.getByTestId('wb-run').click()
  await expect(page.getByTestId('wb-preview').locator('img')).toBeVisible({ timeout: 5000 })
  await expect(page.getByTestId('wb-log')).toContainText('2/2')
})

test('工作台：组合链加入/运行与步骤预览', async ({ page }) => {
  await openWorkbench(page)
  await page.getByTestId('wb-image').fill('E:/demo/images/压伤凹坑/D1_1.jpg')
  await page.locator('[data-testid="wb-op-item"][data-op="binarize"]').click()
  await page.getByTestId('wb-chain-add').click()
  await expect(page.getByTestId('wb-chain-item')).toHaveCount(1)
  await page.getByTestId('wb-chain-run').click()
  await expect(page.getByTestId('wb-preview').locator('img')).toBeVisible({ timeout: 5000 })
  // 点选链行 → 预览该步结果（flow.preview）
  await page.getByTestId('wb-chain-item').click()
  await expect(page.getByTestId('wb-preview').locator('img')).toBeVisible()
})

test('流程页：三栏 + 六动作按钮态（停止默认禁用）', async ({ page }) => {
  await openFlow(page)
  await expect(page.getByTestId('flow-search')).toBeVisible()
  await expect(page.getByTestId('flow-stage')).toBeVisible()
  await expect(page.getByTestId('flow-model-dir')).toBeVisible()
  for (const id of ['flow-run', 'flow-edit', 'flow-pack', 'flow-unpack', 'flow-batch']) {
    await expect(page.getByTestId(id)).toBeEnabled()
  }
  await expect(page.getByTestId('flow-batch-stop')).toBeDisabled()
})

test('流程页：批量运行 → 进度条 → 完成事件按钮态复位', async ({ page }) => {
  await openFlow(page)
  // 浏览模型目录（mock pick_dir 固定返回根目录）→ 流程下拉自动选中
  await page.getByTestId('flow-pick-model').click()
  await expect(page.getByTestId('flow-select').locator('.ant-select-selection-item'))
    .toContainText('检出流程.json', { timeout: 5000 })
  // 数据路径（mock pick_dir 返回 MOCK_IMAGE_ROOT）
  await page.getByTestId('flow-pick-data').click()
  await expect(page.getByTestId('flow-data-root')).toHaveValue(/E:/, { timeout: 5000 })
  await page.getByTestId('flow-batch').click()
  await expect(page.getByTestId('flow-batch-progress')).toBeVisible({ timeout: 3000 })
  await expect(page.getByTestId('flow-batch-stop')).toBeEnabled()
  await expect(page.locator('.ant-message-notice').filter({ hasText: '批量完成' }))
    .toHaveCount(1, { timeout: 8000 })
  await expect(page.getByTestId('flow-batch-stop')).toBeDisabled()
  await expect(page.getByTestId('flow-batch')).toBeEnabled()
})

test('主界面侧栏导航：workbench / flow 页内嵌渲染', async ({ page }) => {
  await page.goto('/?bridge=mock')
  await page.locator('.home-nav .home-nav-btn', { hasText: '传统平台' }).click()
  await expect(page.getByTestId('wb-page')).toBeVisible()
  await page.locator('.home-nav .home-nav-btn', { hasText: '流程图' }).click()
  await expect(page.getByTestId('flow-page')).toBeVisible()
})
