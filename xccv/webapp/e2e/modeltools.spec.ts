import { test, expect, type Page } from '@playwright/test'

/** 模型工具：桥徽章 / 缺陷生成独立平台提示 / 百宝箱独立窗并行。 */
async function openTools(page: Page) {
  await page.goto('/?bridge=mock&route=tools')
  await expect(page.getByTestId('tools-home')).toBeVisible()
}

test('模型工具首页：桥状态徽章常显且与标题有间距', async ({ page }) => {
  await openTools(page)
  const badge = page.locator('.tools-bridge-status .bridge-status-dot')
  await expect(badge).toBeVisible()
  await expect(badge).toHaveAttribute('data-state', /ready|connecting|mock/)
  const gap = await page.locator('.tools-bridge-status').evaluate((el) =>
    parseFloat(getComputedStyle(el).marginLeft))
  expect(gap).toBeGreaterThanOrEqual(10)
})

test('缺陷生成卡：宿主态直开独立平台，浏览器态如实提示不可用', async ({ page }) => {
  await openTools(page)
  await page.locator('[data-testid="tool-card"][data-view="defectgen"]').click()
  // 浏览器态如实展示桥侧错误（宿主态为独立宿主进程直开 XCcv 缺陷生成窗口）
  await expect(page.locator('.ant-message-notice')).toContainText('浏览器态无宿主窗')
})

test('百宝箱：多个子工具窗可并行打开，字段与结果互不串窗', async ({ page }) => {
  await openTools(page)
  await page.locator('[data-testid="tool-card"][data-view="toolbox"]').click()
  await expect(page.getByTestId('toolbox-view')).toBeVisible()
  await page.locator('[data-testid="toolbox-tool"][data-tool="label_replace"]').click()
  await page.locator('[data-testid="toolbox-tool"][data-tool="video_frames"]').click()
  const modals = page.locator('.ant-modal-content:has(.tools-modal-body)')
  await expect(modals).toHaveCount(2)
  await expect(modals.nth(0)).toContainText('替换标签')
  await expect(modals.nth(1)).toContainText('视频切分图片')
  await expect(modals.nth(0).locator('[data-testid="tool-field-old"]')).toBeVisible()
  await expect(modals.nth(1).locator('[data-testid="tool-field-fps"]')).toBeVisible()
})

test('百宝箱独立窗直达：?view=toolbox&tool=<key> 只渲染该工具', async ({ page }) => {
  await page.goto('/?bridge=mock&route=tools&view=toolbox&tool=tiling_export')
  await expect(page.getByTestId('toolbox-tool-view')).toBeVisible()
  await expect(page.getByTestId('toolbox-view')).toHaveCount(0)
  await expect(page.getByTestId('tool-field-tile')).toBeVisible()
})

test('加速导出：TRT 构建哨兵 frac=null 显示"构建中"而非 0%', async ({ page }) => {
  await page.goto('/?bridge=mock&route=tools&view=accel')
  await expect(page.getByTestId('accel-view')).toBeVisible()
  await page.getByTestId('accel-src').fill('E:/models/best.pt')
  await page.getByTestId('accel-export').click()
  // mock 60ms 后发 frac=null + 构建中文案（桥层把引擎层 -1 转 null）
  await expect(page.locator('.tools-percent'))
    .toContainText('构建中', { timeout: 3000 })
  await expect(page.getByTestId('accel-progress'))
    .toHaveAttribute('aria-valuenow', '100', { timeout: 3000 })
  // 之后正常进度恢复百分比，不能停在构建中
  await expect(page.locator('.tools-percent'))
    .toHaveText(/%$/, { timeout: 5000 })
})

test('剪枝完成提示：done 事件给出中文字样', async ({ page }) => {
  await page.goto('/?bridge=mock&route=tools&view=prune')
  await expect(page.getByTestId('prune-view')).toBeVisible()
  await page.getByTestId('prune-project').click()
  await page.locator('.ant-select-item-option').first().click()
  await expect(page.getByTestId('prune-project')).not.toBeEmpty()
  await page.getByTestId('prune-start').click()
  await expect(page.locator('.ant-message-notice').filter({ hasText: '剪枝完成' }))
    .toHaveCount(1, { timeout: 5000 })
})
