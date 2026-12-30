import { test, expect, type Page } from '@playwright/test'

// 桌面端两处路径输入框已按 Qt 口径移除——用例经「选择权重文件…/打开文件夹…」
// 按钮（mock 的 pick_file/pick_dir 返回确定性路径）完成加载与打开。
async function loadWeights(page: Page) {
  await page.getByRole('button', { name: '选择权重文件…' }).click()
  await expect(page.getByTestId('model-info')).toBeVisible()
}

async function loadFolder(page: Page) {
  await page.getByRole('button', { name: '打开文件夹…' }).click()
  const tree = page.getByTestId('image-tree')
  await expect(tree.locator('.ft-row')).not.toHaveCount(0)
}

async function openStandard(page: Page) {
  await page.goto('/?bridge=mock&route=testing')
  await expect(page).toHaveURL(/#\/testing$/)
  await expect(page.getByTestId('params-panel')).toBeVisible()
}

test('卡片进入测试平台标准页', async ({ page }) => {
  await openStandard(page)
  await expect(page.getByTestId('model-info')).toHaveCount(0)
  await expect(page.getByTestId('result-stats')).toContainText('未加载模型')
})

test('加载权重后显示模型信息', async ({ page }) => {
  await openStandard(page)
  await loadWeights(page)
  const info = page.getByTestId('model-info')
  await expect(info).toBeVisible()
  await expect(info).toContainText('best.pt')
  await expect(info).toContainText('类别数：2')
  await expect(page.locator('.testing-model-tag')).toContainText('2 类')
})

test('打开文件夹生成图片树并自动推理首图', async ({ page }) => {
  await openStandard(page)
  await loadWeights(page)
  await loadFolder(page)
  const tree = page.getByTestId('image-tree')
  await expect(tree.locator('.ft-row')).not.toHaveCount(0)
  await expect(page.getByTestId('image-counter')).toContainText('48')
  await expect(page.getByTestId('result-stats')).toContainText('检出目标：', { timeout: 10000 })
  // 画布已铺满并绘制
  const canvas = page.getByTestId('canvas')
  await expect(canvas).toBeVisible()
  const size = await canvas.evaluate((el) => ({ w: (el as HTMLCanvasElement).width, h: (el as HTMLCanvasElement).height }))
  expect(size.w).toBeGreaterThan(200)
  expect(size.h).toBeGreaterThan(200)
})

test('提高置信度阈值后重新推理且检出减少', async ({ page }) => {
  await openStandard(page)
  await loadWeights(page)
  await loadFolder(page)
  const stats = page.getByTestId('result-stats')
  await expect(stats).toContainText('检出目标：', { timeout: 10000 })
  await page.getByLabel('置信度阈值').fill('0.99')
  await page.getByLabel('置信度阈值').press('Enter')
  await expect(stats).toContainText('检出目标：0 个', { timeout: 10000 })
})

test('类别筛选后列表与统计只显示该类', async ({ page }) => {
  await openStandard(page)
  await loadWeights(page)
  await loadFolder(page)
  const stats = page.getByTestId('result-stats')
  await expect(stats).toContainText('检出目标：', { timeout: 10000 })
  // 选一个有检出的图（阈值很低保证有检出）
  await page.getByLabel('置信度阈值').fill('0.01')
  await page.getByLabel('置信度阈值').press('Enter')
  await expect(stats).not.toContainText('检出目标：0 个', { timeout: 10000 })
  const filter = page.getByTestId('filter-panel').locator('.ant-select')
  await filter.click()
  await page.locator('.ant-select-dropdown .ant-select-item-option', { hasText: '流纹' }).click()
  await expect(stats).toContainText('筛选后显示')
  const rows = page.getByTestId('result-list').locator('.result-row')
  await expect(rows.first()).toContainText('流纹')
  for (const row of await rows.all()) await expect(row).toContainText('流纹')
})

test('A / D 键切换图片', async ({ page }) => {
  await openStandard(page)
  await loadWeights(page)
  await loadFolder(page)
  const counter = page.getByTestId('image-counter')
  await expect(counter).toContainText('1 / 48')
  await page.locator('.canvas-stage').click({ position: { x: 20, y: 20 } })
  await page.keyboard.press('d')
  await expect(counter).toContainText('2 / 48')
  await page.keyboard.press('a')
  await expect(counter).toContainText('1 / 48')
  // 到头不越界
  await page.keyboard.press('a')
  await expect(counter).toContainText('1 / 48')

  // 切到尚未展开的「流纹」目录内图片：自动展开该目录并高亮当前行
  for (let i = 0; i < 30; i++) await page.keyboard.press('d')
  await expect(counter).toContainText('31 / 48')
  const tree = page.getByTestId('image-tree')
  const active = tree.locator('.ft-row-on')
  await expect(active).toBeVisible()
  await expect(active).toContainText('D2_')
  // aria 文案已本地化（读屏口径），展开态断言走本地化无关的 aria-expanded
  await expect(tree.locator('[role="treeitem"][aria-expanded="true"]')).toHaveCount(2)
})

test('批量运行走完进度并输出摘要', async ({ page }) => {
  await openStandard(page)
  await loadWeights(page)
  await loadFolder(page)
  await page.getByRole('button', { name: '批量运行…' }).click()
  await page.getByRole('button', { name: '开始运行' }).click()
  const progress = page.getByTestId('batch-progress')
  await expect(progress).toBeVisible()
  const result = page.getByTestId('batch-result')
  await expect(result).toBeVisible({ timeout: 30000 })
  await expect(page.getByTestId('batch-result-title')).toHaveText('批量推理完成')
  await expect(result).toContainText('48 张图')
  await expect(result).toContainText('单图耗时')
})
