import { test, expect, type Page } from '@playwright/test'

async function openReview(page: Page) {
  await page.goto('/?bridge=mock')
  await page.locator('.card[data-domain="testing"]').click()
  await page.locator('.testing-footbar .seg-btn', { hasText: '项目复盘' }).click()
  await expect(page.getByTestId('review-form')).toBeVisible()
}

const readCount = async (page: Page, id: string): Promise<number> =>
  Number((await page.getByTestId(`${id}-count`).innerText()).trim())

/** 跑完一次复盘：进度走完、阈值面板出现、三组之和 = 已评估图数 */
async function runReview(page: Page) {
  await expect(page.getByTestId('review-start')).toBeEnabled()
  await page.getByTestId('review-start').click()
  await expect(page.getByTestId('review-progress')).toBeVisible()
  await expect(page.getByTestId('review-progress')).toHaveCount(0, { timeout: 60000 })
  await expect(page.getByTestId('threshold-panel')).toBeVisible()
  await expect
    .poll(async () =>
      (await readCount(page, 'group-correct')) + (await readCount(page, 'group-missed')) +
      (await readCount(page, 'group-over')))
    .toBe(40)
}

test('复盘批量后出现三分组、曲线与统计行', async ({ page }) => {
  await openReview(page)
  // 项目与训练记录自动就绪，数据集默认训练集
  await runReview(page)
  expect(await readCount(page, 'group-correct')).toBeGreaterThan(0)
  await expect(page.getByTestId('review-stats')).toContainText('正确')
  await expect(page.getByTestId('review-stats')).toContainText('未评估 6')
  await expect(page.getByTestId('sweep-chart').locator('canvas').first()).toBeVisible()
  await expect(page.getByTestId('threshold-metrics')).toContainText('精确率')
  await expect(page.getByTestId('review-hint')).toContainText('不会重新推理')
  await expect(page.getByTestId('review-hint')).not.toContainText('{{')
})

test('切换未评估范围显示 OK / NG 分组并换曲线口径', async ({ page }) => {
  await openReview(page)
  await runReview(page)
  await page.locator('.review-scope .seg-btn', { hasText: '未评估' }).click()
  await expect(page.getByTestId('group-ok')).toBeVisible()
  await expect(page.getByTestId('group-correct')).toHaveCount(0)
  await expect(page.getByTestId('group-ng')).toBeVisible()
  await expect
    .poll(async () => (await readCount(page, 'group-ok')) + (await readCount(page, 'group-ng')))
    .toBe(6)
  await expect(page.getByTestId('threshold-metrics')).toContainText('NG')
  await expect(page.getByTestId('review-stats')).toContainText('无 GT')
})

test('调高阈值后分组计数变化且不重新复盘', async ({ page }) => {
  await openReview(page)
  await runReview(page)
  const before = await readCount(page, 'group-correct')
  const thr = page.getByTestId('threshold-panel').getByLabel('阈值')
  await thr.fill('0.5')
  await thr.press('Enter')
  await expect.poll(async () => readCount(page, 'group-correct')).toBeGreaterThan(before)
  // 低分误检被阈值滤掉 → 过检组缩小
  await expect.poll(async () => readCount(page, 'group-over')).toBeLessThan(10)
  await expect(page.getByTestId('sweep-chart')).toHaveAttribute('data-threshold', '0.5')
  // 线位=读数回归锁（曾因 valToPos 坐标系误加 bbox.left，线画在错误位置）
  const frac = await page.getByTestId('sweep-chart')
    .locator('.sweep-canvas-host').getAttribute('data-line-frac')
  expect(Math.abs(Number(frac) - 0.5)).toBeLessThan(0.02)
  await expect(page.getByTestId('review-progress')).toHaveCount(0)
})

test('阈值线可鼠标拖拽且拖后线位与读数一致', async ({ page }) => {
  await openReview(page)
  await runReview(page)
  const chart = page.getByTestId('sweep-chart')
  await chart.scrollIntoViewIfNeeded()
  const canvas = await chart.locator('canvas').boundingBox()
  // 画布左衬 4 + x 轴 48 = 52（y 轴竖排标签已随布局精简移除，12-07）；右衬 12
  const plotLeft = (canvas?.x ?? 0) + 52
  const plotW = (canvas?.width ?? 0) - 70 - 12
  const y = (canvas?.y ?? 0) + (canvas?.height ?? 0) / 2
  await page.mouse.move(plotLeft + plotW * 0.25, y)
  await page.mouse.down()
  await page.mouse.move(plotLeft + plotW * 0.6, y, { steps: 6 })
  await page.mouse.up()
  // 拖后读数变化（data-threshold 即读数）且线位=读数（曾因 valToPos 坐标
  // 系误加 bbox.left，线画在错误位置；拖拽值路径曾双重扣轴宽＝0.4x 偏移）
  const thr = page.getByTestId('threshold-panel').getByLabel('阈值')
  await expect.poll(async () => Number(await thr.inputValue())).toBeGreaterThan(0.55)
  const frac = await chart.locator('.sweep-canvas-host').getAttribute('data-line-frac')
  await expect.poll(async () => Math.abs(Number(frac) - Number(await thr.inputValue())))
    .toBeLessThan(0.02)
  await expect.poll(async () =>
    Number(await thr.inputValue()) - Number(await chart.getAttribute('data-threshold') ?? '0'))
    .toBeLessThan(1e-6)
})

test('维度下拉可切换且轴信息随维度变化', async ({ page }) => {
  await openReview(page)
  await runReview(page)
  await expect(page.getByTestId('sweep-chart')).toBeVisible()
  // antd 5 的 Select 在外层与内层 input 上都有 aria-label，按类名点外层
  await page.getByTestId('threshold-panel').locator('.threshold-dim').click()
  await page.locator('.ant-select-dropdown .ant-select-item-option', { hasText: '面积' }).click()
  await expect(page.getByTestId('threshold-panel')).toContainText('面积')
  await expect(page.getByTestId('sweep-chart')).toBeVisible()
})

test('双击缩略图打开单图结果窗', async ({ page }) => {
  await openReview(page)
  await runReview(page)
  await page.getByTestId('group-over').locator('.thumb').first().dblclick()
  await expect(page.getByTestId('result-view-canvas')).toBeVisible()
  // forceRender 后复判/AB 弹窗 DOM 常驻（隐藏），标题须按文本过滤到单图结果窗
  await expect(page.locator('.ant-modal-title').filter({ hasText: '检测结果' })).toContainText('检测结果')
  // antd 5 Modal 关闭钮 aria-label 为 Close（不随 locale 翻译），按类名点（仅可见者）
  await page.locator('.ant-modal-close:visible').click()
  // forceRender 下弹窗 DOM 常驻（关闭即隐藏、canvas 位图清空），断言改为不可见
  await expect(page.getByTestId('result-view-canvas')).toBeHidden()
})
