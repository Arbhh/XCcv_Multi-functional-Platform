import { test, expect, type Page } from '@playwright/test'

/** 训练平台修复批回归锁：新建项目模型列表、尺寸分布圆函数透传（结构锁）、
 * 图表缩窗自适应、图表元素下拉框、悬停竖虚线吸附最近轮次、
 * 训练中新增轮次悬停出值。 */

/** 打开训练平台：?route= 锚定进入（与 training.spec 同口径）。 */
async function openTraining(page: Page) {
  await page.goto('/?bridge=mock&route=training')
  await expect(page.getByTestId('project-card').first()).toBeVisible()
}

// 并行负载下 goto+首渲染较慢：单测放宽到 60s（30s 默认曾在多 worker 下溢出）
test.setTimeout(60_000)

/** 进入项目窗（浏览器态页内兜底）并切到指定页签。 */
async function openProject(page: Page, tab: '项目信息' | '训练可视化') {
  await page.getByTestId('project-card').first().click()
  await expect(page.getByTestId('project-view')).toBeVisible()
  await page.locator('.seg-btn', { hasText: tab }).click()
}

/** 训练可视化页选中历史记录并等损失曲线就绪（默认自动选中最新记录）。 */
async function openHistoryCurves(page: Page) {
  await openProject(page, '训练可视化')
  await expect(page.getByTestId('loss-plot').locator('canvas').first()).toBeVisible()
  await expect(page.getByTestId('metric-plot').locator('canvas').first()).toBeVisible()
}

test('新建项目：模型下拉有数据（首调预热 + loading 反馈）', async ({ page }) => {
  await openTraining(page)
  await page.getByTestId('training-create').click()
  // 默认任务 Detection：fillModels 即时填充（mock）；桌面壳由后端预热兜底
  const modal = page.locator('.ant-modal', { hasText: '创建项目' })
  await modal.locator('.ant-select').nth(1).click()
  await expect(page.locator('.ant-select-item-option').first()).toBeVisible()
  await expect(page.locator('.ant-select-item-option')).toHaveCount(2)
})

test('尺寸分布圆：symbolSize/tooltip 函数原样透传到 ECharts（结构锁）', async ({ page }) => {
  await openTraining(page)
  await openProject(page, '项目信息')
  await expect(page.getByTestId('stats-dim').locator('canvas').first()).toBeVisible()
  const shape = await page.evaluate(() => {
    const host = document.querySelector('[data-testid="stats-dim"]') as
      (HTMLElement & { __xcOption?: Record<string, unknown> }) | null
    const opt = host?.__xcOption ?? {}
    const series = (opt.series ?? []) as Array<Record<string, unknown>>
    // tooltip.formatter 在 option 顶层、symbolSize 在 series 层（DatasetCharts 同构）
    return {
      symbolSize: typeof series[0]?.symbolSize,
      formatter: typeof (opt.tooltip as Record<string, unknown> | undefined)?.formatter,
    }
  })
  // JSON 序列化会把函数剥掉（历史 bug：全部圆同尺寸）——必须原对象透传
  expect(shape.symbolSize).toBe('function')
  expect(shape.formatter).toBe('function')
})

test('图表元素筛选下拉：勾选 mAP@50-95、取消 Top-1，图例随选随变', async ({ page }) => {
  await openTraining(page)
  await openHistoryCurves(page)
  const picker = page.getByTestId('metric-series-picker')
  await expect(picker).toBeVisible()
  await picker.click()
  const panel = page.locator('.series-picker-panel')
  await expect(panel).toBeVisible()
  // 勾选即生效，面板保持打开便于连续增删
  await panel.locator('.ant-checkbox-wrapper', { hasText: 'mAP@50-95' }).click()
  const legend = page.getByTestId('metric-plot').locator('.chart-legend')
  await expect(legend).toContainText('mAP@50-95')
  await expect(legend).toContainText('Top-1')
  await panel.locator('.ant-checkbox-wrapper', { hasText: 'Top-1' }).click()
  await expect(legend).not.toContainText('Top-1')
  await expect(legend).toContainText('mAP@50-95')
})

test('悬停竖虚线吸附最近轮次：邻近两位置准星位移不变', async ({ page }) => {
  await openTraining(page)
  await openHistoryCurves(page)
  const canvas = page.getByTestId('loss-plot').locator('canvas').first()
  const box = await canvas.boundingBox()
  if (!box) throw new Error('loss-plot canvas 未就绪')
  const readTx = () => page.evaluate(() => {
    const vl = document.querySelector('[data-testid="loss-plot"] .u-cursor-x') as HTMLElement | null
    return vl?.style.transform ?? ''
  })
  // 同一轮次 ±10px 内两次悬停（15 轮间距 ≈30px，10px 必属同一最近轮）：
  // 吸附 = 两次 transform 相同；若跟随原始鼠标位则必不相同。
  // 1:1 图高下画布远超视口：悬停 y 钳在视口内（横坐标决定吸附轮次）
  const hoverY = Math.min(box.y + box.height * 0.5, 650)
  await page.mouse.move(box.x + box.width * 0.55, hoverY)
  await expect(page.getByTestId('loss-plot').locator('.chart-tip')).toBeVisible()
  const tx1 = await readTx()
  await page.mouse.move(box.x + box.width * 0.55 + 10, hoverY)
  const tx2 = await readTx()
  expect(tx1).not.toBe('')
  expect(tx1).toBe(tx2)
  // 吸附位应为准星原始坐标系的整数像素（Math.round 落点）
  expect(tx1).toMatch(/translateX\(\d+px\)|translate\(\d+px/)
})

test('训练中新增轮次悬停出值： setData 后实例数据可读', async ({ page }) => {
  await openTraining(page)
  await openProject(page, '项目信息')
  await page.getByTestId('training-start').click()
  await page.locator('.seg-btn', { hasText: '训练可视化' }).click()
  await expect(page.getByTestId('train-progress')).toBeVisible()
  // mock 260ms/轮：等若干轮追加后（挂载后 setData 的新索引）悬停取值
  await page.waitForTimeout(1600)
  const canvas = page.getByTestId('loss-plot').locator('canvas').first()
  const box = await canvas.boundingBox()
  if (!box) throw new Error('loss-plot canvas 未就绪')
  // 1:1 图高：悬停 y 钳在视口内（横坐标决定取值轮次）
  await page.mouse.move(box.x + box.width * 0.85, Math.min(box.y + box.height * 0.5, 650))
  const tip = page.getByTestId('loss-plot').locator('.chart-tip')
  await expect(tip).toBeVisible()
  await expect(tip).toContainText('=')
  await expect(tip).toContainText(/\d/)
})

test('图表缩窗自适应：视口收缩后画布宽度跟随缩小', async ({ page }) => {
  await openTraining(page)
  await openHistoryCurves(page)
  const canvas = page.getByTestId('loss-plot').locator('canvas').first()
  const before = (await canvas.boundingBox())?.width ?? 0
  expect(before).toBeGreaterThan(0)
  await page.setViewportSize({ width: 900, height: 720 })
  // fieldset UA min-content 地板已除（min-width:0）：ResizeObserver → setSize
  await expect.poll(async () => (await canvas.boundingBox())?.width ?? 0, {
    timeout: 8000,
  }).toBeLessThan(before - 150)
})

test('权重下载进度到 100% 后不占用训练进度条：阶段提示单独显示并在轮次开始后清除', async ({ page }) => {
  await page.goto('/?bridge=mock&route=training&mockTrainDownload=1')
  await expect(page.getByTestId('project-card').first()).toBeVisible()
  await page.getByTestId('project-card').first().click()
  await expect(page.getByTestId('project-view')).toBeVisible()
  await page.getByTestId('training-start').click()
  await page.locator('.seg-btn', { hasText: '训练可视化' }).click()
  await expect(page.getByTestId('train-progress')).toBeVisible()
  const readPercent = async () => {
    const text = await page.getByTestId('train-progress').locator('.progress-text').innerText()
    return Number((text.match(/(\d+)%/) ?? [])[1] ?? 'NaN')
  }
  const phase = page.getByTestId('training-phase-status')
  // 下载阶段：阶段提示带百分比，但进度条不能被 status.frac 拉到 100%
  await expect(phase).toContainText('正在下载预训练权重')
  await expect(phase).toContainText('100%')
  expect(await readPercent()).toBeLessThan(100)
  // 轮次开始：提示按 Qt _clear_phase_status 清除，进度由轮次/批次接管
  await expect(phase).toBeHidden({ timeout: 6000 })
  await expect.poll(readPercent, { timeout: 6000 }).toBeGreaterThan(0)
  expect(await readPercent()).toBeLessThan(100)
})
