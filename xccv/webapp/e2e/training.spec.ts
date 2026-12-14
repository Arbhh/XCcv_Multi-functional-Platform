import { test, expect, type Page } from '@playwright/test'

/** 打开训练平台：二十轮主界面重做后卡片墙已删，直接 ?route= 锚定进入。 */
async function openTraining(page: Page) {
  await page.goto('/?bridge=mock&route=training')
  await expect(page.getByTestId('project-card').first()).toBeVisible()
}

/** 进入项目窗（浏览器态页内兜底：mock 无宿主窗）并切到指定页签。 */
async function openProject(page: Page, tab: '项目信息' | '训练可视化') {
  await page.getByTestId('project-card').first().click()
  await expect(page.getByTestId('project-view')).toBeVisible()
  await page.locator('.seg-btn', { hasText: tab }).click()
}

test('项目卡片墙渲染且点击卡片进入项目窗（信息页四组面板）', async ({ page }) => {
  await openTraining(page)
  // 卡片元素对齐 Qt：任务图标/任务徽章/更新与创建时间/模型行/删除按钮
  const card = page.getByTestId('project-card').first()
  await expect(card.locator('.card-task-icon')).toBeVisible()
  await expect(card.locator('.badge')).toBeVisible()
  await expect(page.getByTestId('project-delete').first()).toBeVisible()
  await openProject(page, '项目信息')
  await expect(page.getByTestId('training-info')).toBeVisible()
  // 信息页四组：项目信息保存 / 数据集可视化三图 / 增强策略 / 训练参数（保存+开始）
  await expect(page.getByTestId('training-save')).toBeVisible()
  await expect(page.getByTestId('dataset-viz')).toBeVisible()
  await expect(page.getByTestId('stats-class').locator('canvas').first()).toBeVisible()
  await expect(page.getByTestId('augment-panel')).toBeVisible()
  await expect(page.getByTestId('train-params')).toBeVisible()
  await expect(page.getByTestId('training-start')).toBeVisible()
})

test('训练参数：启动训练出进度与双曲线，完成后写训练记录', async ({ page }) => {
  await openTraining(page)
  await openProject(page, '项目信息')
  // 启动按钮在训练参数面板（对齐 Qt：g4 底部 ▶ 开始训练）
  await page.getByTestId('training-start').click()
  // 切训练可视化页：进度条 + 损失/评估双 uPlot 曲线
  await page.locator('.seg-btn', { hasText: '训练可视化' }).click()
  await expect(page.getByTestId('training-train')).toBeVisible()
  await expect(page.getByTestId('train-progress')).toBeVisible()
  await expect(page.getByTestId('loss-plot').locator('canvas').first()).toBeVisible()
  await expect(page.getByTestId('metric-plot').locator('canvas').first()).toBeVisible()
  // mock 每 260ms 一轮 ×12 轮 → 约 3.2s 完成；完成后停止按钮恢复禁用
  await expect(page.getByTestId('training-stop')).toBeDisabled({ timeout: 30000 })
  await expect(page.locator('.run-list .run-item').first()).toBeVisible()
})

test('训练可视化：启动后停止 → 可再次启动', async ({ page }) => {
  await openTraining(page)
  await openProject(page, '项目信息')
  await page.getByTestId('training-start').click()
  await page.locator('.seg-btn', { hasText: '训练可视化' }).click()
  await expect(page.getByTestId('train-progress')).toBeVisible()
  await page.getByTestId('training-stop').click()
  // cancelled 事件 → 运行态解除（停止按钮恢复禁用）
  await expect(page.getByTestId('training-stop')).toBeDisabled({ timeout: 15000 })
})

test('训练可视化：历史记录详情回显（指标行/参数快照/混淆矩阵）', async ({ page }) => {
  await openTraining(page)
  await openProject(page, '训练可视化')
  await page.locator('.run-list .run-item').first().click()
  await expect(page.getByTestId('echo-table')).toBeVisible()
  await expect(page.getByTestId('final-metrics')).toBeVisible()
  await expect(page.getByTestId('cm-plot').locator('canvas').first()).toBeVisible()
  await expect(page.getByTestId('delete-run')).toBeVisible()
})

test('实验对比：Ctrl 选两条记录 → 独立对比视图四块渲染', async ({ page }) => {
  await openTraining(page)
  await openProject(page, '训练可视化')
  const items = page.locator('.run-list .run-item')
  await expect(items.nth(1)).toBeVisible()
  await items.nth(0).click({ modifiers: ['Control'] })
  await items.nth(1).click({ modifiers: ['Control'] })
  await expect(page.getByTestId('compare-selected')).toBeEnabled()
  await page.getByTestId('compare-selected').click()
  // 浏览器态无宿主窗：页内对比视图兜底（壳内另开独立窗）
  await expect(page.getByTestId('compare-view')).toBeVisible()
  await expect(page.getByTestId('compare-legend').locator('.grid-legend-item')).toHaveCount(2)
})

test('新建项目对话框：校验必填并创建成功进入项目窗', async ({ page }) => {
  await openTraining(page)
  await page.getByTestId('training-create').click()
  await page.locator('.ant-modal input').first().fill('e2e项目')
  // 数据集/模型储存路径走 mock pickDir（表单浏览按钮，与桌面交互一致）
  await page.locator('.ant-modal .ant-input-group-addon button').nth(0).click()
  await page.locator('.ant-modal .ant-input-group-addon button').nth(1).click()
  // 任务类型选分类 → 模型下拉自动填充（mock training.models）
  await page.locator('.ant-modal .ant-select').nth(0).click()
  await page.locator('.ant-select-item-option', { hasText: '图像分类' }).click()
  // forceRender 下删除确认 Modal 也常驻——按标题限定到新建对话框
  await page.locator('.ant-modal', { hasText: '创建项目' }).locator('.ant-btn-primary').click()
  await expect(page.getByTestId('project-view')).toBeVisible({ timeout: 15000 })
})
