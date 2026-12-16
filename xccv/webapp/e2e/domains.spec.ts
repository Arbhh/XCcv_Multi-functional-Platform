import { test, expect, type Page } from '@playwright/test'

/** 浏览器开发态经 ?route= 锚定进入；mock 桥提供与
 *  桌面壳同构的确定性数据。域注册表 id → 壳路由名映射（modeltools→tools）。 */
const ROUTE_OF: Record<string, string> = { deploy: 'deploy', modeltools: 'tools' }
async function openDomain(page: Page, domain: string) {
  await page.goto(`/?bridge=mock&route=${ROUTE_OF[domain] ?? domain}`)
}

test('部署：卡片墙进入 → 推理服务状态与接口清单渲染', async ({ page }) => {
  await openDomain(page, 'deploy')
  await expect(page.getByTestId('deploy-home')).toBeVisible()
  await expect(page.getByTestId('deploy-card')).toHaveCount(3)
  await expect(page.locator('.deploy-home-foot')).toContainText('最小化到系统托盘')

  await page.locator('[data-testid="deploy-card"][data-view="service"]').click()
  await expect(page.getByTestId('service-view')).toBeVisible()
  await expect(page.locator('.deploy-status-dot').first()).toHaveAttribute('data-status', 'stopped')
  await expect(page.getByTestId('service-host')).toHaveValue('127.0.0.1')
  await expect(page.getByTestId('api-list')).toContainText('/v1/health')
  await expect(page.getByTestId('service-gpu-bar')).toBeVisible()
  await expect(page.getByTestId('service-gpu-line')).toContainText('GPU')
  await expect(page.getByTestId('service-gpu-text')).toBeVisible()

  // 独立窗口形态：?view= 直达且不带返回按钮
  await page.goto('/?bridge=mock&route=deploy&view=service')
  await expect(page.getByTestId('service-view')).toBeVisible()
  await expect(page.locator('.deploy-back')).toHaveCount(0)
})

test('模型工具：卡片墙进入 → 剪枝表单字段齐备', async ({ page }) => {
  await openDomain(page, 'modeltools')
  await expect(page.getByTestId('tools-home')).toBeVisible()
  await expect(page.getByTestId('tool-card')).toHaveCount(4)
  await expect(page.locator('[data-testid="tool-card"][data-view="defectgen"]')).toBeVisible()

  await page.locator('[data-testid="tool-card"][data-view="prune"]').click()
  await expect(page.getByTestId('prune-view')).toBeVisible()
  await expect(page.getByTestId('prune-project')).toBeVisible()
  await expect(page.getByTestId('prune-record')).toBeVisible()
  await expect(page.getByTestId('prune-mode')).toContainText('训练前剪枝')
  await expect(page.getByTestId('prune-ratio')).toHaveValue('30 %')
  await expect(page.getByTestId('prune-start')).toBeVisible()
  await expect(page.getByTestId('prune-kill')).toBeDisabled()

  // 独立窗口形态：?view=accel 直达加速窗
  await page.goto('/?bridge=mock&route=tools&view=accel')
  await expect(page.getByTestId('accel-view')).toBeVisible()
  await expect(page.getByTestId('accel-target')).toBeVisible()
  await expect(page.getByTestId('accel-export')).toBeVisible()
})

test('数据网格：缩略图渲染 + 只看未标注筛选与计数', async ({ page }) => {
  await page.goto('/src/pages/grid/harness.html#bridge=mock&view=grid&dataset=E:/demo/images')
  await expect(page.getByTestId('data-grid')).toBeVisible()
  await expect(page.getByTestId('grid-thumb').first()).toBeVisible()
  await expect(page.getByTestId('grid-counter')).toContainText('48')
  await expect(page.getByTestId('grid-thumb').first().locator('img')).toBeVisible()

  const unlabeledBox = page.locator('label.ant-checkbox-wrapper', { hasText: '未标注' }).locator('input')
  await unlabeledBox.check()
  await expect(page.getByTestId('grid-counter')).toContainText('10')
  await expect(page.getByTestId('grid-thumb')).toHaveCount(10)
  await expect(page.getByTestId('grid-thumb').first()).toHaveAttribute('data-state', 'unlabeled')

  await unlabeledBox.uncheck()
  await page.getByTestId('grid-label').click()
  await page.locator('.ant-select-item-option', { hasText: 'defect_b' }).click()
  await expect(page.getByTestId('grid-empty')).toBeVisible()
})

test('实验对比：独立窗四块（参数/指标/双曲线/混淆矩阵）渲染', async ({ page }) => {
  await page.goto(
    '/src/pages/grid/harness.html#bridge=mock&view=compare&project=Demo&runs=run_a,run_b')
  await expect(page.getByTestId('compare-view')).toBeVisible()
  await expect(page.getByTestId('compare-legend').locator('.grid-legend-item')).toHaveCount(2)

  await expect(page.getByTestId('compare-config')).toBeVisible()
  // 参数行数 = PARAM_ORDER 全集（含免训练范式与各模型家族独立参数；
  // 此前 20 行为模型种类未独立适配前的旧口径）
  await expect(page.getByTestId('compare-config').locator('tbody tr')).toHaveCount(32)
  await expect(page.getByTestId('compare-config').locator('.grid-diff-row').first()).toBeVisible()
  await expect(page.getByTestId('compare-final')).toBeVisible()
  await expect(page.getByTestId('compare-final').locator('tbody tr').first()).toBeVisible()

  await expect(page.getByTestId('compare-loss').locator('canvas').first()).toBeVisible()
  await expect(page.getByTestId('compare-metric').locator('canvas').first()).toBeVisible()
  await expect(page.getByTestId('compare-cm')).toBeVisible()
  await expect(page.getByTestId('compare-cm').locator('.echart-host, canvas').first()).toBeVisible()
})
