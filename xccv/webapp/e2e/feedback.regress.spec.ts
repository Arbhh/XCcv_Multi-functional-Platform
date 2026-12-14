import { test, expect, type Page } from '@playwright/test'

/** 体验修补回归锁：部署页 1280×780 零横向滚动；划分环环心单行百分比
 * 不裁切；EN 态任务徽章/模型下拉说明走映射层不漏中文。 */
test.setTimeout(60_000)

async function openEn(page: Page, route: string) {
  await page.goto(`/?bridge=mock&route=${route}`)
  // 走真实切换链路（bootstrap 平台偏好会覆盖 localStorage，直接写存储无效）
  await page.locator('.shell-tools .seg-btn', { hasText: 'English' }).click()
  await expect(page.locator('.shell-tools .seg-btn-on', { hasText: 'English' })).toHaveCount(1)
}

test('部署页 1280x780 无横向溢出（三卡自适应）', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 780 })
  await page.goto('/?bridge=mock&route=deploy')
  await expect(page.getByTestId('deploy-card')).toHaveCount(3)
  const m = await page.evaluate(() => {
    const grid = document.querySelector('.deploy-card-grid') as HTMLElement
    const body = document.querySelector('.home-body') as HTMLElement | null
    return {
      docScroll: document.documentElement.scrollWidth,
      docClient: document.documentElement.clientWidth,
      gridScroll: grid?.scrollWidth ?? 0,
      gridClient: grid?.clientWidth ?? 0,
      bodyScroll: body?.scrollWidth ?? 0,
      bodyClient: body?.clientWidth ?? 0,
    }
  })
  expect(m.docScroll).toBeLessThanOrEqual(m.docClient)
  expect(m.gridScroll).toBeLessThanOrEqual(m.gridClient)
  expect(m.bodyScroll).toBeLessThanOrEqual(m.bodyClient)
})

test('划分环环心为单行百分比（窄环带不裁切）', async ({ page }) => {
  await page.goto('/?bridge=mock&route=training')
  await page.getByTestId('project-card').first().click()
  await expect(page.getByTestId('project-view')).toBeVisible()
  await expect(page.getByTestId('stats-split').locator('canvas').first()).toBeVisible()
  const shape = await page.evaluate(() => {
    const host = document.querySelector('[data-testid="stats-split"]') as
      (HTMLElement & { __xcOption?: Record<string, unknown> }) | null
    const g = (host?.__xcOption?.graphic ?? []) as Array<{ style?: { text?: string; fontSize?: number } }>
    return { text: g[0]?.style?.text ?? '', fontSize: g[0]?.style?.fontSize ?? 0 }
  })
  expect(shape.text).toMatch(/^\d+%$/)
  expect(shape.text).not.toContain('\n')
  expect(shape.fontSize).toBeGreaterThanOrEqual(16)
})

test('EN 态任务徽章走映射层（不漏中文）', async ({ page }) => {
  await openEn(page, 'training')
  await expect(page.getByTestId('project-card').first()).toBeVisible()
  const badges = await page.locator('.project-card .badge').allTextContents()
  expect(badges.length).toBeGreaterThan(0)
  for (const b of badges) {
    expect(b).not.toMatch(/[\u4e00-\u9fff]/)
  }
  expect(badges).toContain('Segmentation')
})

test('EN 态模型下拉说明走映射层（不漏中文）', async ({ page }) => {
  await openEn(page, 'training')
  await expect(page.getByTestId('project-card').first()).toBeVisible()
  await page.getByTestId('training-create').click()
  const modal = page.locator('.ant-modal', { hasText: 'Create Project' })
  await modal.locator('.ant-select').nth(1).click()
  await expect(page.locator('.ant-select-item-option').first()).toBeVisible()
  const opts = await page.locator('.ant-select-item-option').allTextContents()
  for (const o of opts) {
    expect(o).not.toMatch(/[\u4e00-\u9fff]/)
  }
})
