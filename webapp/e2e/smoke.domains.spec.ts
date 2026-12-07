import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { test, expect } from '@playwright/test'

const commonZh = JSON.parse(
  readFileSync(fileURLToPath(new URL('../locales/zh/common.json', import.meta.url)), 'utf8'),
) as { domainMeta: Record<string, { title: string }> }

// 冒烟 2：功能域注册表九域卡片全部渲染（标题 + 里程碑徽标，文案走资源表）。
test('功能域卡片全部渲染', async ({ page }) => {
  await page.goto('/')
  const grid = page.locator('.domain-grid')
  await expect(grid.locator('.card')).toHaveCount(9)
  for (const [id, meta] of Object.entries(commonZh.domainMeta)) {
    const card = grid.locator(`.card[data-domain="${id}"]`)
    await expect(card.locator('h2')).toHaveText(meta.title)
    await expect(card.locator('.badge')).not.toHaveText('')
  }
  // 测试平台已开放：卡片可点击进入；其余域随迁移开放
  await expect(grid.locator('.card[data-domain="testing"]')).toHaveClass(/card-open/)
  await expect(grid.locator('.card[data-domain="training"] .card-state')).toHaveText('随迁移开放')
})
