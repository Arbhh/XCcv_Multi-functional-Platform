import { test, expect } from '@playwright/test'

// 冒烟 2：主界面 1:1 对齐 Qt HomeWindow（二十轮重做后卡片墙已删除）。
// 左侧导航（AI平台/传统平台/流程图/部署平台）+ 底部系统区（设置/使用文档/关于）
// + 顶栏（品牌/页标题/搜索/服务胶囊）+ AI 页（Hero + 最近项目 + 2×2 平台卡）。
test('主界面形态对齐 Qt', async ({ page }) => {
  await page.goto('/?bridge=mock')
  await expect(page.locator('.home-shell')).toHaveCount(1)
  // 侧栏导航 4 项 + 底部系统区 3 项（标注平台为独立窗口，不进主界面侧栏）
  await expect(page.locator('.home-nav .home-nav-btn')).toHaveCount(4)
  await expect(page.locator('.home-nav .home-nav-btn').first()).toContainText('AI平台')
  await expect(page.locator('.home-nav .home-nav-btn', { hasText: '标注平台' })).toHaveCount(0)
  await expect(page.locator('.home-nav .home-nav-btn', { hasText: '传统平台' })).toHaveCount(1)
  await expect(page.locator('.home-nav .home-nav-btn', { hasText: '流程图' })).toHaveCount(1)
  await expect(page.locator('.home-nav .home-nav-btn', { hasText: '部署平台' })).toHaveCount(1)
  await expect(page.locator('.home-nav-foot .home-nav-btn', { hasText: '设置' })).toHaveCount(1)
  await expect(page.locator('.home-nav-foot .home-nav-btn', { hasText: '使用文档' })).toHaveCount(1)
  await expect(page.locator('.home-nav-foot .home-nav-btn', { hasText: '关于' })).toHaveCount(1)
  // 顶栏：品牌 + 页标题 + 搜索框 + 服务胶囊
  await expect(page.locator('.home-brand-big')).toHaveText('XCcv')
  await expect(page.locator('.home-page-title')).toHaveText('AI 平台')
  await expect(page.locator('.home-search')).toHaveCount(1)
  await expect(page.locator('.home-service-chip')).toContainText('推理服务未运行')
  // AI 页：Hero + 平台卡（2×2 四卡，Qt _PLATFORMS 同款文案）
  await expect(page.locator('.home-hero-title')).toContainText('欢迎使用 XC视觉多功能平台')
  await expect(page.locator('.home-grid .home-card')).toHaveCount(4)
  await expect(page.locator('.home-card[data-platform="annotation"]')).toContainText('标注平台')
  await expect(page.locator('.home-card[data-platform="training"]')).toContainText('训练平台')
  await expect(page.locator('.home-card[data-platform="testing"]')).toContainText('测试平台')
  await expect(page.locator('.home-card[data-platform="tools"]')).toContainText('模型工具')
  // 批次徽章（测试平台批/训练与工具批）必须绝迹——已整体移除不保留
  await expect(page.locator('.badge')).toHaveCount(0)
  await expect(page.getByText(/批$/)).toHaveCount(0)
})

test('导航切换页面栈与页标题跟随', async ({ page }) => {
  await page.goto('/?bridge=mock')
  // 传统平台 → 算子工作台页内嵌
  await page.locator('.home-nav .home-nav-btn', { hasText: '传统平台' }).click()
  await expect(page.locator('.home-page-title')).toHaveText('传统平台')
  await expect(page.locator('.wb-page')).toBeVisible()
  // 部署平台 → 部署页内嵌
  await page.locator('.home-nav .home-nav-btn', { hasText: '部署平台' }).click()
  await expect(page.locator('.home-page-title')).toHaveText('部署平台')
  await expect(page.getByTestId('deploy-card')).toHaveCount(3)
  // 流程图页
  await page.locator('.home-nav .home-nav-btn', { hasText: '流程图' }).click()
  await expect(page.locator('.home-page-title')).toHaveText('流程图')
})

test('全局禁用文字选中：非输入元素 user-select=none，输入框保留 text', async ({ page }) => {
  await page.goto('/?bridge=mock')
  const us = (sel: string) => page.locator(sel).first()
    .evaluate((el) => getComputedStyle(el).userSelect)
  // 非输入类界面元素（导航按钮 / 平台卡 / 页标题 / 正文）一律禁选
  expect(await us('.home-nav-btn')).toBe('none')
  expect(await us('.home-card')).toBe('none')
  expect(await us('.home-page-title')).toBe('none')
  expect(await us('.home-hero-title')).toBe('none')
  // 输入框保留可选中，避免无法编辑/复制粘贴
  expect(await us('.home-search')).toBe('text')
})

test('AI 页搜索过滤平台卡与最近项目', async ({ page }) => {
  await page.goto('/?bridge=mock')
  await page.locator('.home-search').fill('训练')
  await expect(page.locator('.home-grid .home-card')).toHaveCount(1)
  await expect(page.locator('.home-card[data-platform="training"]')).toBeVisible()
  // Hero 搜索态隐藏（对齐 Qt _apply_search）
  await expect(page.locator('.home-hero')).toHaveCount(0)
  await page.locator('.home-search').fill('')
  await expect(page.locator('.home-grid .home-card')).toHaveCount(4)
  await expect(page.locator('.home-hero')).toHaveCount(1)
})
