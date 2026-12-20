import { test, expect, type Page } from '@playwright/test'

// 标注平台交互全量：两段式绘制 / 顶点体系 / 撤销栈 / 行内标签选择 /
// 真实层级文件树 / 复选框=已标注刷新 / RGB 实采样 / 上下张 / 守卫 / 显隐 / 缩放模式。
// 画布像素探针用于几何断言（渲染 rAF 合并，用 poll 等待）。

async function openAnnotate(page: Page) {
  await page.goto('/?bridge=mock&route=annotate')
  await expect(page.getByTestId('annot-page')).toBeVisible()
}

async function pickDataset(page: Page) {
  await page.getByTestId('annot-tree-pick').click()
  await expect(page.getByTestId('annot-tree-file').first()).toBeVisible()
}

/** 展开全部目录节点（目录默认收起，对齐原版 QTreeWidget） */
async function expandAllDirs(page: Page) {
  for (let i = 0; i < 6; i++) {
    const collapsed = page.locator('[data-testid="annot-tree-dir"][data-collapsed="1"]')
    const n = await collapsed.count()
    if (n === 0) return
    await collapsed.first().click()
    await page.waitForTimeout(50)
  }
}

/** 状态栏单格的值定位器（格内含标签+值两个 span，只取值） */
function statusValue(page: Page, testid: string) {
  return page.locator(`[data-testid="${testid}"] .annot-status-v`)
}

async function canvasBox(page: Page) {
  const box = await page.getByTestId('annot-canvas-stage').boundingBox()
  expect(box).not.toBeNull()
  return box!
}

/** 读取画布指定屏幕坐标像素（坐标相对 stage 左上角） */
async function pixelAt(page: Page, x: number, y: number): Promise<[number, number, number]> {
  return page.evaluate(([px, py]) => {
    const c = document.querySelector('[data-testid="annot-canvas"]') as HTMLCanvasElement
    const ctx = c.getContext('2d')!
    const dpr = window.devicePixelRatio || 1
    const d = ctx.getImageData(Math.round(px * dpr), Math.round(py * dpr), 1, 1).data
    return [d[0], d[1], d[2]]
  }, [x, y])
}

/** 读取标签列表色块的实际 RGB（顶点颜色与线条类别色一致） */
async function swatchRgb(page: Page, label: string): Promise<[number, number, number]> {
  const css = await page
    .locator(`[data-testid="annot-label-item"][data-label="${label}"] .annot-label-sw`)
    .evaluate((el) => getComputedStyle(el).backgroundColor)
  const nums = (css.match(/\d+/g) ?? []).map(Number)
  return [nums[0] ?? 0, nums[1] ?? 0, nums[2] ?? 0]
}

async function expectVertexAt(page: Page, x: number, y: number, rgb: [number, number, number]) {
  await expect.poll(async () => {
    for (const [dx, dy] of [[0, 0], [2, 0], [-2, 0], [0, 2], [0, -2], [1, 1], [-1, -1], [3, 0]]) {
      const [r, g, b] = await pixelAt(page, x + dx, y + dy)
      if (Math.abs(r - rgb[0]) <= 20 && Math.abs(g - rgb[1]) <= 20 && Math.abs(b - rgb[2]) <= 20) {
        return true
      }
    }
    return false
  }).toBe(true)
}

async function addCard(page: Page, id: string) {
  await page.getByTestId('annot-add-card').click()
  await page.getByTestId(`annot-add-card-${id}`).click()
}

test('独立窗口：主界面保持原交互（侧栏 4 项、标注卡拉起平台不进入页内路由），?route=annotate 为独立平台形态', async ({ page }) => {
  await page.goto('/?bridge=mock')
  // 交互逻辑对齐 Qt：主界面侧栏仍 4 项（标注平台是独立窗口，不进导航栏）
  await expect(page.locator('.home-nav .home-nav-btn')).toHaveCount(4)
  await expect(page.locator('.home-nav .home-nav-btn', { hasText: '标注平台' })).toHaveCount(0)
  await expect(page.locator('.home-nav .home-nav-btn').first()).toContainText('AI平台')
  await expect(page.locator('.home-nav .home-nav-btn', { hasText: '传统平台' })).toHaveCount(1)
  await expect(page.locator('.home-nav .home-nav-btn', { hasText: '流程图' })).toHaveCount(1)
  await expect(page.locator('.home-nav .home-nav-btn', { hasText: '部署平台' })).toHaveCount(1)
  await expect(page.locator('.home-card[data-platform="annotation"]')).toBeVisible()
  await page.locator('.home-card[data-platform="annotation"]').click()
  await expect(page.getByTestId('annot-page')).toHaveCount(0)
  await expect(page).not.toHaveURL(/annotate/)
  await expect(page.locator('.home-shell')).toHaveCount(1)

  // 独立平台窗口形态：非主界面壳（无主界面侧栏），具备独立页容器
  await page.goto('/?bridge=mock&route=annotate')
  await expect(page.getByTestId('annot-page')).toBeVisible()
  await expect(page.locator('.home-shell')).toHaveCount(0)
  await expect(page.locator('.home-side')).toHaveCount(0)
  await expect(page.getByTestId('annot-tree')).toBeVisible()
  await expect(page.getByTestId('annot-stage')).toBeVisible()
  await expect(page.getByTestId('annot-console')).toBeVisible()
  await expect(page.getByTestId('annot-capsule')).toBeVisible()
})

test('独立窗口：dataset 参数自动载入数据集（数据体检「去标注平台处理」透传）', async ({ page }) => {
  await page.goto('/?bridge=mock&route=annotate&dataset=E%3A%2Fdemo%2Fimages')
  await expect(page.getByTestId('annot-page')).toBeVisible()
  // 目录默认收起：可见叶子 = 根目录图（perf_4k）
  await expect(page.getByTestId('annot-tree-file')).toHaveCount(1)
  await expect(page.getByTestId('annot-tree-count')).toHaveText('8/49')
  await expandAllDirs(page)
  await expect(page.getByTestId('annot-tree-file')).toHaveCount(49)
})

test('文件树：真实层级逐级展开/折叠、搜索筛选、复选框=已标注、根目录图片在顶层', async ({ page }) => {
  await openAnnotate(page)
  await expect(page.getByTestId('annot-tree-body')).toContainText('选择数据集目录')
  await pickDataset(page)
  // 目录节点默认收起，三角可逐级展开/折叠
  const dirs = page.getByTestId('annot-tree-dir')
  await expect(dirs).toHaveCount(2)
  await expect(page.getByTestId('annot-tree-file')).toHaveCount(1)
  const firstDir = page.getByTestId('annot-tree-dir').first()
  await expect(firstDir).toHaveAttribute('data-collapsed', '1')
  await firstDir.click()
  await expect(firstDir).toHaveAttribute('data-collapsed', '0')
  await expect(page.getByTestId('annot-tree-file')).toHaveCount(31)
  await firstDir.click()
  await expect(page.getByTestId('annot-tree-file')).toHaveCount(1)
  await firstDir.click()

  await expandAllDirs(page)
  const rows = page.getByTestId('annot-tree-file')
  await expect(rows).toHaveCount(49)
  // 复选框 = 已标注状态（无绿点）
  await expect(page.locator('[data-testid="annot-tree-file"][data-labeled="1"]')).toHaveCount(8)
  await expect(page.locator('[data-testid="annot-tree-file"][data-ok="1"]').first()).toBeVisible()

  await page.getByTestId('annot-tree-search').fill('D2_')
  await expect(rows).toHaveCount(18)
  await page.getByTestId('annot-tree-search').fill('')
  await expect(rows).toHaveCount(49)

  await page.getByTestId('annot-filter-labeled').click()
  await expect(rows).toHaveCount(8)
  await page.getByTestId('annot-filter-unlabeled').click()
  await expect(rows).toHaveCount(41)
  await page.getByTestId('annot-filter-all').click()
  await expect(rows).toHaveCount(49)

  // 左栏收缩/恢复（既有能力保留）
  await page.getByTestId('annot-tree-collapse').click()
  await expect(page.getByTestId('annot-tree')).toHaveCount(0)
  await expect(page.getByTestId('annot-tree-restore')).toBeVisible()
  await page.getByTestId('annot-tree-restore').click()
  await expect(page.getByTestId('annot-tree')).toBeVisible()
})

test('画布：点阵纸底纹、打开图片、矩形两段式绘制、顶点恒显且类色、RGB 实采样、保存后勾选刷新', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  // 画布底纹：点阵纸走 stage 的 CSS 背景，屏幕固定、不进画布坐标计算
  const bg = await page.getByTestId('annot-canvas-stage').evaluate((el) => {
    const cs = getComputedStyle(el)
    return { image: cs.backgroundImage, size: cs.backgroundSize, color: cs.backgroundColor }
  })
  expect(bg.image).toContain('radial-gradient')
  expect(bg.size).toBe('20px 20px')
  expect(bg.color).not.toBe('rgba(0, 0, 0, 0)')
  // 设默认类别（点标签列表行）
  await page.getByTestId('annot-label-item').first().click()

  // 第二张图未标注（i=1 无种子）→ 画完保存后勾选自动点亮
  const rows = page.getByTestId('annot-tree-file')
  await rows.nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  await expect(page.getByTestId('annot-canvas-empty')).toHaveCount(0)
  await expect(rows.nth(1)).toHaveAttribute('data-labeled', '0')
  const vertexRgb = await swatchRgb(page, '黑点')

  const box = await canvasBox(page)
  const cx = box.x + box.width / 2 - box.x
  const cy = box.y + box.height / 2 - box.y

  // RGB 实采样：两个远点像素值不同且格式合法
  await page.mouse.move(box.x + cx, box.y + cy)
  await expect(page.getByTestId('annot-status-coords')).not.toContainText('--')
  const rgb1 = await statusValue(page, 'annot-status-rgb').innerText()
  await page.mouse.move(box.x + cx + 180, box.y + cy + 120)
  // 坐标/RGB 推送经 100ms 节流，等一拍再读
  await page.waitForTimeout(250)
  const rgb2 = await statusValue(page, 'annot-status-rgb').innerText()
  expect(rgb1).toMatch(/^\d+, \d+, \d+$/)
  expect(rgb2).toMatch(/^\d+, \d+, \d+$/)
  expect(rgb1).not.toBe(rgb2)

  // 矩形两段式：第一次点击出预览，第二次点击提交
  await page.getByTestId('annot-tool-rect').click()
  const ax = cx - 150
  const ay = cy - 90
  const bx = cx - 50
  const by = cy - 10
  await page.mouse.click(box.x + ax, box.y + ay)
  // 草稿期间顶点已绘制（第一点，颜色随类别色）
  await expectVertexAt(page, ax, ay, vertexRgb)
  await page.mouse.click(box.x + bx, box.y + by)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(1)
  // 顶点恒显（圆形、类别色）
  await expectVertexAt(page, ax, ay, vertexRgb)
  await expectVertexAt(page, bx, by, vertexRgb)

  // 撤销/重做（撤销栈）
  await page.keyboard.press('Control+z')
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(0)
  await page.keyboard.press('Control+y')
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(1)

  // 保存：无需手动刷新，勾选自动点亮
  await expect(rows.nth(1)).toHaveAttribute('data-labeled', '0')
  await page.getByTestId('annot-fileops-save').click()
  await expect(page.getByTestId('annot-status-save')).toHaveText('已保存')
  await expect(rows.nth(1)).toHaveAttribute('data-labeled', '1')

  // 删光形状再保存：勾选自动熄灭（空标注删除语义）
  await page.getByTestId('annot-obj-del').click()
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(0)
  await page.getByTestId('annot-fileops-save').click()
  await expect(rows.nth(1)).toHaveAttribute('data-labeled', '0')
})

test('画布：多边形逐点绘制/双击闭合、Esc 取消草稿、误点保护', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-label-item').first().click()
  await page.getByTestId('annot-tree-file').first().click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const seeded = await page.getByTestId('annot-obj-item').count()

  const box = await canvasBox(page)
  const cx = box.x + box.width / 2 - box.x
  const cy = box.y + box.height / 2 - box.y

  // 单击矩形起点后 Esc：不产生形状
  await page.getByTestId('annot-tool-rect').click()
  await page.mouse.click(box.x + cx - 120, box.y + cy - 60)
  await page.keyboard.press('Escape')
  const afterEsc = await page.getByTestId('annot-obj-item').count()
  expect(afterEsc).toBe(seeded)

  // 两点击间距过小：误点保护，不产生形状
  await page.mouse.click(box.x + cx - 120, box.y + cy - 60)
  await page.mouse.click(box.x + cx - 118, box.y + cy - 59)
  expect(await page.getByTestId('annot-obj-item').count()).toBe(seeded)

  // 多边形：逐点 + 双击闭合
  await page.getByTestId('annot-tool-polygon').click()
  const px0 = cx + 30
  const py0 = cy - 60
  const maskX = (px0 + cx + 120 + cx + 90) / 3
  const maskY = (py0 + cy - 30 + cy + 60) / 3
  const maskBefore = await pixelAt(page, maskX, maskY)
  await page.mouse.click(box.x + px0, box.y + py0)
  await page.mouse.click(box.x + cx + 120, box.y + cy - 30)
  // 第二个点后移动光标即出现半透明蒙版预览（不等待闭合）
  await page.mouse.move(box.x + cx + 90, box.y + cy + 60)
  await expect.poll(async () => {
    const [r, g, b] = await pixelAt(page, maskX, maskY)
    return Math.abs(r - maskBefore[0]) + Math.abs(g - maskBefore[1]) + Math.abs(b - maskBefore[2])
  }).toBeGreaterThan(30)
  await page.mouse.click(box.x + cx + 90, box.y + cy + 60)
  // 第三点后首点不得恒定空心：鼠标远离时首点外围无白色吸附圈
  const ringBrightness = async () => {
    let best = 0
    for (const [rx, ry] of [[9, 0], [0, 9], [-9, 0], [0, -9], [8, 0], [0, 8]]) {
      const [r, g, b] = await pixelAt(page, px0 + rx, py0 + ry)
      best = Math.max(best, Math.min(r, g, b))
    }
    return best
  }
  await page.mouse.move(box.x + cx - 200, box.y + cy - 160)
  await page.waitForTimeout(60)
  const ringFar = await ringBrightness()
  expect(ringFar).toBeLessThan(210)
  // 鼠标靠近首点闭合容差内才出现白色吸附圈
  await page.mouse.move(box.x + px0 + 2, box.y + py0)
  await expect.poll(ringBrightness).toBeGreaterThan(220)
  await page.mouse.dblclick(box.x + cx + 10, box.y + cy + 40)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(seeded + 1)

  // 多边形 <3 点双击：不提交
  await page.mouse.click(box.x + cx + 140, box.y + cy + 60)
  await page.mouse.dblclick(box.x + cx + 180, box.y + cy + 80)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(seeded + 1)
})

test('画布：圆/直线草稿预览与提交、多边形双击闭合、输入新标签优先新建', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-label-item').first().click()
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const vertexRgb = await swatchRgb(page, '黑点')
  const box = await canvasBox(page)
  const cx = box.width / 2
  const cy = box.height / 2
  const diff = (a: [number, number, number], b: [number, number, number]) =>
    Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2])

  // 圆：草稿画圆而非外接矩形（外接框角点无顶点），半径点有顶点，第二次点击提交
  const circleCornerBefore = await pixelAt(page, cx + 90, cy + 90)
  await page.getByTestId('annot-tool-circle').click()
  await page.mouse.click(box.x + cx, box.y + cy)
  await page.mouse.move(box.x + cx + 90, box.y + cy)
  await expectVertexAt(page, cx + 90, cy, vertexRgb)
  await expect.poll(async () => diff(await pixelAt(page, cx + 90, cy + 90), circleCornerBefore)).toBeLessThan(12)
  await page.mouse.click(box.x + cx + 90, box.y + cy)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(1)

  // 斜线：草稿画线段而非包围矩形（旧外接框角点无顶点），提交成功
  const lineCornerBefore = await pixelAt(page, cx - 150, cy + 140)
  await page.getByTestId('annot-tool-line').click()
  await page.mouse.click(box.x + cx - 150, box.y + cy + 80)
  await page.mouse.move(box.x + cx - 30, box.y + cy + 140)
  await expectVertexAt(page, cx - 30, cy + 140, vertexRgb)
  await expect.poll(async () => diff(await pixelAt(page, cx - 150, cy + 140), lineCornerBefore)).toBeLessThan(12)
  await page.mouse.click(box.x + cx - 30, box.y + cy + 140)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(2)

  // 水平/垂直线可提交（按线段长度校验，不再被包围盒最小边 0 拦截）
  await page.mouse.click(box.x + cx + 20, box.y + cy + 150)
  await page.mouse.click(box.x + cx + 150, box.y + cy + 150)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(3)
  await page.mouse.click(box.x + cx + 160, box.y + cy - 120)
  await page.mouse.click(box.x + cx + 160, box.y + cy)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(4)

  // 多边形：无默认类别 → 双击后草稿闭合填充；输入新标签优先新建（含 IME 组合态保护）
  await addCard(page, 'settings')
  await page.getByTestId('annot-settings-default-label').selectOption('')
  const insideBefore = await pixelAt(page, cx + 90, cy - 65)
  await page.getByTestId('annot-tool-polygon').click()
  await page.mouse.click(box.x + cx + 10, box.y + cy - 150)
  await page.mouse.click(box.x + cx + 150, box.y + cy - 130)
  await page.mouse.click(box.x + cx + 160, box.y + cy - 10)
  await page.mouse.dblclick(box.x + cx + 40, box.y + cy + 20)
  await expect(page.getByTestId('annot-label-picker')).toBeVisible()
  await expect.poll(async () => diff(await pixelAt(page, cx + 90, cy - 65), insideBefore)).toBeGreaterThan(12)
  const input = page.getByTestId('annot-label-picker-input')
  await input.fill('毛')
  await expect(page.getByTestId('annot-label-picker-create')).toBeVisible()
  await input.dispatchEvent('compositionstart')
  await input.press('Enter')
  await expect(page.getByTestId('annot-label-picker')).toBeVisible()
  await input.dispatchEvent('compositionend')
  await input.press('Enter')
  await expect(page.getByTestId('annot-label-picker')).toHaveCount(0)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(5)
  await expect(page.locator('[data-testid="annot-label-item"][data-label="毛"]')).toHaveCount(1)
  await expect(page.getByTestId('annot-obj-item').last().locator('.annot-obj-label')).toHaveText('毛')
})

test('顶点编辑：拖拽顶点改形、撤销恢复几何；Alt+Shift 删点', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-label-item').first().click()
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const vertexRgb = await swatchRgb(page, '黑点')

  const box = await canvasBox(page)
  const cx = box.x + box.width / 2 - box.x
  const cy = box.y + box.height / 2 - box.y

  await page.getByTestId('annot-tool-rect').click()
  const ax = cx - 140
  const ay = cy - 80
  const bx = cx - 40
  const by = cy
  await page.mouse.click(box.x + ax, box.y + ay)
  await page.mouse.click(box.x + bx, box.y + by)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(1)
  await expectVertexAt(page, ax, ay, vertexRgb)

  // 顶点拖拽：命中顶点 → 拖到新位置
  await page.getByTestId('annot-tool-select').click()
  await page.mouse.move(box.x + ax, box.y + ay)
  await page.mouse.down()
  await page.mouse.move(box.x + ax + 60, box.y + ay + 50, { steps: 6 })
  await page.mouse.up()
  const nx = ax + 60
  const ny = ay + 50
  // 光标移开：hover 顶点为白填充，非 hover 才是类别色
  await page.mouse.move(box.x + nx + 130, box.y + ny + 70)
  await expectVertexAt(page, nx, ny, vertexRgb)
  // 原位置不再是顶点
  const [r0, g0, b0] = await pixelAt(page, ax, ay)
  expect(Math.abs(r0 - vertexRgb[0]) + Math.abs(g0 - vertexRgb[1]) + Math.abs(b0 - vertexRgb[2]) > 60).toBe(true)

  // 撤销恢复几何（顶点回到原位）
  await page.keyboard.press('Control+z')
  await expectVertexAt(page, ax, ay, vertexRgb)

  // Alt+Shift+点击顶点删除：矩形仅 2 点，删除受保护，顶点仍在
  await page.mouse.move(box.x + ax, box.y + ay)
  await page.keyboard.down('Alt')
  await page.keyboard.down('Shift')
  await page.mouse.down()
  await page.mouse.up()
  await page.keyboard.up('Shift')
  await page.keyboard.up('Alt')
  await expectVertexAt(page, ax, ay, vertexRgb)
})

test('行内标签选择器：图外点击不触发、先画区域后选标签、取消不产生形状、新建类别入列表', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  // 默认类别 = 无
  await addCard(page, 'settings')
  await page.getByTestId('annot-settings-default-label').selectOption('')
  await expect(page.locator('.annot-label-row.active')).toHaveCount(0)

  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const box = await canvasBox(page)
  const cx = box.x + box.width / 2 - box.x
  const cy = box.y + box.height / 2 - box.y

  await page.getByTestId('annot-tool-rect').click()
  // 图外点击：忽略，不弹标签选择、不产生形状
  await page.mouse.click(box.x + 2, box.y + 2)
  await expect(page.getByTestId('annot-label-picker')).toHaveCount(0)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(0)

  // 第一次点击仅起笔，不弹窗、不产生形状
  await page.mouse.click(box.x + cx - 150, box.y + cy - 80)
  await expect(page.getByTestId('annot-label-picker')).toHaveCount(0)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(0)
  // 第二次点击完成几何 → 光标处弹行内选择器；未选标签不产生形状
  await page.mouse.click(box.x + cx - 40, box.y + cy)
  await expect(page.getByTestId('annot-label-picker')).toBeVisible()
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(0)
  // 取消 → 无形状、草稿清除
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('annot-label-picker')).toHaveCount(0)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(0)

  // 再画一次 → 输入新类别 Enter 创建并提交
  await page.mouse.click(box.x + cx - 150, box.y + cy - 80)
  await page.mouse.click(box.x + cx - 40, box.y + cy)
  await expect(page.getByTestId('annot-label-picker')).toBeVisible()
  await page.getByTestId('annot-label-picker-input').fill('新增标签A')
  await page.keyboard.press('Enter')
  await expect(page.getByTestId('annot-label-picker')).toHaveCount(0)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(1)
  // 新类别入标签列表且画布同色
  await expect(page.locator('[data-testid="annot-label-item"][data-label="新增标签A"]')).toHaveCount(1)

  // 类别重命名：标签列表改名，当前图形状级联改名
  await page.locator('[data-testid="annot-label-rename"][data-label="新增标签A"]').click()
  await page.getByTestId('annot-label-rename-input').fill('新增标签B')
  await page.getByTestId('annot-label-rename-ok').click()
  await expect(page.locator('[data-testid="annot-label-item"][data-label="新增标签B"]')).toHaveCount(1)
  await expect(page.locator('[data-testid="annot-label-item"][data-label="新增标签A"]')).toHaveCount(0)
  await expect(page.getByTestId('annot-obj-item')).toContainText('新增标签B')

  // 类别删除：两段式确认，级联移除当前图该类别形状；撤销可恢复
  await page.locator('[data-testid="annot-label-remove"][data-label="新增标签B"]').click()
  await page.locator('[data-testid="annot-label-remove"][data-label="新增标签B"]').click()
  await expect(page.locator('[data-testid="annot-label-item"][data-label="新增标签B"]')).toHaveCount(0)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(0)
  await page.keyboard.press('Control+z')
  await expect(page.getByTestId('annot-obj-item')).toContainText('新增标签B')
})

test('标注列表：可见性勾选、选中联动、双击编辑、删除；Ctrl 多选与复制粘贴', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-label-item').first().click()
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const box = await canvasBox(page)
  const cx = box.x + box.width / 2 - box.x
  const cy = box.y + box.height / 2 - box.y

  await page.getByTestId('annot-tool-rect').click()
  await page.mouse.click(box.x + cx - 150, box.y + cy - 90)
  await page.mouse.click(box.x + cx - 60, box.y + cy - 10)
  await page.mouse.click(box.x + cx + 30, box.y + cy + 20)
  await page.mouse.click(box.x + cx + 120, box.y + cy + 90)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(2)

  // 可见性勾选
  await page.getByTestId('annot-obj-vis').first().click()
  await expect(page.getByTestId('annot-obj-vis').first()).toHaveAttribute('data-hidden', '1')
  await page.getByTestId('annot-obj-vis').first().click()
  await expect(page.getByTestId('annot-obj-vis').first()).toHaveAttribute('data-hidden', '0')

  // Ctrl 多选 → 复制粘贴
  await page.getByTestId('annot-tool-select').click()
  await page.getByTestId('annot-obj-item').first().click()
  await page.keyboard.down('Control')
  await page.getByTestId('annot-obj-item').nth(1).click()
  await page.keyboard.up('Control')
  await page.keyboard.press('Control+d')
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(4)
  await page.keyboard.press('Control+z')
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(2)
  await page.keyboard.press('Control+c')
  await page.keyboard.press('Control+v')
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(4)

  // 删除选中项（2 个）
  await page.keyboard.press('Delete')
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(2)

  // 双击行编辑标签（行内选择器）
  await page.getByTestId('annot-obj-item').first().dblclick()
  await expect(page.getByTestId('annot-label-picker')).toBeVisible()
  await page.getByTestId('annot-label-picker-input').fill('毛丝')
  await page.keyboard.press('Enter')
  await expect(page.getByTestId('annot-label-picker')).toHaveCount(0)
  await expect(page.getByTestId('annot-obj-item').first()).toContainText('毛丝')
})

test('上下张切换：A/D、Ctrl+Shift+D 复制标注到下一张、未保存守卫', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-label-item').first().click()
  await page.getByTestId('annot-tree-file').first().click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  // 首图为种子标注（2 个矩形）
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(2)

  // D 下一张（无复制）：种子标注属首图，第二张无形状
  await page.keyboard.press('d')
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(0)

  // 回到首张并 Ctrl+Shift+D：复制标注到下一张
  await page.keyboard.press('a')
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(2)
  await page.keyboard.press('Control+Shift+d')
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(2)
  await expect(page.getByTestId('annot-status-save')).toHaveText('未保存')

  // 关闭自动保存 → 点击其它文件弹守卫
  await addCard(page, 'settings')
  await page.getByTestId('annot-settings-autosave').click()
  await page.getByTestId('annot-tree-file').nth(3).click()
  await expect(page.getByTestId('annot-guard-cancel')).toBeVisible()
  await page.getByTestId('annot-guard-cancel').click()
  await expect(page.getByRole('dialog')).not.toBeVisible()
  // 仍停留在当前图（未保存）
  await expect(page.getByTestId('annot-status-save')).toHaveText('未保存')
  // 不保存切换
  await page.getByTestId('annot-tree-file').nth(3).click()
  await page.getByTestId('annot-guard-discard').click()
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(0)
  await expect(page.getByTestId('annot-status-save')).toHaveText('就绪')
})

test('文件树：A/D 切到未展开目录内的图片时自动展开其目录', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  // 目录默认收起，仅根目录图 perf_4k 可见
  await expect(page.getByTestId('annot-tree-file')).toHaveCount(1)
  await page.locator('[data-testid="annot-tree-file"][data-path$="perf_4k.png"]').click()
  await expect(page.getByTestId('annot-status-size')).toContainText('3840×2160')
  // 前一张在收起的「流纹」目录内：按 A 切图后自动展开目录并高亮当前行
  await page.keyboard.press('a')
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const active = page.locator('[data-testid="annot-tree-file"].active')
  await expect(active).toBeVisible()
  await expect(active).toHaveAttribute('data-path', /流纹/)
  await expect(page.locator('[data-testid="annot-tree-dir"][data-path="流纹"]'))
    .toHaveAttribute('data-collapsed', '0')
})

test('缩放模式与显示设置：滚轮锚点缩放、适应窗口/宽度/1:1、保持当前缩放、灰度亮度', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-tree-file').first().click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')

  await page.keyboard.press('Control+0')
  await expect(statusValue(page, 'annot-status-zoom')).toHaveText('100%')
  await page.mouse.move(640, 360)
  await page.mouse.wheel(0, -240)
  await expect(statusValue(page, 'annot-status-zoom')).not.toHaveText('100%')
  await page.keyboard.press('Control+=')
  const zoomed = await statusValue(page, 'annot-status-zoom')
  expect(zoomed).not.toBe('100%')
  await page.keyboard.press('Control+f')
  await expect(statusValue(page, 'annot-status-zoom')).not.toHaveText('100%')

  // 打开图片时保持当前缩放
  await addCard(page, 'settings')
  await page.getByTestId('annot-display-zoom-mode').selectOption('fit')
  // Ctrl+P 切换保持缩放模式，与设置卡片双向同步
  await page.keyboard.press('Control+p')
  await expect(page.getByTestId('annot-display-zoom-mode')).toHaveValue('keepPrev')
  await page.keyboard.press('Control+p')
  await expect(page.getByTestId('annot-display-zoom-mode')).toHaveValue('fit')
  await page.getByTestId('annot-display-zoom-mode').selectOption('keepPrev')
  await page.waitForTimeout(300)
  const before = await statusValue(page, 'annot-status-zoom').innerText()
  await page.getByTestId('annot-tree-file').nth(2).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  await expect(statusValue(page, 'annot-status-zoom')).toHaveText(before)
  await page.keyboard.press('Control+f')

  // 灰度/亮度/对比度滤镜仅显示层
  const canvas = page.getByTestId('annot-canvas')
  await page.getByTestId('annot-card-display').getByRole('checkbox').nth(2).click()
  await expect(canvas).toHaveCSS('filter', /grayscale/)
  // 亮度滑条置最小（Home）→ brightness(50%)
  const brightHandle = page.locator('[data-testid="annot-card-display"] .ant-slider').first()
    .locator('.ant-slider-handle')
  await brightHandle.click()
  await page.keyboard.press('Home')
  await expect(canvas).toHaveCSS('filter', /brightness/)
})

test('4K 大图：真实打开 3840×2160 并可缩放平移（性能门另测）', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  // 根目录图片在顶层（目录收起即可见）
  await page.locator('[data-testid="annot-tree-file"][data-path$="perf_4k.png"]').click()
  await expect(page.getByTestId('annot-status-size')).toContainText('3840×2160')
  const before = await statusValue(page, 'annot-status-zoom').innerText()
  await page.mouse.move(640, 360)
  await page.mouse.wheel(0, -240)
  await expect(statusValue(page, 'annot-status-zoom')).not.toHaveText(before)
  await page.keyboard.press('Control+f')
})

test('文字选中：shift+拖动不选中文件树文字，输入框仍可选中', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  // 非输入元素禁选，搜索输入框保留可选
  const fileUs = await page.getByTestId('annot-tree-file').first()
    .evaluate((el) => getComputedStyle(el).userSelect)
  expect(fileUs).toBe('none')
  const searchUs = await page.getByTestId('annot-tree-search')
    .evaluate((el) => getComputedStyle(el).userSelect)
  expect(searchUs).toBe('text')
  // shift+在文件树文字上拖动：不产生任何选区
  await page.evaluate(() => window.getSelection()?.removeAllRanges())
  const row = await page.getByTestId('annot-tree-file').nth(1).boundingBox()
  expect(row).not.toBeNull()
  await page.keyboard.down('Shift')
  await page.mouse.move(row!.x + 4, row!.y + row!.height / 2)
  await page.mouse.down()
  await page.mouse.move(row!.x + 4, row!.y + row!.height / 2 + 120, { steps: 8 })
  await page.mouse.up()
  await page.keyboard.up('Shift')
  const selected = await page.evaluate(() => window.getSelection()?.toString() ?? '')
  expect(selected).toBe('')
})

test('命中判定：多边形只按实际区域命中，bbox 内凹口不误判（对齐原版 containsPoint）', async ({ page }) => {
  await openAnnotate(page)
  const hit = await page.evaluate(async () => {
    const m = await import('/src/pages/annotate/canvas/hitTest.ts')
    // L 形凹多边形：bbox=[0,0,100,100]，凹口区域 (70,70) 在 bbox 内但不在形状内
    const concave = { label: 'x', shape_type: 'polygon', points: [[0, 0], [100, 0], [100, 30], [30, 30], [30, 100], [0, 100]] }
    const rect = { label: 'x', shape_type: 'rectangle', points: [[0, 0], [100, 100]] }
    const circle = { label: 'x', shape_type: 'circle', points: [[50, 50], [70, 50]] }
    const line = { label: 'x', shape_type: 'line', points: [[0, 50], [100, 50]] }
    const vis = () => true
    return {
      concaveInside: m.hitShape([concave], 15, 15, 1, 6, vis),
      concaveNotch: m.hitShape([concave], 70, 70, 1, 6, vis),
      concaveOutside: m.hitShape([concave], 130, 130, 1, 6, vis),
      rectInside: m.hitShape([rect], 70, 70, 1, 6, vis),
      circleInside: m.hitShape([circle], 55, 50, 1, 6, vis),
      circleCorner: m.hitShape([circle], 5, 5, 1, 6, vis),
      lineOn: m.hitShape([line], 50, 50, 1, 6, vis),
      lineOff: m.hitShape([line], 50, 80, 1, 6, vis),
      vertexStillHit: m.hitVertex([concave], 100, 0, 1, 10, vis),
      edgeStillHit: m.hitEdge([concave], 65, 30, 1, 10, vis),
    }
  })
  expect(hit.concaveInside).toBe(0)
  expect(hit.concaveNotch).toBe(-1)
  expect(hit.concaveOutside).toBe(-1)
  expect(hit.rectInside).toBe(0)
  expect(hit.circleInside).toBe(0)
  expect(hit.circleCorner).toBe(-1)
  expect(hit.lineOn).toBe(0)
  expect(hit.lineOff).toBe(-1)
  expect(hit.vertexStillHit).not.toBeNull()
  expect(hit.edgeStillHit).not.toBeNull()
})

test('设置中心：控件绑定改键/冲突提示/恢复默认，AI 参数保存并持久化', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  // 左上角齿轮打开设置中心
  await page.getByTestId('annot-settings-open').click()
  await expect(page.getByTestId('annot-settings-modal')).toBeVisible()
  const rectBtn = page.getByTestId('annot-binding-tool.rect')
  await expect(rectBtn).toHaveText('W')
  // 改键：点击进入捕获态，按 R 完成绑定
  await rectBtn.click()
  await expect(rectBtn).toHaveText('按下新按键…')
  await page.keyboard.press('r')
  await expect(rectBtn).toHaveText('R')
  // 冲突：把圆默认 E 绑到已占用的 R → 提示占用方且不生效
  const circleBtn = page.getByTestId('annot-binding-tool.circle')
  await circleBtn.click()
  await page.keyboard.press('r')
  await expect(page.getByTestId('annot-binding-conflict')).toContainText('R')
  await expect(page.getByTestId('annot-binding-conflict')).toContainText('矩形')
  await page.keyboard.press('Escape')
  await expect(circleBtn).toHaveText('E')
  const stored = await page.evaluate(
    () => JSON.parse(localStorage.getItem('xccv.webapp.annotate.prefs') || '{}'),
  )
  expect(stored.keybindings?.['tool.rect']).toBe('r')
  // 关闭设置后按 R 生效：切到矩形工具
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('annot-settings-modal')).toBeHidden()
  await page.keyboard.press('r')
  await expect(page.getByTestId('annot-tool-rect')).toHaveAttribute('aria-pressed', 'true')
  // 恢复默认绑定
  await page.getByTestId('annot-settings-open').click()
  await page.getByTestId('annot-bindings-reset').click()
  await expect(page.getByTestId('annot-binding-tool.rect')).toHaveText('W')
  // AI 参数页签：改设备与候选选择并保存 → 关闭 + 提示 + 持久化
  await page.getByTestId('annot-settings-tab-ai').click()
  await expect(page.getByTestId('annot-ai-model')).toBeVisible()
  await page.getByTestId('annot-ai-device').selectOption('cpu')
  await page.getByTestId('annot-ai-pick').selectOption('anchor')
  // AI 复核设置：复核权重选择 + 复核置信度调整（选权重为异步回包，等行文本变化）
  await page.getByTestId('annot-ai-review-conf').fill('0.3')
  await page.getByTestId('annot-ai-pick-review-weights').click()
  const reviewRow = page.locator('.annot-set-row')
    .filter({ has: page.getByTestId('annot-ai-pick-review-weights') })
  await expect(reviewRow).not.toContainText('未选择权重')
  await page.getByTestId('annot-ai-save').click()
  await expect(page.getByTestId('annot-settings-modal')).toBeHidden()
  await expect(page.getByTestId('annot-notice')).toContainText('设置已应用')
  const stored2 = await page.evaluate(
    () => JSON.parse(localStorage.getItem('xccv.webapp.annotate.prefs') || '{}'),
  )
  expect(stored2.ai?.device).toBe('cpu')
  expect(stored2.ai?.pick).toBe('anchor')
  expect(stored2.ai?.review_conf).toBe(0.3)
  expect(String(stored2.ai?.review_weights ?? '')).toBeTruthy()
  await page.getByTestId('annot-settings-open').click()
  await page.getByTestId('annot-settings-tab-ai').click()
  await expect(page.getByTestId('annot-ai-device')).toHaveValue('cpu')
  await expect(page.getByTestId('annot-ai-pick')).toHaveValue('anchor')
  await expect(page.getByTestId('annot-ai-review-conf')).toHaveValue('0.3')
})

test('画笔：B 键切换、笔划生成多边形、右键擦除、撤销恢复', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-label-item').first().click()
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const box = await canvasBox(page)
  const px = box.x + box.width / 2
  const py = box.y + box.height / 2
  // B 键切画笔
  await page.keyboard.press('b')
  await expect(page.getByTestId('annot-tool-brush')).toHaveAttribute('aria-pressed', 'true')
  // 落笔成划 → 轮廓提取 → 新增 1 个多边形对象
  await page.mouse.move(px, py)
  await page.mouse.down()
  await page.mouse.move(px + 30, py + 10, { steps: 4 })
  await page.mouse.up()
  const items = page.getByTestId('annot-obj-item')
  await expect(items).toHaveCount(1)
  await expect(items.first().locator('.annot-obj-type')).toHaveText('多边形')
  const label = await items.first().locator('.annot-obj-label').innerText()
  expect(label.length).toBeGreaterThan(0)
  // 右键擦除同一区域 → 形状被抹除
  await page.mouse.move(px, py)
  await page.mouse.down({ button: 'right' })
  await page.mouse.move(px + 30, py + 10, { steps: 4 })
  await page.mouse.up({ button: 'right' })
  await expect(items).toHaveCount(0)
  // 撤销回到擦除前
  await page.keyboard.press('Control+z')
  await expect(items).toHaveCount(1)
})

test('智能多边形：S 键接入 SAM 编码/解码，点选生成待提交多边形并可确认提交', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-label-item').first().click()
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const box = await canvasBox(page)
  const cx = box.width / 2
  const cy = box.height / 2
  // S 键切智能多边形并自动触发 sam.encode
  await page.keyboard.press('s')
  await expect(page.getByTestId('annot-tool-ai')).toHaveAttribute('aria-pressed', 'true')
  // 左键正点 → 提示点计数与 AI 工具栏出现
  await page.mouse.click(box.x + cx, box.y + cy)
  await expect(page.getByTestId('annot-ai-bar')).toBeVisible()
  await expect(page.getByTestId('annot-ai-count')).toContainText('1')
  // 确认提交 → 生成 1 个多边形形状，AI 工具栏收起
  await page.getByTestId('annot-ai-confirm').click()
  const items = page.getByTestId('annot-obj-item')
  await expect(items).toHaveCount(1)
  await expect(items.first().locator('.annot-obj-type')).toHaveText('多边形')
  await expect(page.getByTestId('annot-ai-bar')).toHaveCount(0)
})

test('SAM 权重未下载：设置标记未下载，首次使用时自动下载（进度横幅）并刷新档位', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  // 设置中心 AI 页签：MobileSAM 标记未下载（mock 模拟缺权重档位）
  await page.getByTestId('annot-settings-open').click()
  await page.getByTestId('annot-settings-tab-ai').click()
  const modelSel = page.getByTestId('annot-ai-model')
  await expect(modelSel.locator('option', {
    hasText: 'MobileSAM (轻量) · 未下载，首次使用时自动下载',
  })).toHaveCount(1)
  await modelSel.selectOption('MobileSAM (轻量)')
  await page.getByTestId('annot-ai-save').click()
  await expect(page.getByTestId('annot-settings-modal')).toBeHidden()
  // 首次按 S 使用：触发自动下载（进度横幅）→ 编码完成横幅消失
  await page.keyboard.press('s')
  await expect(page.getByTestId('annot-tool-ai')).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByTestId('annot-ai-banner')).toContainText('正在下载 AI 模型权重')
  await expect(page.getByTestId('annot-ai-banner')).toHaveCount(0)
  // 档位可用性刷新：设置页不再标记“未下载”
  await page.getByTestId('annot-settings-open').click()
  await page.getByTestId('annot-settings-tab-ai').click()
  await expect(page.getByTestId('annot-ai-model').locator('option', {
    hasText: 'MobileSAM (轻量) · 未下载',
  })).toHaveCount(0)
})

test('智能多边形：解码失败显示错误横幅并解锁，恢复后可重试提交', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-label-item').first().click()
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  // 注入一次解码失败（模拟引擎异常）
  await page.evaluate(async () => {
    const m = await import('/src/bridge/api.ts')
    const api = m.annotateApi as unknown as { samDecode: (...a: unknown[]) => Promise<unknown> }
    ;(window as unknown as { __origSamDecode?: () => Promise<unknown> }).__origSamDecode = api.samDecode
    api.samDecode = () => Promise.reject(new Error('mock decode boom'))
  })
  const box = await canvasBox(page)
  const cx = box.width / 2
  const cy = box.height / 2
  await page.getByTestId('annot-tool-ai').click()
  await page.mouse.click(box.x + cx, box.y + cy)
  // 失败横幅可见且带错误态；交互未锁死（确认按钮可点）
  const banner = page.getByTestId('annot-ai-banner')
  await expect(banner).toContainText('mock decode boom')
  await expect(banner).toHaveClass(/error/)
  // 恢复解码 → 确认重试成功提交
  await page.evaluate(async () => {
    const m = await import('/src/bridge/api.ts')
    const api = m.annotateApi as unknown as { samDecode: (...a: unknown[]) => unknown }
    api.samDecode = (window as unknown as { __origSamDecode: (...a: unknown[]) => unknown })
      .__origSamDecode
  })
  await expect(page.getByTestId('annot-ai-confirm')).toBeEnabled()
  await page.getByTestId('annot-ai-confirm').click()
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(1)
})

test('单张智能标注：L 键选取权重并调用 annot.smart_single 追加形状', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  await page.keyboard.press('l')
  const items = page.getByTestId('annot-obj-item')
  await expect(items).toHaveCount(2)
  await expect(page.getByTestId('annot-notice')).toContainText('新增 2 个目标')
})

test('画笔：拖动时粗细圆环跟随、标签选择期间选区可见、提交轮廓带斜边', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await addCard(page, 'settings')
  await page.getByTestId('annot-settings-default-label').selectOption('')
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const box = await canvasBox(page)
  const cx = box.width / 2
  const cy = box.height / 2
  const hasRingNear = (sx: number, sy: number) => page.evaluate(([x, y]) => {
    const c = document.querySelector('[data-testid="annot-canvas"]') as HTMLCanvasElement
    const ctx = c.getContext('2d')!
    const dpr = window.devicePixelRatio || 1
    for (let r = 3; r <= 28; r++) {
      for (let a = 0; a < 24; a++) {
        const px = Math.round((x + Math.cos(a * Math.PI / 12) * r) * dpr)
        const py = Math.round((y + Math.sin(a * Math.PI / 12) * r) * dpr)
        if (px < 0 || py < 0 || px >= c.width || py >= c.height) continue
        const d = ctx.getImageData(px, py, 1, 1).data
        if (d[0] > 180 && d[1] > 180 && d[2] > 180 && Math.abs(d[0] - d[2]) < 45) return true
      }
    }
    return false
  }, [sx, sy])
  await page.keyboard.press('b')
  await expect(page.getByTestId('annot-tool-brush')).toHaveAttribute('aria-pressed', 'true')
  const rx = cx - 140
  const ry = cy - 100
  const tx = cx + 60
  const ty = cy + 80
  const midX = Math.round((rx + tx) / 2)
  const midY = Math.round((ry + ty) / 2)
  const before = await pixelAt(page, midX, midY)
  // 按下并拖动：拖动过程中圆环跟随到当前指针位置（起笔位置之外）
  await page.mouse.move(box.x + rx, box.y + ry)
  await page.mouse.down()
  await page.mouse.move(box.x + tx, box.y + ty, { steps: 6 })
  await expect.poll(() => hasRingNear(tx, ty)).toBe(true)
  await page.mouse.up()
  // 松开后进入标签选择：待提交画笔区域在画布上可见
  await expect(page.getByTestId('annot-label-picker')).toBeVisible()
  const diff = (a: [number, number, number], b: [number, number, number]) =>
    Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2])
  await expect.poll(async () => diff(await pixelAt(page, midX, midY), before)).toBeGreaterThan(15)
  await page.getByTestId('annot-label-picker-input').fill('笔')
  await page.getByTestId('annot-label-picker-input').press('Enter')
  await expect(page.getByTestId('annot-label-picker')).toHaveCount(0)
  const items = page.getByTestId('annot-obj-item')
  await expect(items).toHaveCount(1)
  await expect(items.first().locator('.annot-obj-type')).toHaveText('多边形')
  // 轮廓经简化：顶点数远少于像素阶梯，且存在斜向连接边
  const info = await page.evaluate(async () => {
    const m = await import('/src/pages/annotate/store.ts')
    const sh = m.useAnnotateStore.getState().shapes[0]
    const pts = sh?.points ?? []
    let diag = 0
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i]
      const b = pts[(i + 1) % pts.length]
      if (Math.abs(b[0] - a[0]) > 1.5 && Math.abs(b[1] - a[1]) > 1.5) diag++
    }
    return { type: sh?.shape_type, n: pts.length, diag }
  })
  expect(info.type).toBe('polygon')
  expect(info.n).toBeLessThan(80)
  expect(info.diag).toBeGreaterThan(0)
})

test('画笔轮廓：斜向笔划按折线简化，不产生像素阶梯', async ({ page }) => {
  await openAnnotate(page)
  const res = await page.evaluate(async () => {
    const m = await import('/src/pages/annotate/brush/contour.ts')
    const w = 64
    const h = 64
    const data = new Uint8Array(w * h)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dx = x - 8
        const dy = y - 8
        const t = Math.max(0, Math.min(1, ((dx * 48 + dy * 48) / (48 * 48 + 48 * 48))))
        const d = Math.hypot(dx - 48 * t, dy - 48 * t)
        if (d <= 4) data[y * w + x] = 1
      }
    }
    const polys = m.traceMaskPolygons({ width: w, height: h, ox: 0, oy: 0, data })
    const pts = polys[0] ?? []
    let diag = 0
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i]
      const b = pts[(i + 1) % pts.length]
      if (Math.abs(b[0] - a[0]) > 1.5 && Math.abs(b[1] - a[1]) > 1.5) diag++
    }
    return { count: polys.length, n: pts.length, diag }
  })
  expect(res.count).toBe(1)
  expect(res.n).toBeGreaterThanOrEqual(3)
  expect(res.n).toBeLessThan(40)
  expect(res.diag).toBeGreaterThan(0)
})

test('文件树右键菜单：一键展开全部目录 / 全部收起', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expect(page.getByTestId('annot-tree-file')).toHaveCount(1)
  // 右键 → 菜单出现 → 展开全部：目录链全开、49 张全部可见
  await page.getByTestId('annot-tree').click({ button: 'right' })
  await expect(page.getByTestId('annot-tree-ctx')).toBeVisible()
  await page.getByTestId('annot-tree-ctx-expand').click()
  await expect(page.getByTestId('annot-tree-ctx')).toHaveCount(0)
  await expect(page.getByTestId('annot-tree-file')).toHaveCount(49)
  await expect(page.getByTestId('annot-tree-dir')).toHaveCount(2)
  for (const dir of await page.getByTestId('annot-tree-dir').all()) {
    await expect(dir).toHaveAttribute('data-collapsed', '0')
  }
  // 再次右键 → 全部收起：回到根目录 1 张
  await page.getByTestId('annot-tree').click({ button: 'right' })
  await expect(page.getByTestId('annot-tree-ctx')).toBeVisible()
  await page.getByTestId('annot-tree-ctx-collapse').click()
  await expect(page.getByTestId('annot-tree-ctx')).toHaveCount(0)
  await expect(page.getByTestId('annot-tree-file')).toHaveCount(1)
})

test('批量预标注：配置弹窗选权重启动、进度横幅可取消、完成刷新列表', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await page.getByTestId('annot-fileops-batch').click()
  await expect(page.getByTestId('annot-batch-modal')).toBeVisible()
  // 选权重（记忆偏好）→ 开始 → 弹窗关闭、进度横幅出现
  await page.getByTestId('annot-batch-pick-weights').click()
  await expect(page.getByTestId('annot-batch-modal')).not.toContainText('未选择权重')
  await page.getByTestId('annot-batch-start').click()
  await expect(page.getByTestId('annot-batch-modal')).toBeHidden()
  await expect(page.getByTestId('annot-batch-bar')).toBeVisible()
  await expect(page.getByTestId('annot-batch-fill')).toBeVisible()
  // 完成：进度横幅消失 + 汇总通知
  await expect(page.getByTestId('annot-notice')).toContainText('批量预标注完成', { timeout: 8000 })
  await expect(page.getByTestId('annot-batch-bar')).toHaveCount(0)
  // 权重选择已记忆
  const stored = await page.evaluate(
    () => JSON.parse(localStorage.getItem('xccv.webapp.annotate.prefs') || '{}'),
  )
  expect(String(stored.ai?.batch_weights ?? '')).toBeTruthy()
})

test('AI 复核：模型检出与标注不重叠的区域逐条确认，接受后入库为形状', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  await page.getByTestId('annot-fileops-review').click()
  // 无已有标注：模型检出的 2 个框全部成为疑似漏标候选
  await expect(page.getByTestId('annot-review-modal')).toBeVisible()
  await expect(page.getByTestId('annot-review-row-0')).toBeVisible()
  await expect(page.getByTestId('annot-review-row-1')).toBeVisible()
  // 默认全选；取消第一条勾选后只接受第二条
  await page.getByTestId('annot-review-check-0').uncheck()
  await page.getByTestId('annot-review-accept').click()
  await expect(page.getByTestId('annot-review-modal')).toBeHidden()
  await expect(page.getByTestId('annot-notice')).toContainText('已接受 1 处疑似漏标')
  const items = page.getByTestId('annot-obj-item')
  await expect(items).toHaveCount(1)
  await expect(items.first().locator('.annot-obj-type')).toHaveText('矩形')
})

test('异常：损坏 JSON 已隔离备份时给出提示并可正常重新标注', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.evaluate(async () => {
    const m = await import('/src/bridge/api.ts')
    const api = m.annotateApi as unknown as {
      open: (...a: unknown[]) => Promise<Record<string, unknown>>
    }
    ;(window as unknown as { __origAnnotOpen?: (...a: unknown[]) => Promise<Record<string, unknown>> }).__origAnnotOpen = api.open
    api.open = async (...args: unknown[]) => {
      const res = await (window as unknown as { __origAnnotOpen: (...a: unknown[]) => Promise<Record<string, unknown>> }).__origAnnotOpen(...args)
      return { ...res, shapes: [], corrupt: true, labeled: false }
    }
  })
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const notice = page.getByTestId('annot-notice')
  await expect(notice).toContainText('标注文件已损坏')
  await expect(notice).toHaveClass(/error/)
  // 损坏文件不阻塞重新标注：空画布可正常绘制并保存
  await page.getByTestId('annot-label-item').first().click()
  const box = await canvasBox(page)
  const cx = box.x + box.width / 2
  const cy = box.y + box.height / 2
  await page.getByTestId('annot-tool-rect').click()
  await page.mouse.click(cx - 100, cy - 60)
  await page.mouse.click(cx + 60, cy + 50)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(1)
  await page.keyboard.press('Control+s')
  await expect(page.getByTestId('annot-status-save')).toHaveText('已保存')
})

test('异常：Ctrl+S 保存失败提示错误并保持未保存，恢复后可保存', async ({ page }) => {
  await openAnnotate(page)
  await pickDataset(page)
  await expandAllDirs(page)
  await page.getByTestId('annot-label-item').first().click()
  await page.getByTestId('annot-tree-file').nth(1).click()
  await expect(page.getByTestId('annot-status-size')).toContainText('1600×1200')
  const box = await canvasBox(page)
  const cx = box.x + box.width / 2
  const cy = box.y + box.height / 2
  await page.getByTestId('annot-tool-rect').click()
  await page.mouse.click(cx - 100, cy - 60)
  await page.mouse.click(cx + 60, cy + 50)
  await expect(page.getByTestId('annot-obj-item')).toHaveCount(1)
  await expect(page.getByTestId('annot-status-save')).toHaveText('未保存')
  await page.evaluate(async () => {
    const m = await import('/src/bridge/api.ts')
    const api = m.annotateApi as unknown as { save: (...a: unknown[]) => Promise<unknown> }
    ;(window as unknown as { __origAnnotSave?: (...a: unknown[]) => Promise<unknown> }).__origAnnotSave = api.save
    api.save = () => Promise.reject(new Error('disk full'))
  })
  await page.keyboard.press('Control+s')
  const notice = page.getByTestId('annot-notice')
  await expect(notice).toContainText('保存失败：disk full')
  await expect(notice).toHaveClass(/error/)
  await expect(page.getByTestId('annot-status-save')).toHaveText('未保存')
  await page.evaluate(async () => {
    const m = await import('/src/bridge/api.ts')
    const api = m.annotateApi as unknown as { save: (...a: unknown[]) => Promise<unknown> }
    api.save = (window as unknown as { __origAnnotSave: (...a: unknown[]) => Promise<unknown> }).__origAnnotSave
  })
  await page.keyboard.press('Control+s')
  await expect(page.getByTestId('annot-status-save')).toHaveText('已保存')
})

test('视觉基线：明暗主题令牌与双断点三栏布局（1520×940 / 1280×780）', async ({ page }) => {
  await page.setViewportSize({ width: 1520, height: 940 })
  await openAnnotate(page)
  await pickDataset(page)
  const styles = () => page.evaluate(() => {
    const pick = (sel: string) => {
      const el = document.querySelector(sel) as HTMLElement | null
      if (!el) return null
      const cs = getComputedStyle(el)
      const r = el.getBoundingClientRect()
      return { bg: cs.backgroundColor, color: cs.color, width: Math.round(r.width), height: Math.round(r.height) }
    }
    const body = document.querySelector('[data-testid="annot-console-body"]') as HTMLElement | null
    return {
      theme: document.documentElement.getAttribute('data-theme'),
      page: pick('.annot-page'),
      tree: pick('.annot-tree'),
      stage: pick('.annot-stage'),
      console: pick('.annot-console'),
      scrollW: document.documentElement.scrollWidth,
      innerW: window.innerWidth,
      consoleScrollable: body ? body.scrollHeight > body.clientHeight : false,
    }
  })
  let s = await styles()
  expect(s.theme).toBe('light')
  expect(s.page?.bg).toBe('rgb(244, 247, 251)')
  expect(s.tree?.bg).toBe('rgb(255, 255, 255)')
  expect(s.page?.color).toBe('rgb(31, 41, 55)')
  expect(s.tree?.width).toBe(280)
  expect(s.console?.width).toBe(316)
  expect(s.stage?.width ?? 0).toBeGreaterThan(800)
  expect(s.scrollW).toBeLessThanOrEqual(s.innerW)
  expect(s.consoleScrollable).toBe(true)
  // 暗色主题：tokens.css [data-theme='dark'] 覆盖生效，布局不漂移
  await page.evaluate(async () => {
    const m = await import('/src/app/preferences.ts')
    m.setTheme('dark')
  })
  await expect.poll(async () => (await styles()).theme).toBe('dark')
  s = await styles()
  expect(s.page?.bg).toBe('rgb(28, 38, 52)')
  expect(s.tree?.bg).toBe('rgb(35, 47, 62)')
  expect(s.page?.color).toBe('rgb(231, 238, 247)')
  expect(s.scrollW).toBeLessThanOrEqual(s.innerW)
  // 还原浅色并切到 1280×780：三栏不溢出、控制台可滚动
  await page.evaluate(async () => {
    const m = await import('/src/app/preferences.ts')
    m.setTheme('light')
  })
  await expect.poll(async () => (await styles()).theme).toBe('light')
  await page.setViewportSize({ width: 1280, height: 780 })
  await expect.poll(async () => (await styles()).stage?.width ?? 0).toBeGreaterThan(600)
  s = await styles()
  expect(s.tree?.width).toBe(280)
  expect(s.console?.width).toBe(316)
  expect(s.scrollW).toBeLessThanOrEqual(s.innerW)
  expect(s.consoleScrollable).toBe(true)
  // 收起文件树：画布扩展、偏好持久化，可一键恢复
  await page.getByTestId('annot-tree-collapse').click()
  await expect(page.locator('.annot-tree')).toHaveCount(0)
  await expect(page.getByTestId('annot-tree-restore')).toBeVisible()
  await expect.poll(async () => (await styles()).stage?.width ?? 0).toBeGreaterThan(900)
  const stored = await page.evaluate(
    () => JSON.parse(localStorage.getItem('xccv.webapp.annotate.layout') || '{}'),
  )
  expect(stored.treeCollapsed).toBe(true)
  await page.getByTestId('annot-tree-restore').click()
  await expect(page.getByTestId('annot-tree')).toBeVisible()
})
