import { defineConfig, devices } from '@playwright/test'

// E2E 冒烟与验证（当前为冒烟基线，随页面迁移扩面并接入 CI 门禁）。
// 与 Python run_tests 完全分离：前端门禁独立双轨，不混跑。
// trace 归档约定：失败/重试保留，输出至 test-results/（.gitignore 已排除，不入库）。
export default defineConfig({
  testDir: './e2e',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  reporter: [['list'], ['html', { open: 'never' }]],
  use: {
    baseURL: 'http://127.0.0.1:5173',
    // 首屏语言取浏览器语言：验证固定中文（桌面壳内以平台共享偏好为准）
    locale: 'zh-CN',
    trace: 'retain-on-failure',
  },
  outputDir: 'test-results/traces',
  webServer: {
    command: 'pnpm dev:web --port 5173 --strictPort',
    url: 'http://127.0.0.1:5173',
    reuseExistingServer: !process.env.CI,
    timeout: 120000,
  },
  projects: [
    { name: 'chromium', use: { ...devices['Desktop Chrome'] } },
  ],
})
