import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'

// 仓库根（开发态桥服务的状态文件 platform_data/bridge_dev.json 落在这里）
const ROOT = fileURLToPath(new URL('../../', import.meta.url))
const BRIDGE_PORT = Number(process.env.XCCV_BRIDGE_PORT || 8766)

/**
 * 桌面壳语法降级：QtWebEngine 5.15.2 内核是 Chromium 83，不认 ES2021
 * 逻辑赋值（??= / ||=，Chrome 85+ 才支持）。第三方依赖（uPlot / antd
 * 内部）按 esnext 产出，Vite 的 build.target 只管自身转译、不降级依赖
 * 产物——必须在产物落盘前再过一遍 esbuild，否则页面在壳里直接
 * SyntaxError 白屏（loadFinished 仍为 true，只有控制台报错可见）。
 *
 * 目标取 chrome80：esbuild 视 85+ 已支持逻辑赋值故不降级，80 才真正降级。
 */
function legacySyntaxForShell(): Plugin {
  return {
    name: 'xccv:legacy-syntax-for-shell',
    apply: 'build',
    enforce: 'post',
    async renderChunk(code) {
      const { transformWithEsbuild } = await import('vite')
      const out = await transformWithEsbuild(code, 'chunk.js', {
        target: 'chrome80',
        minify: false,
      })
      return { code: out.code, map: null }
    },
  }
}

/**
 * 单文件经典脚本产物：Vite 对 IIFE 输出仍写 <script type="module">，
 * file:// 页面加载模块脚本会受跨源限制——改回普通 script 标签，
 * 桌面壳（file://）与浏览器行为一致。
 *
 * 必须带 defer：经典脚本放在 <head> 会同步执行，彼时 <body> 里的 #root
 * 尚未解析，createRoot 拿不到容器（React #299）。模块脚本天然延迟执行，
 * 改写后要显式补上等价语义。
 */
function classicScriptTag(): Plugin {
  return {
    name: 'xccv:classic-script-tag',
    apply: 'build',
    transformIndexHtml: {
      order: 'post',
      handler(html) {
        return html.replace(
          /<script type="module" crossorigin src="(\.\/assets\/[^"]+)"><\/script>/,
          '<script defer src="$1"></script>',
        )
      },
    },
  }
}

/**
 * QWebChannel 客户端静态引入（仅构建产物）：file:// 页面动态 createElement
 * 加载 qrc:/// 资源会被拦（onload/onerror 均不触发），产物必须以静态
 * <script> 引入。浏览器开发态不注入——qrc:// 协议在 http 页面会报未知
 * 协议控制台错误（net::ERR_UNKNOWN_URL_SCHEME）。
 */
function qrcClientTag(): Plugin {
  return {
    name: 'xccv:qrc-client-tag',
    apply: 'build',
    transformIndexHtml: {
      order: 'post',
      handler(html) {
        return html.replace(
          '</head>',
          '<script src="qrc:///qtwebchannel/qwebchannel.js"></script></head>',
        )
      },
    },
  }
}

// 桥服务每次启动生成随机令牌并落在状态文件；代理转发时注入请求头，
// 页面侧不接触令牌。桥服务未启动时代理返回 502，页面据此提示启动指引。
function bridgeToken(): string | null {
  try {
    const raw = readFileSync(`${ROOT}platform_data/bridge_dev.json`, 'utf8')
    return (JSON.parse(raw) as { token?: string }).token ?? null
  } catch {
    return null
  }
}

// dev 态开发服务器经代理触达本地桥服务；打包态静态资源由桌面壳以
// file:// 直接加载，两种形态共用同一构建产物。
// host 显式钉 127.0.0.1：Node 17+ 在 Windows 上 "localhost" 只绑 ::1，
// 桥联调与 Playwright webServer 均按 IPv4 回环探测。
export default defineConfig({
  base: './',   // 打包态 file:// 承载：资源一律相对路径
  plugins: [react(), classicScriptTag(), qrcClientTag(), legacySyntaxForShell()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/__bridge': {
        target: `http://127.0.0.1:${BRIDGE_PORT}`,
        changeOrigin: false,
        configure(proxy) {
          proxy.on('proxyReq', (proxyReq) => {
            const token = bridgeToken()
            if (token) proxyReq.setHeader('authorization', `Bearer ${token}`)
          })
        },
      },
    },
  },
  build: {
    // 单文件经典脚本产物：file:// 页面加载 ES 模块会受跨源限制，
    // 单文件 IIFE 在桌面壳与浏览器里行为一致
    rollupOptions: { output: { format: 'iife', inlineDynamicImports: true } },
    modulePreload: false,
    chunkSizeWarningLimit: 2600,
    target: 'chrome80',
  },
})
