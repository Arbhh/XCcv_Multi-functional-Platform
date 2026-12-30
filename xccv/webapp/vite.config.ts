import { copyFileSync, createReadStream, existsSync, mkdirSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { extname, isAbsolute, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'

// 仓库根（开发态桥服务的状态文件 platform_data/bridge_dev.json 落在这里）
const ROOT = fileURLToPath(new URL('../../', import.meta.url))
const BRIDGE_PORT = Number(process.env.XCCV_BRIDGE_PORT || 8766)

/**
 * 旧版流程画布页（LiteGraph，无 React，经典脚本）：源码在
 * xccv/modeltools/web，桌面壳以 flow-canvas/index.html 打开。不进模块图
 * （保持内联脚本与经典脚本形态）；开发态由中间件按原样提供，构建态整
 * 目录拷入产物。
 */
function flowCanvasPages(): Plugin {
  const base = join(ROOT, 'xccv', 'modeltools', 'web')
  const types: Record<string, string> = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
  }
  return {
    name: 'xccv:flow-canvas-pages',
    configureServer(server) {
      server.middlewares.use('/flow-canvas', (req, res, next) => {
        let decoded: string
        try {
          decoded = decodeURIComponent((req.url || '/').split('?')[0])
        } catch {
          next()
          return
        }
        const rel = decoded.replace(/^\/+/, '') || 'index.html'
        const file = resolve(base, rel)
        const relCheck = relative(base, file)
        if (relCheck.startsWith('..') || isAbsolute(relCheck)
          || !existsSync(file) || !statSync(file).isFile()) {
          next()
          return
        }
        res.setHeader('Content-Type', types[extname(file)] || 'application/octet-stream')
        res.setHeader('Cache-Control', 'no-cache')
        createReadStream(file).pipe(res)
      })
    },
    closeBundle() {
      const out = resolve(ROOT, 'xccv', 'webapp', 'dist', 'flow-canvas')
      mkdirSync(out, { recursive: true })
      for (const name of readdirSync(base)) {
        const src = join(base, name)
        if (statSync(src).isFile()) copyFileSync(src, join(out, name))
      }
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

// dev 态开发服务器经代理触达本地桥服务（HTTP 探活 + WebSocket 同一前缀）；
// 桌面壳内页面直连壳下发的回环端口。host 显式钉 127.0.0.1：Node 17+ 在
// Windows 上 "localhost" 只绑 ::1，桥联调与 Playwright webServer 均按 IPv4
// 回环探测。
export default defineConfig({
  base: './',   // 桌面壳自定义协议承载：资源一律相对路径
  plugins: [react(), flowCanvasPages()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/__bridge': {
        target: `http://127.0.0.1:${BRIDGE_PORT}`,
        changeOrigin: false,
        ws: true,
        configure(proxy) {
          const inject = (proxyReq: { setHeader: (k: string, v: string) => void }) => {
            const token = bridgeToken()
            if (token) proxyReq.setHeader('authorization', `Bearer ${token}`)
          }
          proxy.on('proxyReq', inject)
          proxy.on('proxyReqWs', inject)
        },
      },
    },
  },
  build: {
    modulePreload: false,
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes('node_modules')) return
          if (id.includes('/echarts/') || id.includes('/zrender/')) return 'vendor-echarts'
          if (id.includes('/uplot/')) return 'vendor-uplot'
          if (id.includes('/antd/') || id.includes('/@ant-design/')
            || id.includes('/@rc-component/') || id.includes('/rc-')
            || id.includes('/dayjs/')) return 'vendor-antd'
          if (id.includes('/react/') || id.includes('/react-dom/') || id.includes('/scheduler/')) return 'vendor-react'
          return 'vendor'
        },
      },
    },
  },
})
