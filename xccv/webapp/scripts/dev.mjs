// 开发态联调入口：先起本地桥服务（仓库 python_path.txt 指向的解释器），
// 再起 Vite 开发服务器；任一退出即一并收掉另一个。
//   node scripts/dev.mjs              桥服务 + Vite
//   node scripts/dev.mjs -- --port 5180   透传 Vite 参数
import { createRequire } from 'node:module'
import { spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const require = createRequire(import.meta.url)
const ROOT = fileURLToPath(new URL('../../../', import.meta.url))
const WEBAPP = fileURLToPath(new URL('../', import.meta.url))

function shellPython() {
  // 界面壳层解释器（python_path.txt 首行）；缺文件时退系统 PATH 上的 python
  try {
    const first = readFileSync(`${ROOT}python_path.txt`, 'utf8').trim().split(/\r?\n/)[0]
    return first || 'python'
  } catch {
    return 'python'
  }
}

const children = []
let stopping = false

function stopAll(code = 0) {
  if (stopping) return
  stopping = true
  for (const child of children) {
    if (!child.killed) child.kill()
  }
  process.exit(code)
}

function run(cmd, args, options = {}) {
  const child = spawn(cmd, args, { stdio: 'inherit', cwd: ROOT, shell: false, ...options })
  children.push(child)
  child.on('exit', (code) => {
    if (!stopping) stopAll(code ?? 0)
  })
  return child
}

process.on('SIGINT', () => stopAll(0))
process.on('SIGTERM', () => stopAll(0))

run(shellPython(), ['-m', 'xccv.bridge.ws_server'])
// 等桥服务就绪（状态文件出现）再起前端，首屏即可握手
const deadline = Date.now() + 20000
const wait = setInterval(() => {
  let ready = false
  try {
    readFileSync(`${ROOT}platform_data/bridge_dev.json`, 'utf8')
    ready = true
  } catch {
    ready = false
  }
  if (ready || Date.now() > deadline) {
    clearInterval(wait)
    const viteArgs = process.argv.slice(2)
    if (viteArgs[0] === '--') viteArgs.shift()
    // vite 7 起包 exports 不再暴露 ./bin/vite.js，require.resolve 会抛
    // ERR_PACKAGE_PATH_NOT_EXPORTED——按包内物理路径定位（bin 入口仍在；
    // 路径相对 webapp 根，不是本脚本所在的 scripts 目录）
    const viteBin = fileURLToPath(new URL('../node_modules/vite/bin/vite.js', import.meta.url))
    // Vite 须在 webapp 目录启动才会读到 vite.config.ts（回环 host + /__bridge
    // 代理 + React 插件）；在仓库根启动只会落默认配置
    run(process.execPath, [viteBin, ...viteArgs], { cwd: WEBAPP })
  }
}, 250)
