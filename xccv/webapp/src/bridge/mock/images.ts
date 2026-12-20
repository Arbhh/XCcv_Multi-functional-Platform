/** 模拟图片：按路径确定性绘制的工业样图（画布 → JPEG data URL）。 */
import { MOCK_H, MOCK_W, classFor, hashString, mulberry32, objectsFor } from './scene'

/** 性能探针专用 4K 尺寸（perf_4k.png） */
const PERF_W = 3840
const PERF_H = 2160

function mockSize(path: string): { w: number; h: number } {
  return /perf_4k\./.test(path) ? { w: PERF_W, h: PERF_H } : { w: MOCK_W, h: MOCK_H }
}

function draw(ctx: CanvasRenderingContext2D, path: string): void {
  const { w, h } = mockSize(path)
  const g = ctx.createLinearGradient(0, 0, w, h)
  g.addColorStop(0, '#5b6672')
  g.addColorStop(1, '#39424c')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, w, h)
  // 金属拉丝纹理
  const rnd = mulberry32(hashString(path) ^ 0x9e3779b9)
  ctx.globalAlpha = 0.08
  for (let y = 0; y < h; y += 3) {
    ctx.fillStyle = rnd() > 0.5 ? '#ffffff' : '#000000'
    ctx.fillRect(0, y, w, 1)
  }
  ctx.globalAlpha = 1
  // 定位标记
  ctx.strokeStyle = 'rgba(255,255,255,0.25)'
  ctx.lineWidth = 3
  ctx.strokeRect(120, 100, w - 240, h - 200)
  ctx.beginPath()
  ctx.moveTo(w / 2 - 30, h / 2)
  ctx.lineTo(w / 2 + 30, h / 2)
  ctx.moveTo(w / 2, h / 2 - 30)
  ctx.lineTo(w / 2, h / 2 + 30)
  ctx.stroke()

  if (/[A-Za-z]:[\\/][^\\/]*cls/.test(path)) {
    // 分类样图：NG 带红色斑块
    const ng = classFor(path) === 1
    ctx.fillStyle = ng ? 'rgba(214,69,69,0.75)' : 'rgba(46,158,91,0.35)'
    ctx.beginPath()
    const r = 60 + rnd() * 50
    ctx.arc(w / 2 + (rnd() - 0.5) * 500, h / 2 + (rnd() - 0.5) * 300, r, 0, Math.PI * 2)
    ctx.fill()
    return
  }
  for (const o of objectsFor(path)) {
    ctx.save()
    ctx.translate(o.cx, o.cy)
    ctx.rotate(rnd() * Math.PI)
    ctx.fillStyle = o.cls === 0 ? 'rgba(28,30,34,0.85)' : 'rgba(196,150,60,0.7)'
    ctx.beginPath()
    ctx.ellipse(0, 0, o.w / 2, o.h / 2, 0, 0, Math.PI * 2)
    ctx.fill()
    ctx.restore()
  }
}

export function renderMockImage(path: string, maxSide: number, quality = 85) {
  const { w, h } = mockSize(path)
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')
  if (ctx) draw(ctx, path)
  let out = canvas
  if (maxSide > 0 && Math.max(w, h) > maxSide) {
    const scale = maxSide / Math.max(w, h)
    const small = document.createElement('canvas')
    small.width = Math.max(1, Math.round(w * scale))
    small.height = Math.max(1, Math.round(h * scale))
    small.getContext('2d')?.drawImage(canvas, 0, 0, small.width, small.height)
    out = small
  }
  return {
    path,
    data_url: out.toDataURL('image/jpeg', quality / 100),
    width: out.width,
    height: out.height,
    orig_width: w,
    orig_height: h,
  }
}
