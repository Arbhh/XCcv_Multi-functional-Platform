/* Defect Augment Studio — 后端 API 封装 */

// 会话令牌：Qt 壳经 URL 片段注入（#token=…），读取一次后即从地址清除；
// 此后全部 /api 请求带头 X-XCcv-Session
const TOKEN = (() => {
  const m = /(?:^|[#&])token=([^&]+)/.exec(window.location.hash || '');
  if (!m) return '';
  window.history.replaceState(null, '', window.location.pathname + window.location.search);
  return decodeURIComponent(m[1]);
})();

function headers(extra = {}) {
  return TOKEN ? { 'X-XCcv-Session': TOKEN, ...extra } : extra;
}

function request(url, opts = {}) {
  opts.headers = headers(opts.headers);
  return fetch(url, opts);
}

async function jsonOrThrow(res) {
  if (!res.ok) {
    let msg = res.status + ' ' + res.statusText;
    try { const j = await res.json(); msg = j.detail || j.error || msg; } catch { /* ignore */ }
    throw new Error(msg);
  }
  return res.json();
}

export async function health() { return jsonOrThrow(await request('/api/health')); }

export async function session() { return jsonOrThrow(await request('/api/session')); }

export async function samStatus() { return jsonOrThrow(await request('/api/sam_status')); }

export async function extract({ fileBlob, engine, iters, shape, geometry, shrink, feather }) {
  const fd = new FormData();
  fd.append('file', fileBlob, 'source.png');
  fd.append('engine', engine);
  fd.append('iters', String(iters));
  fd.append('shape', shape);
  fd.append('geometry', JSON.stringify(geometry));
  fd.append('shrink', String(shrink));
  fd.append('feather', String(feather));
  return jsonOrThrow(await request('/api/extract', { method: 'POST', body: fd }));
}

export async function poissonPreview({ targetB64, layerB64, origin, blendFlag, featherRadius, edgeBlur, opacity, harmonize, harmonizeStrength, harmonizeRing, signal }) {
  return jsonOrThrow(await request('/api/poisson_preview', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      target_b64: targetB64, layer_b64: layerB64, origin,
      blend_flag: blendFlag || 'normal',
      feather_radius: featherRadius ?? 4, edge_blur: edgeBlur ?? 0,
      opacity: opacity ?? 1,
      harmonize: harmonize || 'off',
      harmonize_strength: harmonizeStrength ?? 0.8,
      harmonize_ring: harmonizeRing ?? 10,
    }),
    signal,
  }));
}

export async function paintDefect({ baseRawB64, rawW, rawH, maskRawB64, kind, strength, grain, seed, tintRgb, warp, signal }) {
  return jsonOrThrow(await request('/api/paint_defect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      base_raw_b64: baseRawB64, raw_w: rawW, raw_h: rawH, mask_raw_b64: maskRawB64,
      kind, strength, grain, seed: seed || 7,
      tint_rgb: Array.isArray(tintRgb) ? tintRgb.map((v) => Math.round(v)) : null,
      // v1.4 语义：depth 坑缘最大弯移 px（此前误读 warp.strength 致滑块静默失效）
      warp: warp && Number.isFinite(warp.depth)
        ? { depth: warp.depth, falloff: warp.falloff, radius: warp.radius,
            core: warp.core, shade: warp.shade, swirl: warp.swirl }
        : null,
    }),
    signal,   // 形貌预览超时中止用（本环境 fetch 偶发永久挂起）
  }));
}

export async function instancePreview({ targetB64, rgbaRawB64, w, h, instance, signal }) {
  return jsonOrThrow(await request('/api/instance_preview', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      target_b64: targetB64, rgba_raw_b64: rgbaRawB64, w, h, instance,
    }),
    signal,
  }));
}

export async function scenePreview({ targetB64, items, signal }) {
  return jsonOrThrow(await request('/api/scene_preview', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      target_b64: targetB64,
      items: items.map((it) => ({
        rgba_raw_b64: it.rgbaRawB64, w: it.w, h: it.h, instance: it.instance,
      })),
    }),
    signal,
  }));
}

export async function rawEncode(rawB64, w, h, fmt = '.png') {
  return jsonOrThrow(await request('/api/raw_encode', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ raw_b64: rawB64, w, h, fmt }),
  }));
}

export async function placementMap(targetB64, topK = 12) {
  return jsonOrThrow(await request('/api/placement_map', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ target_b64: targetB64, top_k: topK }),
  }));
}

export async function composite(payload, signal) {
  const res = await request('/api/composite', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    let msg = res.status + ' ' + res.statusText;
    try { const j = await res.json(); msg = j.detail || msg; } catch { /* ignore */ }
    throw new Error(msg);
  }
  const notes = [];
  try { notes.push(...JSON.parse(res.headers.get('X-Composite-Notes') || '[]')); } catch { /* ignore */ }
  const blob = await res.blob();
  const cd = res.headers.get('Content-Disposition') || '';
  const star = cd.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
  let name = 'composite.png';
  if (star) {
    try { name = decodeURIComponent(star); } catch { /* ignore malformed */ }
  } else {
    name = cd.match(/filename="?([^";]+)"?/)?.[1] || name;
  }
  return { blob, name, notes };
}

export async function allowDir(dir) { return jsonOrThrow(await request('/api/allow_dir', {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  // confirm=true：用户已在确认弹窗点「是」（服务端强制显式确认）
  body: JSON.stringify({ dir, confirm: true }),
})); }

export const batch = {
  async start(payload) { return jsonOrThrow(await request('/api/batch/start', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
  })); },
  async status(jid) { return jsonOrThrow(await request('/api/batch/status/' + jid)); },
  async cancel(jid) { return jsonOrThrow(await request('/api/batch/cancel/' + jid, { method: 'POST' })); },
};
