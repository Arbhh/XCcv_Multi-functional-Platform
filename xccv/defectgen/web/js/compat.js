/* 图像解码兜底：浏览器无法解码的格式（TIFF / 16 位等）交后端转码。 */
(function () {
  'use strict';

  const nativeCIB = window.createImageBitmap.bind(window);
  // 会话令牌：壳经 URL 片段注入（#token=…）。api.js 在模块加载时会清掉片段，
  // 本脚本先于模块执行，先留存一份供 /api/decode_image 携带（否则 401）。
  const tokenMatch = /(?:^|[#&])token=([^&]+)/.exec(window.location.hash || '');
  const SESSION = tokenMatch ? decodeURIComponent(tokenMatch[1]) : '';

  async function viaBackend(blob) {
    const headers = SESSION ? { 'X-XCcv-Session': SESSION } : {};
    const res = await fetch('/api/decode_image', { method: 'POST', headers, body: blob });
    if (!res.ok) throw new Error('图像解码失败（格式不受支持或文件已损坏）');
    return nativeCIB(await res.blob());
  }

  window.createImageBitmap = async function (src, ...rest) {
    const cropped = typeof rest[0] === 'number';
    if (!(src instanceof Blob) || cropped) return nativeCIB(src, ...rest);
    try {
      return await nativeCIB(src, ...rest);
    } catch (_) {
      // 部分 WebKit 不支持 options（如 imageOrientation）而直接抛错：先无参重试
      if (rest.length) {
        try { return await nativeCIB(src); } catch (__) { /* fall through */ }
      }
      return viaBackend(src);
    }
  };
})();
