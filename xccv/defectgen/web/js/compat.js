/* 图像解码兜底：浏览器无法解码的格式（TIFF / 16 位等）交后端转码。 */
(function () {
  'use strict';

  const nativeCIB = window.createImageBitmap.bind(window);

  async function viaBackend(blob) {
    const res = await fetch('/api/decode_image', { method: 'POST', body: blob });
    if (!res.ok) throw new Error('图像解码失败（格式不受支持或文件已损坏）');
    return nativeCIB(await res.blob());
  }

  window.createImageBitmap = async function (src, ...rest) {
    const cropped = typeof rest[0] === 'number';
    if (!(src instanceof Blob) || cropped) return nativeCIB(src, ...rest);
    try {
      return await nativeCIB(src, ...rest);
    } catch (_) {
      return viaBackend(src);
    }
  };
})();
