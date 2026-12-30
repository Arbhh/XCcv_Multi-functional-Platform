/*
 * 语言环境兜底（经典脚本，先于模块图执行）：部分 Linux 环境（WebKitGTK +
 * LANG=C / 未设置 locale）的默认 locale 是非法标签 "C"——不带 locale 的
 * `new Intl.DateTimeFormat()`、`Date#toLocaleString()` 等会抛 RangeError
 * （uPlot 等依赖模块在加载期即命中），模块图评估中断、界面无法挂载。
 * 默认 locale 实测可用时不做任何改动；不可用时把缺省 locale 统一回
 * 'en-US'，并把非法 navigator.language 归一为 'en'。
 */
(function () {
  var LOCALE_RE = /^[A-Za-z]{2,3}(-[A-Za-z0-9]{1,8})*$/
  var broken = false
  try {
    new Intl.DateTimeFormat()
  } catch (e) {
    broken = true
  }
  try {
    if (!LOCALE_RE.test(navigator.language || '')) {
      Object.defineProperty(navigator, 'language', {
        configurable: true,
        get: function () { return 'en' },
      })
      Object.defineProperty(Navigator.prototype, 'language', {
        configurable: true,
        get: function () { return 'en' },
      })
    }
  } catch (e) {
    // 环境不可覆盖时交由浏览器默认行为
  }
  if (!broken) return
  var FALLBACK = 'en-US'
  ;['DateTimeFormat', 'NumberFormat'].forEach(function (name) {
    var Orig = Intl[name]
    function Wrapped(locales, options) {
      var loc = locales === undefined || locales === null ? FALLBACK : locales
      return new Orig(loc, options)
    }
    Wrapped.prototype = Orig.prototype
    Intl[name] = Wrapped
  })
  ;['toLocaleString', 'toLocaleDateString', 'toLocaleTimeString'].forEach(function (m) {
    var orig = Date.prototype[m]
    Date.prototype[m] = function (locales, options) {
      var loc = locales === undefined || locales === null ? FALLBACK : locales
      return orig.call(this, loc, options)
    }
  })
})()
