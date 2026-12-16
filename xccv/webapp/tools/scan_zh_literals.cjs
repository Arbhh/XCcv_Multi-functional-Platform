/*
 * webapp 硬编码中文站点扫描（AST 级，进 i18n 阻断门）。
 *
 * 背景：A'/B' 对账只管「已入 t() 的键」，拦不住绕过资源表的中文裸串
 * ——英文化漏网的系统性根因。本扫描用 TypeScript 编译器 API 遍历
 * src/** 的 AST，把会直接上屏的中文串逐站点列出：
 *   - JSXText（标签间文本）
 *   - 字符串字面量 / 无插值模板串（含模板串的静态段）
 * 白名单：src/bridge/mock/**（模拟后端返回的数据载荷，非界面文案）、
 * zh_scan_allowlist.json（显式豁免：{file, text?}，file 全文件 / text 精确串）。
 * import 路径、console.* 参数不属界面文案，跳过。
 *
 * 输出 JSON：{ hits: [{file, line, col, text}] }；allowlist 之外的命中
 * 由调用方（tools/i18n_audit.py）判红。
 */
'use strict';
const fs = require('fs');
const path = require('path');
const ts = require('typescript');

const SRC = path.join(__dirname, '..', 'src');
const ALLOW_PATH = path.join(__dirname, 'zh_scan_allowlist.json');
const SKIP_PARTS = new Set(['node_modules', '__pycache__', 'dist']);
// CJK + 全角标点（、。，；：！？（）【】等）：英文态漏网的中文标点同样判红
const CJK = /[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]/;

function loadAllowlist() {
  try {
    const raw = JSON.parse(fs.readFileSync(ALLOW_PATH, 'utf-8'));
    const byFile = new Map();
    const wholeFiles = new Set();
    for (const e of raw || []) {
      if (!e || !e.file) continue;
      const norm = e.file.replace(/\\/g, '/');
      if (!e.text) { wholeFiles.add(norm); continue; }   // 无 text = 整文件豁免
      if (!byFile.has(norm)) byFile.set(norm, []);
      byFile.get(norm).push(e.text);
    }
    return { byFile, wholeFiles };
  } catch (_e) {
    return { byFile: new Map(), wholeFiles: new Set() };
  }
}

function listFiles(dir, out) {
  for (const name of fs.readdirSync(dir)) {
    if (SKIP_PARTS.has(name)) continue;
    const p = path.join(dir, name);
    const st = fs.statSync(p);
    if (st.isDirectory()) listFiles(p, out);
    else if (/\.(ts|tsx)$/.test(name) && !/\.d\.ts$/.test(name)) out.push(p);
  }
  return out;
}

function isConsoleArg(node) {
  let cur = node.parent;
  while (cur) {
    if (ts.isCallExpression(cur) || ts.isNewExpression(cur)) {
      const expr = cur.expression;
      if (ts.isPropertyAccessExpression(expr) &&
          ts.isIdentifier(expr.expression) &&
          expr.expression.text === 'console') return true;
      return false;
    }
    if (ts.isSourceFile(cur)) return false;
    cur = cur.parent;
  }
  return false;
}

function inImport(node) {
  let cur = node.parent;
  while (cur) {
    if (ts.isImportDeclaration(cur) || ts.isExportDeclaration(cur) ||
        ts.isExternalModuleReference(cur)) return true;
    if (ts.isSourceFile(cur)) return false;
    cur = cur.parent;
  }
  return false;
}

function scan() {
  const { byFile: allow, wholeFiles } = loadAllowlist();
  const hits = [];
  const files = listFiles(SRC, []);
  for (const file of files) {
    const rel = path.relative(SRC, file).replace(/\\/g, '/');
    if (rel.startsWith('bridge/mock/')) continue;   // 后端载荷模拟，非文案
    const text = fs.readFileSync(file, 'utf-8');
    const kind = /\.tsx$/.test(file) ? ts.ScriptKind.TSX : ts.ScriptKind.TS;
    const sf = ts.createSourceFile(file, text, ts.ScriptTarget.ES2019, true, kind);
    const visit = (node) => {
      if (ts.isJsxText(node)) {
        const t = node.getText();
        const inner = t.trim();
        if (inner && CJK.test(inner)) {
          hits.push({ file: rel, line: sf.getLineAndCharacterOfPosition(node.getStart()).line + 1, text: inner.slice(0, 120) });
        }
      } else if (ts.isStringLiteral(node)) {
        const v = node.text;
        if (v && CJK.test(v) && !inImport(node) && !isConsoleArg(node)) {
          hits.push({ file: rel, line: sf.getLineAndCharacterOfPosition(node.getStart()).line + 1, text: v.slice(0, 120) });
        }
      } else if (ts.isTemplateExpression(node) || ts.isNoSubstitutionTemplateLiteral(node)) {
        const parts = ts.isNoSubstitutionTemplateLiteral(node)
          ? [node.text]
          : [node.head.text, ...node.templateSpans.map((s) => s.literal.text)];
        for (const part of parts) {
          if (part && CJK.test(part) && !isConsoleArg(node)) {
            hits.push({ file: rel, line: sf.getLineAndCharacterOfPosition(node.getStart()).line + 1, text: part.slice(0, 120) });
            break; // 同一模板串只报一次
          }
        }
      }
      ts.forEachChild(node, visit);
    };
    visit(sf);
  }
  // 白名单判定：{file, text} 精确豁免 + 整文件豁免（line 不参与，避免漂移失效）
  const kept = hits.filter((h) => {
    if (wholeFiles.has(h.file)) return false;
    const list = allow.get(h.file);
    return !(Array.isArray(list) && list.includes(h.text));
  });
  return { scanned: files.length, hits: kept };
}

const result = scan();
process.stdout.write(JSON.stringify(result));
