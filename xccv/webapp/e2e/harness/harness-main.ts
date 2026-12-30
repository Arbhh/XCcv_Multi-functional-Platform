/**
 * grid harness 入口（E2E 专用）：直接渲染对比视图命名导出组件
 * （DataGridPanel / CompareView，训练域尚未挂载这两个面板）。
 * 独立模块文件：grid.html 外链本模块，不经 vite html-proxy。
 * 模式与参数走 hash（如 #view=compare&project=Demo&runs=a,b），query 会让
 * html-proxy 注册与实际模块请求不一致（vite 7 已知问题）。
 */
import React from 'react'
import { createRoot } from 'react-dom/client'
import '../../src/i18n/index.ts'
import '../../src/styles/tokens.css'
import '../../src/App.css'
import '../../src/pages/grid/grid.css'
import { DataGridPanel } from '../../src/pages/grid/DataGridPanel'
import { CompareView } from '../../src/pages/grid/CompareView'

const q = new URLSearchParams(window.location.hash.replace(/^#/, ''))
const compare = q.get('view') === 'compare'
const project = q.get('project') || 'Demo'
const datasetDir = q.get('dataset') || 'E:/demo/dataset'
const runDirs = (q.get('runs') || '20261208_100000_yolo11n,20261208_100000_maskrcnn18')
  .split(',').filter(Boolean)
const node = compare
  ? React.createElement(CompareView, { project, runDirs, standalone: true })
  : React.createElement(DataGridPanel, { datasetDir })
createRoot(document.getElementById('root') as HTMLElement).render(node)
