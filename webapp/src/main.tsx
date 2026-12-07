import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { StyleProvider } from '@ant-design/cssinjs'
import App from './App'
import { installCssCompat } from './app/cssCompat'
import './i18n'

installCssCompat()

// 壳内核 Chromium 83 不认 :where()（Chrome 88+）——antd 5 的 cssinjs 默认
// 以 :where(.css-xxx) 包选择器，整批规则在壳里被丢弃（组件裸奔无报错）。
// hashPriority='high' 改产复合类选择器（.css-xxx.ant-btn），旧内核可用。
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <StyleProvider hashPriority="high">
      <App />
    </StyleProvider>
  </StrictMode>,
)
