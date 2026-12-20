import i18n, { type TFunction } from 'i18next'
import { initReactI18next } from 'react-i18next'
import commonZh from '../../locales/zh/common.json'
import commonEn from '../../locales/en/common.json'
import deployZh from '../../locales/zh/deploy.json'
import deployEn from '../../locales/en/deploy.json'
import flowZh from '../../locales/zh/flow.json'
import flowEn from '../../locales/en/flow.json'
import gridZh from '../../locales/zh/grid.json'
import gridEn from '../../locales/en/grid.json'
import modelToolsZh from '../../locales/zh/modeltools.json'
import modelToolsEn from '../../locales/en/modeltools.json'
import testingZh from '../../locales/zh/testing.json'
import testingEn from '../../locales/en/testing.json'
import trainingZh from '../../locales/zh/training.json'
import trainingEn from '../../locales/en/training.json'
import workbenchZh from '../../locales/zh/workbench.json'
import workbenchEn from '../../locales/en/workbench.json'
import annotateZh from '../../locales/zh/annotate.json'
import annotateEn from '../../locales/en/annotate.json'

export const SUPPORTED_LANGS = ['zh', 'en'] as const
export type Lang = (typeof SUPPORTED_LANGS)[number]
export const LANG_STORAGE_KEY = 'xccv.webapp.lang'
/** 测试平台文案表的翻译函数类型（组件间传递时用） */
export type TestingT = TFunction<'testing'>
/** 训练平台文案表的翻译函数类型（组件间传递时用） */
export type TrainingT = TFunction<'training'>
/** 标注平台文案表的翻译函数类型（组件间传递时用） */
export type AnnotateT = TFunction<'annotate'>

/** 首屏语言：本地记忆 → 浏览器语言；桥自举后以平台共享偏好为准 */
function initialLang(): Lang {
  try {
    const saved = window.localStorage.getItem(LANG_STORAGE_KEY)
    if (saved === 'zh' || saved === 'en') return saved
  } catch {
    // 存储不可用：按浏览器语言
  }
  return navigator.language.toLowerCase().startsWith('en') ? 'en' : 'zh'
}

export function currentLang(): Lang {
  return i18n.language === 'en' ? 'en' : 'zh'
}

export async function changeLang(lang: Lang): Promise<void> {
  await i18n.changeLanguage(lang)
  document.documentElement.lang = lang === 'en' ? 'en' : 'zh-CN'
  try {
    window.localStorage.setItem(LANG_STORAGE_KEY, lang)
  } catch {
    // 存储不可用不影响切换
  }
}

void i18n.use(initReactI18next).init({
  resources: {
    zh: {
      common: commonZh, deploy: deployZh, flow: flowZh, grid: gridZh,
      modeltools: modelToolsZh, testing: testingZh, training: trainingZh,
      workbench: workbenchZh, annotate: annotateZh,
    },
    en: {
      common: commonEn, deploy: deployEn, flow: flowEn, grid: gridEn,
      modeltools: modelToolsEn, testing: testingEn, training: trainingEn,
      workbench: workbenchEn, annotate: annotateEn,
    },
  },
  lng: initialLang(),
  fallbackLng: 'zh',
  interpolation: { escapeValue: false },
  returnNull: false,
})

document.documentElement.lang = i18n.language === 'en' ? 'en' : 'zh-CN'
