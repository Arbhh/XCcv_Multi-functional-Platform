import i18next from 'i18next'

/** Locale-aware punctuation/separators (keys under common:punct). */
export function p(key: string, opts?: Record<string, unknown>): string {
  const t = i18next.t as unknown as (k: string, o?: Record<string, unknown>) => string
  return t(`common:punct.${key}`, opts)
}
