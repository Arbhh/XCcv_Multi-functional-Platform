/**
 * Top floating capsule toolbar (always visible, not collapsible):
 * select / rect / polygon / circle / line / point / brush / smart polygon,
 * followed by fit window / fit width / actual size.
 */
import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { useAnnotateStore, type AnnotTool } from '../store'

const TOOLS: { id: AnnotTool; key: string }[] = [
  { id: 'select', key: 'toolbar.select' },
  { id: 'rect', key: 'toolbar.rect' },
  { id: 'polygon', key: 'toolbar.polygon' },
  { id: 'circle', key: 'toolbar.circle' },
  { id: 'line', key: 'toolbar.line' },
  { id: 'point', key: 'toolbar.point' },
  { id: 'brush', key: 'toolbar.brush' },
  { id: 'ai', key: 'toolbar.ai' },
]

function ToolGlyph({ id }: { id: AnnotTool }): ReactNode {
  const stroke = {
    stroke: 'currentColor',
    strokeWidth: 1.8,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    fill: 'none',
  }
  switch (id) {
    case 'select':
      return <path d="M5 3l11 8-5 1 2.6 6.2-2.4 1-2.6-6.2L5 17z" fill="currentColor" stroke="none" />
    case 'rect':
      return <rect x={4} y={5} width={16} height={14} rx={1.5} {...stroke} />
    case 'polygon':
      return <polygon points="12,3 21,10 17,20 7,20 3,10" {...stroke} />
    case 'circle':
      return <circle cx={12} cy={12} r={8} {...stroke} />
    case 'line':
      return <line x1={4} y1={18} x2={20} y2={6} {...stroke} />
    case 'point':
      return (
        <>
          <circle cx={12} cy={12} r={4} {...stroke} />
          <circle cx={12} cy={12} r={1.4} fill="currentColor" stroke="none" />
        </>
      )
    case 'brush':
      return (
        <>
          <path d="M4 20l3.6-1 9.4-9.4a2.2 2.2 0 0 0-3.1-3.1L4.5 15.9 4 20z" {...stroke} />
          <path d="M14.5 6.5l3 3" {...stroke} />
        </>
      )
    case 'ai':
      return (
        <>
          <path d="M12 3l2 4.6L19 9l-5 1.4L12 15l-2-4.6L5 9l5-1.4z" {...stroke} />
          <path d="M18.5 15.5l.8 1.7 1.7.8-1.7.8-.8 1.7-.8-1.7-1.7-.8 1.7-.8z" {...stroke} />
        </>
      )
    default:
      return null
  }
}

export default function CapsuleToolbar() {
  const { t } = useTranslation('annotate')
  const tool = useAnnotateStore((s) => s.tool)
  const setTool = useAnnotateStore((s) => s.setTool)
  const requestFit = useAnnotateStore((s) => s.requestFit)
  const requestWidth = useAnnotateStore((s) => s.requestWidth)
  const requestActual = useAnnotateStore((s) => s.requestActual)

  return (
    <div className="annot-capsule" role="toolbar" aria-label={t('toolbar.group')} data-testid="annot-capsule">
      {TOOLS.map((item) => (
        <button
          key={item.id}
          type="button"
          className={`annot-tool-btn${tool === item.id ? ' on' : ''}`}
          title={t(item.key)}
          aria-label={t(item.key)}
          aria-pressed={tool === item.id}
          data-testid={`annot-tool-${item.id}`}
          data-tool={item.id}
          onClick={() => setTool(item.id)}
        >
          <svg width={18} height={18} viewBox="0 0 24 24" aria-hidden="true">
            <ToolGlyph id={item.id} />
          </svg>
        </button>
      ))}
      <span className="annot-cap-sep" aria-hidden="true" />
      <button
        type="button"
        className="annot-tool-btn"
        title={t('toolbar.fit')}
        aria-label={t('toolbar.fit')}
        data-testid="annot-tool-fit"
        onClick={() => requestFit()}
      >
        ⤢
      </button>
      <button
        type="button"
        className="annot-tool-btn"
        title={t('toolbar.fitWidth')}
        aria-label={t('toolbar.fitWidth')}
        data-testid="annot-tool-fit-width"
        onClick={() => requestWidth()}
      >
        ↔
      </button>
      <button
        type="button"
        className="annot-tool-btn annot-tool-text"
        title={t('toolbar.actual')}
        aria-label={t('toolbar.actual')}
        data-testid="annot-tool-actual"
        onClick={() => requestActual()}
      >
        1:1
      </button>
    </div>
  )
}
