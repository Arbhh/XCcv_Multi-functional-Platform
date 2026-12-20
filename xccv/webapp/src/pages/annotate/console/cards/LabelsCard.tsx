import { useEffect, useState } from 'react'
import { App as AntdApp, Button, Input } from 'antd'
import { useTranslation } from 'react-i18next'
import { labelColor } from '../../lib/color'
import { useAnnotateStore } from '../../store'
import type { AnnotCardDef } from '../registry'

function LabelsCard() {
  const { t } = useTranslation('annotate')
  const { message } = AntdApp.useApp()
  const classes = useAnnotateStore((s) => s.classes)
  const activeLabel = useAnnotateStore((s) => s.activeLabel)
  const setActiveLabel = useAnnotateStore((s) => s.setActiveLabel)
  const addClass = useAnnotateStore((s) => s.addClass)
  const removeClass = useAnnotateStore((s) => s.removeClass)
  const renameClass = useAnnotateStore((s) => s.renameClass)
  const [draft, setDraft] = useState('')
  const [editName, setEditName] = useState<string | null>(null)
  const [editDraft, setEditDraft] = useState('')
  const [confirmName, setConfirmName] = useState<string | null>(null)

  useEffect(() => {
    if (!confirmName) return
    const timer = window.setTimeout(() => setConfirmName(null), 3000)
    return () => window.clearTimeout(timer)
  }, [confirmName])

  const onAdd = async () => {
    const name = draft.trim()
    if (!name) return
    const res = await addClass(name)
    if (res === 'added') {
      setDraft('')
      void message.success(t('toast.classAdded', { name }))
    } else if (res === 'exists') {
      void message.info(t('toast.classExists'))
    }
  }

  const startRename = (name: string) => {
    setEditName(name)
    setEditDraft(name)
    setConfirmName(null)
  }

  const commitRename = async () => {
    if (!editName) return
    const to = editDraft.trim()
    const from = editName
    setEditName(null)
    if (!to || to === from) return
    const res = await renameClass(from, to)
    if (res === 'renamed') {
      void message.success(t('toast.classRenamed', { from, to }))
    } else if (res === 'exists') {
      void message.info(t('toast.classExists'))
    }
  }

  const onRemove = async (name: string) => {
    if (confirmName !== name) {
      setConfirmName(name)
      setEditName(null)
      return
    }
    setConfirmName(null)
    const res = await removeClass(name)
    if (res === 'removed') {
      void message.success(t('toast.classRemoved', { name }))
    }
  }

  return (
    <div className="annot-card-content">
      {classes.length === 0 ? (
        <div className="annot-muted">{t('card.labels.empty')}</div>
      ) : (
        <div className="annot-label-list">
          {classes.map((c) => {
            const active = c === activeLabel
            if (editName === c) {
              return (
                <div key={c} className="annot-label-edit" data-testid="annot-label-edit">
                  <Input
                    size="small"
                    autoFocus
                    value={editDraft}
                    onChange={(e) => setEditDraft(e.target.value)}
                    onPressEnter={() => void commitRename()}
                    data-testid="annot-label-rename-input"
                  />
                  <Button size="small" onClick={() => void commitRename()} data-testid="annot-label-rename-ok">
                    {t('card.labels.add')}
                  </Button>
                </div>
              )
            }
            return (
              <div key={c} className="annot-label-line">
                <button
                  type="button"
                  className={`annot-label-row${active ? ' active' : ''}`}
                  data-testid="annot-label-item"
                  data-label={c}
                  onClick={() => setActiveLabel(active ? null : c)}
                >
                  <span className="annot-label-sw" style={{ background: labelColor(c, classes) }} />
                  <span className="annot-label-name">{c}</span>
                  {active && <span className="annot-label-check" aria-hidden="true">✓</span>}
                </button>
                <button
                  type="button"
                  className="annot-label-act"
                  title={t('card.labels.rename')}
                  data-testid="annot-label-rename"
                  data-label={c}
                  onClick={() => startRename(c)}
                >
                  ✎
                </button>
                <button
                  type="button"
                  className={`annot-label-act${confirmName === c ? ' danger' : ''}`}
                  title={confirmName === c ? t('card.labels.removeConfirm', { name: c }) : t('card.labels.remove')}
                  data-testid="annot-label-remove"
                  data-label={c}
                  onClick={() => void onRemove(c)}
                >
                  {confirmName === c ? '?' : '×'}
                </button>
              </div>
            )
          })}
        </div>
      )}
      <div className="annot-inline-add">
        <Input
          size="small"
          placeholder={t('card.labels.addPlaceholder')}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onPressEnter={() => void onAdd()}
          data-testid="annot-label-input"
        />
        <Button size="small" data-testid="annot-label-add" onClick={() => void onAdd()}>
          {t('card.labels.add')}
        </Button>
      </div>
    </div>
  )
}

export const labelsCard: AnnotCardDef = {
  id: 'labels',
  titleKey: 'card.labels.title',
  component: LabelsCard,
  defaultVisible: true,
  order: 30,
}
