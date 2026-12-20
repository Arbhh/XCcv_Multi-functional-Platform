/** 右侧「分析与控制台」：可滑动卡片管理器（折叠 / 关闭 / 添加组件，布局走偏好持久化）。 */
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { setAnnotateLayout, useAnnotateLayout } from '../../../app/preferences'
import { getAnnotCard, listAnnotCards } from '../console/registry'

export default function ConsolePanel() {
  const { t } = useTranslation('annotate')
  const layout = useAnnotateLayout()
  const [addOpen, setAddOpen] = useState(false)
  const available = listAnnotCards().filter((card) => !layout.cards.includes(card.id))

  const addCard = (id: string) => {
    setAnnotateLayout({
      cards: [...layout.cards, id],
      collapsedCards: layout.collapsedCards.filter((c) => c !== id),
    })
    setAddOpen(false)
  }
  const removeCard = (id: string) => {
    setAnnotateLayout({
      cards: layout.cards.filter((c) => c !== id),
      collapsedCards: layout.collapsedCards.filter((c) => c !== id),
    })
  }
  const toggleFold = (id: string) => {
    setAnnotateLayout({
      collapsedCards: layout.collapsedCards.includes(id)
        ? layout.collapsedCards.filter((c) => c !== id)
        : [...layout.collapsedCards, id],
    })
  }

  return (
    <aside className="annot-console" data-testid="annot-console">
      <div className="annot-console-hd">
        <span className="annot-console-title">{t('console.title')}</span>
        <div className="annot-add-wrap">
          <button
            type="button"
            className="annot-add-btn"
            data-testid="annot-add-card"
            aria-expanded={addOpen}
            onClick={() => setAddOpen((v) => !v)}
          >
            + {t('console.addCard')}
          </button>
          {addOpen && (
            <div className="annot-add-menu" role="menu" data-testid="annot-add-menu">
              {available.length === 0 ? (
                <div className="annot-add-empty">{t('console.noMore')}</div>
              ) : (
                available.map((card) => (
                  <button
                    key={card.id}
                    type="button"
                    role="menuitem"
                    className="annot-add-item"
                    data-testid={`annot-add-card-${card.id}`}
                    onClick={() => addCard(card.id)}
                  >
                    {t(card.titleKey)}
                  </button>
                ))
              )}
            </div>
          )}
        </div>
      </div>
      <div className="annot-console-bd" data-testid="annot-console-body">
        {layout.cards.length === 0 && (
          <div className="annot-console-empty">{t('console.empty')}</div>
        )}
        {layout.cards.map((id) => {
          const meta = getAnnotCard(id)
          if (!meta) return null
          const collapsed = layout.collapsedCards.includes(id)
          const Card = meta.component
          return (
            <section
              key={id}
              className={`annot-card${collapsed ? ' collapsed' : ''}`}
              data-testid={`annot-card-${id}`}
            >
              <header className="annot-card-hd">
                <span className="annot-card-title">{t(meta.titleKey)}</span>
                <span className="annot-card-acts">
                  <button
                    type="button"
                    className="annot-card-btn"
                    title={collapsed ? t('console.unfold') : t('console.fold')}
                    aria-label={collapsed ? t('console.unfold') : t('console.fold')}
                    aria-expanded={!collapsed}
                    data-testid={`annot-card-fold-${id}`}
                    onClick={() => toggleFold(id)}
                  >
                    {collapsed ? '⌄' : '⌃'}
                  </button>
                  <button
                    type="button"
                    className="annot-card-btn"
                    title={t('console.remove')}
                    aria-label={t('console.remove')}
                    data-testid={`annot-card-remove-${id}`}
                    onClick={() => removeCard(id)}
                  >
                    ×
                  </button>
                </span>
              </header>
              {!collapsed && (
                <div className="annot-card-bd" data-testid={`annot-card-body-${id}`}>
                  <Card />
                </div>
              )}
            </section>
          )
        })}
      </div>
    </aside>
  )
}
