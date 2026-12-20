/**
 * Annotator settings center (top-left gear):
 * - Key bindings tab: exposes every action's shortcut for user reassignment
 *   (conflict-checked, persisted via preferences + bridge).
 * - AI annotation tab: SAM model / inference / contour / preview parameters and
 *   the single-image smart-annotation weights. Applying pushes engine params
 *   to the bridge and applies the model on the next encode.
 * Modal is controlled with forceRender (Chromium 83 shell first-frame rule).
 */
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Modal } from 'antd'
import { useAnnotateStore } from '../store'
import { aiAssist } from '../ai/aiAssist'
import { systemApi } from '../../../bridge/api'
import {
  applyAnnotAiEngineParams, getAnnotPrefs, setAnnotPrefs, useAnnotPrefs,
} from '../../../app/preferences'
import {
  BINDING_GROUPS, DEFAULT_AI_SETTINGS, DEFAULT_BINDINGS, KEY_ACTION_DEFS,
  findBindingConflict, formatCombo, parseKeyEvent, type AnnotAiSettings,
} from './defaults'

type TabId = 'bindings' | 'ai'

function normalizeDraft(draft: AnnotAiSettings): AnnotAiSettings {
  const num = (v: number, fallback: number, lo: number, hi: number): number => {
    if (!Number.isFinite(v)) return fallback
    return Math.min(hi, Math.max(lo, v))
  }
  return {
    ...draft,
    mask_threshold: Number.isFinite(Number(draft.mask_threshold))
      ? Number(draft.mask_threshold) : 0,
    max_points: Math.round(num(draft.max_points, 100, 3, 2000)),
    tolerance: num(draft.tolerance, 0.004, 0.00005, 0.5),
    hover_ms: Math.round(num(draft.hover_ms, 120, 30, 1000)),
    review_conf: num(draft.review_conf, 0.25, 0.01, 1),
  }
}

export default function SettingsModal() {
  const { t } = useTranslation('annotate')
  const open = useAnnotateStore((s) => s.settingsOpen)
  const setSettingsOpen = useAnnotateStore((s) => s.setSettingsOpen)
  const samModels = useAnnotateStore((s) => s.samModels)
  const samBackend = useAnnotateStore((s) => s.samBackend)
  const prefs = useAnnotPrefs()
  const [tab, setTab] = useState<TabId>('bindings')
  const [capturing, setCapturing] = useState<string | null>(null)
  const [conflict, setConflict] = useState('')
  const [draft, setDraft] = useState<AnnotAiSettings>(() => ({ ...prefs.ai }))

  useEffect(() => {
    if (!open) return
    setDraft({ ...prefs.ai })
    setConflict('')
    setCapturing(null)
    void aiAssist.loadModels()
  }, [open, prefs.ai])

  useEffect(() => {
    if (!capturing) return undefined
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !e.ctrlKey && !e.shiftKey && !e.altKey) {
        e.preventDefault()
        e.stopPropagation()
        setCapturing(null)
        setConflict('')
        return
      }
      if (e.key === 'Control' || e.key === 'Shift' || e.key === 'Alt' || e.key === 'Meta') {
        e.preventDefault()
        e.stopPropagation()
        return
      }
      e.preventDefault()
      e.stopPropagation()
      const combo = parseKeyEvent(e)
      if (!combo) return
      const bindings = getAnnotPrefs().keybindings
      const other = findBindingConflict(bindings, capturing, combo)
      if (other) {
        const otherDef = KEY_ACTION_DEFS.find((d) => d.id === other)
        setConflict(t('settings.bindingConflict', {
          key: formatCombo(combo),
          action: otherDef ? t(otherDef.labelKey) : other,
        }))
        return
      }
      setAnnotPrefs({ keybindings: { ...bindings, [capturing]: combo } })
      setConflict('')
      setCapturing(null)
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [capturing, t])

  const close = () => {
    setCapturing(null)
    setConflict('')
    setSettingsOpen(false)
  }

  const resetBindings = () => {
    setCapturing(null)
    setConflict('')
    setAnnotPrefs({ keybindings: { ...DEFAULT_BINDINGS } })
  }

  const patchDraft = (patch: Partial<AnnotAiSettings>) => {
    setDraft((d) => ({ ...d, ...patch }))
  }

  const saveAi = () => {
    const clean = normalizeDraft(draft)
    setAnnotPrefs({ ai: clean })
    void applyAnnotAiEngineParams(clean)
    useAnnotateStore.getState().showNotice(t('notice.settingsSaved'), 'info')
    close()
  }

  const pickWeightsFor = async (field: 'smart_weights' | 'review_weights') => {
    try {
      const res = await systemApi.pickFile('weights')
      if (!res.path) return
      if (field === 'smart_weights') patchDraft({ smart_weights: res.path })
      else patchDraft({ review_weights: res.path })
    } catch {
      // file dialog unavailable: keep current weights
    }
  }

  const bindings = prefs.keybindings

  return (
    <Modal
      open={open}
      title={t('settings.title')}
      onCancel={close}
      footer={null}
      width={680}
      forceRender
    >
      <div className="annot-settings" data-testid="annot-settings-modal">
        <div className="annot-set-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'bindings'}
            className={`annot-set-tab${tab === 'bindings' ? ' on' : ''}`}
            data-testid="annot-settings-tab-bindings"
            onClick={() => setTab('bindings')}
          >
            {t('settings.tabBindings')}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'ai'}
            className={`annot-set-tab${tab === 'ai' ? ' on' : ''}`}
            data-testid="annot-settings-tab-ai"
            onClick={() => setTab('ai')}
          >
            {t('settings.tabAi')}
          </button>
        </div>

        {tab === 'bindings' && (
          <div className="annot-set-pane" data-testid="annot-settings-bindings">
            <div className="annot-muted annot-set-hint">{t('settings.bindingsHint')}</div>
            {conflict && (
              <div className="annot-error" role="alert" data-testid="annot-binding-conflict">{conflict}</div>
            )}
            {BINDING_GROUPS.map((group) => {
              const defs = KEY_ACTION_DEFS.filter((d) => d.group === group.id)
              if (!defs.length) return null
              return (
                <div key={group.id} className="annot-set-group">
                  <div className="annot-set-group-title">{t(group.labelKey)}</div>
                  {defs.map((def) => {
                    const value = bindings[def.id] ?? ''
                    const active = capturing === def.id
                    return (
                      <div
                        key={def.id}
                        className="annot-set-row"
                        data-testid={`annot-binding-row-${def.id}`}
                      >
                        <span className="annot-set-row-label">{t(def.labelKey)}</span>
                        <button
                          type="button"
                          className={`annot-set-key${active ? ' capturing' : ''}`}
                          data-testid={`annot-binding-${def.id}`}
                          onClick={() => {
                            setConflict('')
                            setCapturing(active ? null : def.id)
                          }}
                        >
                          {active ? t('settings.pressKey') : (formatCombo(value) || t('settings.unbound'))}
                        </button>
                      </div>
                    )
                  })}
                </div>
              )
            })}
            <div className="annot-set-foot">
              <button
                type="button"
                className="annot-set-btn"
                data-testid="annot-bindings-reset"
                onClick={resetBindings}
              >
                {t('settings.resetBindings')}
              </button>
            </div>
          </div>
        )}

        {tab === 'ai' && (
          <div className="annot-set-pane" data-testid="annot-settings-ai">
            <div className="annot-set-group">
              <div className="annot-set-group-title">{t('settings.ai.modelSection')}</div>
              <div className="annot-form-row">
                <span className="annot-form-label">{t('settings.ai.model')}</span>
                <select
                  className="annot-select"
                  value={draft.model}
                  data-testid="annot-ai-model"
                  onChange={(e) => patchDraft({ model: e.target.value })}
                >
                  <option value="">{t('settings.ai.autoModel')}</option>
                  {draft.model && !samModels.some((m) => m.name === draft.model) && (
                    <option value={draft.model}>{draft.model}</option>
                  )}
                  {samModels.map((m) => (
                    <option key={m.name} value={m.name} title={m.title || m.message}>
                      {m.available ? m.name : `${m.name} · ${t('settings.ai.notDownloaded')}`}
                    </option>
                  ))}
                </select>
              </div>
              <div className="annot-muted annot-set-hint">
                {t('settings.ai.backend', { backend: samBackend || '—' })}
              </div>
              <div className="annot-form-row">
                <span className="annot-form-label">{t('settings.ai.device')}</span>
                <select
                  className="annot-select"
                  value={draft.device}
                  data-testid="annot-ai-device"
                  onChange={(e) => patchDraft({ device: e.target.value as AnnotAiSettings['device'] })}
                >
                  <option value="auto">{t('settings.ai.deviceAuto')}</option>
                  <option value="cuda">{t('settings.ai.deviceCuda')}</option>
                  <option value="cpu">{t('settings.ai.deviceCpu')}</option>
                </select>
              </div>
              <label className="annot-check-row">
                <input
                  type="checkbox"
                  checked={draft.half}
                  data-testid="annot-ai-half"
                  onChange={(e) => patchDraft({ half: e.target.checked })}
                />
                <span>{t('settings.ai.half')}</span>
              </label>
              <div className="annot-form-row">
                <span className="annot-form-label">{t('settings.ai.pick')}</span>
                <select
                  className="annot-select"
                  value={draft.pick}
                  data-testid="annot-ai-pick"
                  onChange={(e) => patchDraft({ pick: e.target.value as AnnotAiSettings['pick'] })}
                >
                  <option value="auto">{t('settings.ai.pickAuto')}</option>
                  <option value="anchor">{t('settings.ai.pickAnchor')}</option>
                  <option value="score">{t('settings.ai.pickScore')}</option>
                </select>
              </div>
              <div className="annot-form-row">
                <span className="annot-form-label" title={t('settings.ai.thresholdHint')}>
                  {t('settings.ai.threshold')}
                </span>
                <input
                  type="number"
                  step={0.25}
                  min={-3}
                  max={3}
                  className="annot-num-input"
                  value={draft.mask_threshold ?? ''}
                  data-testid="annot-ai-threshold"
                  onChange={(e) => patchDraft({
                    mask_threshold: e.target.value === '' ? null : Number(e.target.value),
                  })}
                />
              </div>
            </div>

            <div className="annot-set-group">
              <div className="annot-set-group-title">{t('settings.ai.contourSection')}</div>
              <div className="annot-form-row">
                <span className="annot-form-label">{t('settings.ai.maxPoints')}</span>
                <input
                  type="number"
                  step={10}
                  min={3}
                  max={2000}
                  className="annot-num-input"
                  value={draft.max_points}
                  data-testid="annot-ai-max-points"
                  onChange={(e) => patchDraft({ max_points: Number(e.target.value) })}
                />
              </div>
              <div className="annot-form-row">
                <span className="annot-form-label">{t('settings.ai.tolerance')}</span>
                <input
                  type="number"
                  step={0.0005}
                  min={0.00005}
                  max={0.5}
                  className="annot-num-input"
                  value={draft.tolerance}
                  data-testid="annot-ai-tolerance"
                  onChange={(e) => patchDraft({ tolerance: Number(e.target.value) })}
                />
              </div>
              <label className="annot-check-row">
                <input
                  type="checkbox"
                  checked={draft.largest_only}
                  data-testid="annot-ai-largest"
                  onChange={(e) => patchDraft({ largest_only: e.target.checked })}
                />
                <span>{t('settings.ai.largestOnly')}</span>
              </label>
              <label className="annot-check-row">
                <input
                  type="checkbox"
                  checked={draft.hover}
                  data-testid="annot-ai-hover"
                  onChange={(e) => patchDraft({ hover: e.target.checked })}
                />
                <span>{t('settings.ai.hover')}</span>
              </label>
              <div className="annot-form-row">
                <span className="annot-form-label">{t('settings.ai.hoverMs')}</span>
                <input
                  type="number"
                  step={10}
                  min={30}
                  max={1000}
                  className="annot-num-input"
                  value={draft.hover_ms}
                  data-testid="annot-ai-hover-ms"
                  onChange={(e) => patchDraft({ hover_ms: Number(e.target.value) })}
                />
              </div>
            </div>

            <div className="annot-set-group">
              <div className="annot-set-group-title">{t('settings.ai.weightsSection')}</div>
              <div className="annot-set-row">
                <span className="annot-set-row-label">
                  {draft.smart_weights || t('settings.ai.weightsNone')}
                </span>
                <button
                  type="button"
                  className="annot-set-btn"
                  data-testid="annot-ai-pick-weights"
                  onClick={() => void pickWeightsFor('smart_weights')}
                >
                  {t('settings.ai.pickWeights')}
                </button>
              </div>
            </div>

            <div className="annot-set-group">
              <div className="annot-set-group-title">{t('settings.ai.reviewSection')}</div>
              <div className="annot-set-row">
                <span className="annot-set-row-label annot-set-row-wrap">
                  {draft.review_weights || t('settings.ai.weightsNone')}
                </span>
                <button
                  type="button"
                  className="annot-set-btn"
                  data-testid="annot-ai-pick-review-weights"
                  onClick={() => void pickWeightsFor('review_weights')}
                >
                  {t('settings.ai.pickWeights')}
                </button>
              </div>
              <div className="annot-form-row">
                <span className="annot-form-label">{t('settings.ai.reviewConf')}</span>
                <input
                  type="number"
                  step={0.05}
                  min={0.01}
                  max={1}
                  className="annot-num-input"
                  value={draft.review_conf}
                  data-testid="annot-ai-review-conf"
                  onChange={(e) => patchDraft({ review_conf: Number(e.target.value) })}
                />
              </div>
            </div>

            <div className="annot-set-foot">
              <button
                type="button"
                className="annot-set-btn"
                data-testid="annot-ai-reset"
                onClick={() => setDraft({ ...DEFAULT_AI_SETTINGS })}
              >
                {t('settings.ai.resetAi')}
              </button>
              <button
                type="button"
                className="annot-set-btn primary"
                data-testid="annot-ai-save"
                onClick={saveAi}
              >
                {t('settings.ai.save')}
              </button>
            </div>
          </div>
        )}
      </div>
    </Modal>
  )
}
