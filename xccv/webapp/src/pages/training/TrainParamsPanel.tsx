import { showBridgeError } from '../../bridge/errorHints'
import { useState, type ReactNode } from 'react'
import { App as AntdApp, Button, Checkbox, Collapse, InputNumber, Modal, Select } from 'antd'
import { CaretRightOutlined, ReloadOutlined, StarOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import SegTabs from '../../app/SegTabs'
import { devApi, systemApi, trainingApi } from '../../bridge/api'
import { p } from '../../lib/punct'
import { useTrainingStore } from './useTrainingStore'
import { modelDescText } from '../../bridge/modelLabels'

type Mode = 'quick' | 'expert'

/** 快速配置三预设卡（对齐 Qt _PRESET_DEFS：键/名称/描述/参数预设/固定色）。 */
const PRESETS: { key: string; titleKey: string; descKey: string; color: string; params: Record<string, unknown> }[] = [
  { key: 'fast', titleKey: 'preset.fast', descKey: 'preset.fastDesc', color: '#b45309',
    params: { epochs: 30, freeze_backbone: true, patience: 10, use_amp: true } },
  { key: 'balanced', titleKey: 'preset.balanced', descKey: 'preset.balancedDesc', color: '#11809c',
    params: { epochs: 100, freeze_backbone: false, industrial_opt: true, use_amp: true } },
  { key: 'quality', titleKey: 'preset.quality', descKey: 'preset.qualityDesc', color: '#1d8a53',
    params: { epochs: 300, freeze_backbone: false, use_amp: true, tf32: true, patience: 20 } },
]

/** 免训练范式（free）预设卡（对齐 Qt _PRESET_DEFS_FREE）：免训练模型无轮次
 * 语义——按支持集张数/增强样本数给档位；k-shot 上限 12 既定约束。键复用
 * fast/balanced/quality（预设应用逻辑按当前模式取对应 defs）。 */
const FREE_PRESETS: typeof PRESETS = [
  { key: 'fast', titleKey: 'preset.freeFast', descKey: 'preset.freeFastDesc', color: '#b45309',
    params: { k_shot: 2, aug_count: 6 } },
  { key: 'balanced', titleKey: 'preset.freeBalanced', descKey: 'preset.freeBalancedDesc', color: '#11809c',
    params: { k_shot: 4, aug_count: 30 } },
  { key: 'quality', titleKey: 'preset.freeQuality', descKey: 'preset.freeQualityDesc', color: '#1d8a53',
    params: { k_shot: 8, aug_count: 60 } },
]

/** 模型家族（前端显隐门控，单一事实源仍是引擎 FAMILY_PARAM_DEFAULTS；
 * 此处只决定「哪些参数行对该模型有意义」）。 */
const RCNN_MODELS = new Set(['fasterrcnn', 'maskrcnn', 'maskrcnn18'])

/** 表单行结构（Qt QFormLayout 同构）：Row=一行（可并排两个字段），
 * Field=「标签 + 控件」左右排列的单一字段——杜绝网格 auto-flow 错流。 */
function Row({ children }: { children: ReactNode }) {
  return <div className="qt-row">{children}</div>
}

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="qt-field">
      <label className="qt-label" title={hint}>{label}{hint ? ' ⓘ' : ''}</label>
      {children}
    </div>
  )
}

function CheckRow({ checked, onChange, children }: {
  checked: boolean; onChange: (v: boolean) => void; children: ReactNode
}) {
  return (
    <div className="qt-check-row">
      <Checkbox checked={checked} onChange={(e) => onChange(e.target.checked)}>
        {children}
      </Checkbox>
    </div>
  )
}

/** 训练参数面板（对齐 Qt 信息页 g4：⚡快速配置 / 专家模式双轨 +
 * ✨智能推荐配置（模式行右端）；保存参数与 ▶ 开始训练）。
 * 专家表单为唯一数据源；Quick 行与专家表单绑定同一参数键。 */
export default function TrainParamsPanel({ onStart }: { onStart: () => void }) {
  const { t } = useTranslation('training')
  const { message } = AntdApp.useApp()
  const params = useTrainingStore((s) => s.params)
  const models = useTrainingStore((s) => s.models)
  const setParam = useTrainingStore((s) => s.setParam)
  const saveParams = useTrainingStore((s) => s.saveParams)
  const selected = useTrainingStore((s) => s.selected)
  const [mode, setMode] = useState<Mode>('quick')
  const [recommend, setRecommend] = useState<string>('')
  const [preflightOpen, setPreflightOpen] = useState(false)
  const [findings, setFindings] = useState<{
    level: string; code: string; message: string; field: string; value: unknown; apply_text: string
  }[]>([])

  const num = (key: string, fallback: number): number => {
    const v = params[key]
    return typeof v === 'number' && Number.isFinite(v) ? v : fallback
  }
  const flag = (key: string): boolean => Boolean(params[key])
  const modelName = String(params.model_name ?? '')
  const modelSpec = models.find((m) => m.name === modelName)
  const isFree = modelSpec?.train_mode === 'free'
  const isKshot = Boolean(modelSpec?.support_k_shot)
  // 家族门控（对齐 Qt 语义：家族专属参数只对该家族展示；免训练范式隐藏
  // 全部轮次类参数与工业/加速区）
  const isRcnn = RCNN_MODELS.has(modelName)
  const isMask = modelName === 'maskrcnn' || modelName === 'maskrcnn18'
  const isSlim = modelName === 'maskrcnn18'
  const isYolo = modelName.startsWith('yolo')
  const task = String(useTrainingStore.getState().detail?.project.task ?? '')
  const isDetSeg = task === 'detection' || task === 'segmentation'
  const isOcr = task === 'ocr'
  const presets = isFree ? FREE_PRESETS : PRESETS
  const showPresetCards = !isFree || isKshot
  const resize = (params.augment_ops as { resize?: { width?: number; height?: number } } | undefined)?.resize
  const splitWarn = num('train_ratio', 0.8) + num('val_ratio', 0.2) > 1.001

  const browseWeights = async () => {
    try {
      const r = await systemApi.pickFile('weights', String(params.transfer_file ?? '') || undefined)
      if (r.path) setParam('transfer_file', r.path)
    } catch (e) {
      showBridgeError(e)
    }
  }

  const applyPreset = async (p: typeof PRESETS[number]) => {
    for (const [k, v] of Object.entries(p.params)) setParam(k, v)
    setMode('expert')
    void message.success(t('preset.applied', { name: t(p.titleKey) }))
    await recommendNow()
  }

  const recommendNow = async () => {
    if (!selected) return
    try {
      const r = await trainingApi.recommend(selected)
      if (r.recommendations.length === 0) {
        setRecommend(t('recommend.none'))
        return
      }
      for (const item of r.recommendations) {
        if (item.key === 'augment_probs') {
          // 概率整体抬升：把已启用算子的概率统一设为推荐值
          const probs = { ...((params.augment_probs ?? {}) as Record<string, number>) }
          for (const k of Object.keys(probs)) probs[k] = Number(item.value)
          setParam('augment_probs', probs)
        } else {
          setParam(item.key, item.value)
        }
      }
      setRecommend(r.recommendations.map((x) => x.reason).join(p('semiSep')))
      await saveParams()
    } catch (e) {
      showBridgeError(e)
    }
  }

  const save = async () => {
    try {
      const n = await saveParams()
      void message.success(t('act.saved', { n }))
    } catch (e) {
      void message.error(t('msg.saveFail', { msg: (e as Error).message }))
    }
  }

  const resetDefaults = async () => {
    const d = useTrainingStore.getState().detail?.params ?? {}
    for (const k of ['model_name', 'epochs', 'batch_size', 'learning_rate', 'weight_decay', 'device', 'k_shot', 'aug_count']) {
      if (k in d) setParam(k, d[k])
    }
    void message.success(t('act.resetOk'))
  }

  /** 启动前预检：提示/警告汇总一窗（Qt 同口径，不阻止训练）；
   * 开关遵循开发者选项——关闭预检直接开始，仅提示级时不弹窗（⚙ 可配置）。 */
  const startWithPreflight = async () => {
    if (!selected) return
    await saveParams().catch(() => undefined)
    const opt = await devApi.get().then((r) => r.options).catch(() => null)
    if (opt && !opt.preflight_enabled) {
      onStart()
      return
    }
    try {
      const r = await trainingApi.preflight(selected)
      if (r.findings.length === 0) {
        onStart()
        return
      }
      const hasWarn = r.findings.some((f) => f.level === 'warn')
      if (!hasWarn && !(opt?.preflight_info_popup ?? true)) {
        onStart()
        return
      }
      setFindings(r.findings)
      setPreflightOpen(true)
    } catch {
      // 预检失败不挡训练（后端会给出更准确的启动错误）
      onStart()
    }
  }

  const applyFinding = async (item: typeof findings[number]) => {
    if (!item.field) return
    setParam(item.field, item.value)
    await saveParams().catch(() => undefined)
    setFindings((prev) => prev.filter((x) => x.code !== item.code))
  }

  const numField = (label: string, key: string, min: number, max: number, step = 1, hint?: string) => (
    <Field label={label} hint={hint}>
      <InputNumber min={min} max={max} step={step} value={num(key, 0)}
        onChange={(v) => typeof v === 'number' && setParam(key, v)} />
    </Field>
  )

  const checkField = (key: string, labelKey: string) => (
    <CheckRow checked={flag(key)} onChange={(v) => setParam(key, v)}>{t(labelKey)}</CheckRow>
  )

  const modelSelect = (
    <Field label={t('f.model')}>
      <Select value={String(params.model_name ?? '') || undefined} placeholder={t('f.modelPh')}
        options={models.map((m) => ({ value: m.name, label: `${m.name}  (${modelDescText(m.name, m.desc)})` }))}
        onChange={(v) => {
          setParam('model_name', v)
          // 切模型带入建议学习率（对齐 Qt DEFAULT_LR 联动；单一来源=后端）
          const lr = models.find((m) => m.name === v)?.default_lr
          if (typeof lr === 'number' && lr > 0) setParam('learning_rate', lr)
        }} />
    </Field>
  )
  const deviceSelect = (
    <Field label={t('f.device')}>
      <Select value={String(params.device ?? 'auto')}
        options={[{ value: 'auto', label: t('dev.auto') }, { value: 'cpu', label: 'CPU' }, { value: 'cuda', label: 'GPU' }]}
        onChange={(v) => setParam('device', v)} />
    </Field>
  )
  const sizeText = isOcr
    ? '32 × 160 (CRNN)'
    : modelName === 'cif'
      ? '224 × 224 (CIF)'
      : resize?.width && resize?.height
        ? `${resize.width} × ${resize.height}${p('paren', { text: t('f.sizeFromResize') })}`
        : t('f.sizeDefault')
  const inputSizeHint = (
    <Field label={t('f.inputSize')}>
      <span className="accent-hint" data-testid="input-size-hint">
        {sizeText}{isYolo && flag('p2_head') ? ` · ${t('f.p2VramHint')}` : ''}
      </span>
    </Field>
  )

  const expertSections = (
    <>
      <Collapse ghost defaultActiveKey={['basic']} items={[
        { key: 'basic', label: t('sec.basic'), children: (
          <div className="qt-form">
            <Row>{modelSelect}</Row>
            {checkField('transfer', 'f.transfer')}
            <Row>
              <Field label={t('f.transferFile')}>
                <input className="qt-path" readOnly value={String(params.transfer_file ?? '')} />
                <Button size="small" onClick={() => void browseWeights()}>{t('f.browse')}</Button>
              </Field>
            </Row>
            {/* 免训练范式（free）无批量/轮次/学习率语义——整块隐藏（Qt 同口径） */}
            {!isFree && (
              <>
                <Row>
                  {numField(t('f.batch'), 'batch_size', 1, 256, 1, t('hint.batch'))}
                  {numField(t('f.epochs'), 'epochs', 1, 2000, 1, t('hint.epochs'))}
                </Row>
                <Row>
                  {numField(t('f.lr'), 'learning_rate', 0.000001, 1, 0.0001)}
                  {numField(t('f.wd'), 'weight_decay', 0, 1, 0.0001)}
                </Row>
              </>
            )}
            <Row>{deviceSelect}</Row>
            {/* k-shot 模型（subspacead）：支持集张数 + 增强样本数成对出现
                （对齐 Qt：非 k-shot 的免训练模型两者都不展示） */}
            {isKshot && (
              <Row>
                {numField(t('f.kShot'), 'k_shot', 1, 12)}
                {numField(t('f.augCount'), 'aug_count', 0, 60)}
              </Row>
            )}
          </div>
        ) },
        { key: 'data', label: t('sec.data'), children: (
          <div className="qt-form">
            <Row>{inputSizeHint}</Row>
            {isRcnn && <Row>{numField(t('f.trainInput'), 'train_input', 0, 4096, 32)}</Row>}
            {isRcnn && checkField('tiling', 'fam.tiling')}
            {isRcnn && <Row>{numField(t('f.tileSize'), 'tile_size', 256, 2048, 32)}</Row>}
            {isDetSeg && checkField('use_negatives', 'f.negatives')}
            <Row>
              {numField(t('f.trainRatio'), 'train_ratio', 0.1, 1, 0.05)}
              {numField(t('f.valRatio'), 'val_ratio', 0, 0.9, 0.05)}
            </Row>
            {splitWarn && <div className="split-warn" data-testid="split-warn">{t('warn.split')}</div>}
            {checkField('group_split', 'fam.groupSplit')}
            {/* 倍增/早停/评估间隔/逐轮权重：免训练范式无轮次语义，隐藏 */}
            {!isFree && (
              <>
                <Row>
                  {numField(t('f.multiply'), 'multiply_factor', 1, 50)}
                  {numField(t('f.patience'), 'patience', 0, 200)}
                </Row>
                <Row>{numField(t('f.evalInterval'), 'eval_interval', 1, 100)}</Row>
                {checkField('save_epoch_weights', 'sw.saveEpochWeights')}
              </>
            )}
          </div>
        ) },
        // 免训练范式整区隐藏（冻结骨干/工业损失/AMP/TF32 均无消费点）；
        // OCR（CRNN）只留确定性开关，隐藏冻结骨干/工业优化/灰度/AMP 等不消费项
        !isFree && { key: 'industrial', label: t('sec.industrial'), children: (
          <div className="qt-form">
            {!isOcr && checkField('industrial_opt', 'sw.industrialOpt')}
            {!isOcr && checkField('freeze_backbone', 'sw.freezeBackbone')}
            {isRcnn && checkField('rpn_reduced', 'fam.rpnReduced')}
            {isMask && checkField('mask_head_light', 'fam.maskHeadLight')}
            {isRcnn && checkField('anchor_small', 'fam.anchorSmall')}
            {isSlim && checkField('slim_head', 'fam.slimHead')}
            {isYolo && checkField('p2_head', 'fam.p2Head')}
            {!isOcr && (
              <CheckRow checked={String(params.color_mode ?? 'color') === 'gray'}
                onChange={(v) => setParam('color_mode', v ? 'gray' : 'color')}>
                {t('f.grayTrain')}
              </CheckRow>
            )}
            {checkField('deterministic', 'sw.deterministic')}
            {isRcnn && (
              <Row>
                <Field label={t('fam.rcnnOptimizer')}>
                  <Select value={String(params.rcnn_optimizer ?? 'adamw')}
                    options={[{ value: 'adamw', label: 'AdamW' }, { value: 'sgd', label: 'SGD' }]}
                    onChange={(v) => setParam('rcnn_optimizer', v)} />
                </Field>
              </Row>
            )}
            {isRcnn && (
              <Row>
                {numField(t('fam.rcnnLr'), 'rcnn_learning_rate', 0, 1, 0.0001)}
                {numField(t('fam.rcnnWd'), 'rcnn_weight_decay', 0, 0.5, 0.01)}
              </Row>
            )}
            {!isOcr && checkField('use_amp', 'sw.useAmp')}
            {!isOcr && checkField('tf32', 'sw.tf32')}
          </div>
        ) },
      ].filter(Boolean) as { key: string; label: string; children: ReactNode }[]} />
    </>
  )

  const quickRows = (
    <div className="qt-form">
      <Row>{modelSelect}{deviceSelect}</Row>
      {/* 免训练范式：轮次/批量/学习率行隐藏；k-shot 模型换支持集/增强样本行 */}
      {!isFree && (
        <Row>
          <Field label={t('f.epochs')}>
            <span className="quick-spin"><InputNumber min={1} max={2000} value={num('epochs', 50)}
              onChange={(v) => typeof v === 'number' && setParam('epochs', v)} /><i>{t('unit.epoch')}</i></span>
          </Field>
          {numField(t('f.batch'), 'batch_size', 1, 256)}
        </Row>
      )}
      {!isFree && (
        <Row>
          <Field label={t('f.lr')}>
            <span className="quick-spin"><InputNumber min={0.000001} max={1} step={0.0001} value={num('learning_rate', 0.001)}
              onChange={(v) => typeof v === 'number' && setParam('learning_rate', v)} /></span>
          </Field>
          <Field label={t('f.inputSize')}>
            <span className="accent-hint">
              {resize?.width && resize?.height ? `${resize.width} × ${resize.height}` : t('f.sizeDefault')}
            </span>
          </Field>
        </Row>
      )}
      {isFree && isKshot && (
        <Row>
          {numField(t('f.kShot'), 'k_shot', 1, 12)}
          {numField(t('f.augCount'), 'aug_count', 0, 60)}
        </Row>
      )}
      {isFree && !isKshot && (
        <Row>
          <Field label={t('f.inputSize')}>
            <span className="accent-hint">
              {resize?.width && resize?.height ? `${resize.width} × ${resize.height}` : t('f.sizeDefault')}
            </span>
          </Field>
        </Row>
      )}
    </div>
  )

  return (
    <fieldset className="qt-group" data-testid="train-params">
      <legend>{t('params.title')}</legend>
      <div className="params-mode-row">
        <SegTabs ariaLabel={t('params.title')} value={mode} onChange={(v) => setMode(v as Mode)}
          options={[{ label: `⚡ ${t('mode.quick')}`, value: 'quick' }, { label: t('mode.expert'), value: 'expert' }]} />
        <span className="params-spring" />
        {mode === 'expert' && (
          <Button size="small" icon={<ReloadOutlined />} onClick={() => void resetDefaults()}>
            {t('act.reset')}
          </Button>
        )}
        <Button size="small" icon={<StarOutlined />} onClick={() => void recommendNow()} data-testid="recommend-btn">
          {t('recommend.btn')}
        </Button>
      </div>
      {recommend && <div className="recommend-note" data-testid="recommend-note">{recommend}</div>}
      {mode === 'quick' && (
        <>
          {showPresetCards && (
            <div className="preset-cards">
              {presets.map((p) => (
                <button key={p.key} type="button" className="preset-card" style={{ borderColor: p.color }}
                  onClick={() => void applyPreset(p)} data-testid={`preset-${p.key}`}>
                  <b style={{ color: p.color }}>{t(p.titleKey)}</b>
                  <span>{t(p.descKey)}</span>
                </button>
              ))}
            </div>
          )}
          {quickRows}
        </>
      )}
      {mode === 'expert' && expertSections}
      <div className="train-actions">
        <Button onClick={() => void save()} data-testid="training-save">{t('act.save')}</Button>
        <Button type="primary" icon={<CaretRightOutlined />} onClick={() => void startWithPreflight()} data-testid="training-start">
          {t('act.start')}
        </Button>
      </div>
      <Modal open={preflightOpen} forceRender title={t('preflight.title')}
        okText={t('preflight.startAnyway')} cancelText={t('act.cancel')}
        onCancel={() => setPreflightOpen(false)}
        onOk={() => { setPreflightOpen(false); onStart() }}>
        <ul className="preflight-list">
          {findings.map((f) => (
            <li key={f.code} className={f.level === 'warn' ? 'warn' : 'info'}>
              <span>{f.message}</span>
              {f.apply_text && (
                <Button size="small" onClick={() => void applyFinding(f)}>{f.apply_text}</Button>
              )}
            </li>
          ))}
        </ul>
      </Modal>
    </fieldset>
  )
}
