import { useState } from 'react'
import { App as AntdApp, Button, Input, Select, Switch, Tabs } from 'antd'
import { useTranslation } from 'react-i18next'
import { flowApi } from '../../bridge/api'
import { p } from '../../lib/punct'
import type { CustomOpDef, CustomOpPort, FlowParamSpec } from '../../bridge/contracts'
import './workbench.css'

const PARAM_TYPES = ['int', 'float', 'bool', 'str', 'enum']
const PORT_TYPES = ['image', 'number', 'bool', 'str', 'geometry', 'result', 'detections', 'image_list', 'result_list']

/**
 * 自定义算子编辑器（Web 原生四页签，对齐 Qt OperatorEditorDialog）：
 * 信息 / 参数 / 端口 / 实现；保存走 flow.custom_save 复用 custom_ops.save_op
 * 的校验与热重载，失败显示真实校验错误（不静默吞错）。
 */
export function CustomOpEditor({ definition, onSaved, onCancel }: {
  definition: CustomOpDef
  onSaved: (id: string) => void
  onCancel: () => void
}) {
  const { t } = useTranslation('workbench')
  const { message } = AntdApp.useApp()
  const [def, setDef] = useState<CustomOpDef>(definition)
  const [saving, setSaving] = useState(false)
  const [compositeText, setCompositeText] = useState(() =>
    JSON.stringify(definition.composite ?? {}, null, 1))
  const [compositeInvalid, setCompositeInvalid] = useState(false)

  const patch = (p: Partial<CustomOpDef>) => setDef((d) => ({ ...d, ...p }))
  const patchParam = (key: string, p: Partial<FlowParamSpec>) =>
    setDef((d) => {
      const spec = (d.params || {})[key]
      if (!spec) return d
      return { ...d, params: { ...(d.params || {}), [key]: { ...spec, ...p } } }
    })
  const patchPorts = (side: 'inputs' | 'outputs', idx: number,
                      p: Partial<CustomOpPort> | null) =>
    setDef((d) => {
      const list = [...(d[side] || [])]
      if (p === null) list.splice(idx, 1)
      else if (idx < 0) list.push(p as CustomOpPort)
      else list[idx] = { ...list[idx], ...p }
      return { ...d, [side]: list }
    })
  const save = async () => {
    if (def.kind === 'composite' && compositeInvalid) {
      void message.error(`${t('opSaveFail')}${p('colon')}${t('opInvalidJson')}`)
      return
    }
    setSaving(true)
    try {
      const r = await flowApi.customSave(def)
      onSaved(r.id)
    } catch (e) {
      void message.error(`${t('opSaveFail')}${p('colon')}${String((e as { message?: string })?.message ?? e)}`)
    } finally {
      setSaving(false)
    }
  }

  const info = (
    <div className="wb-op-editor-form">
      <label>{t('opFieldId')}</label>
      <Input
        data-testid="coe-id"
        value={def.id}
        onChange={(e) => patch({ id: e.target.value })}
      />
      <label>{t('opFieldTitle')}</label>
      <Input
        data-testid="coe-title"
        value={def.title}
        onChange={(e) => patch({ title: e.target.value })}
      />
      <label>{t('opFieldKind')}</label>
      <Select
        data-testid="coe-kind"
        value={def.kind}
        options={[{ value: 'script', label: 'script' }, { value: 'composite', label: 'composite' }]}
        onChange={(v) => {
          const kind = v as 'script' | 'composite'
          setDef((d) => ({ ...d, kind,
            ...(kind === 'script' && !d.script
              ? { script: { code: 'def run(inputs, params, ctx):\n    return {}' } } : {}),
            ...(kind === 'composite' && !d.composite
              ? { composite: { graph: { nodes: [], links: [] }, input_map: {}, output_map: {} } } : {}),
          }))
        }}
      />
      <label>{t('opFieldDesc')}</label>
      <Input.TextArea
        data-testid="coe-desc"
        rows={3}
        value={def.description}
        onChange={(e) => patch({ description: e.target.value })}
      />
    </div>
  )

  const params = (
    <div className="wb-op-editor-table" data-testid="coe-params">
      {Object.entries(def.params || {}).map(([key, spec]) => (
        <div className="wb-op-editor-row" key={key}>
          <Input value={key} disabled aria-label={t('opFieldParamKey')} />
          <Input
            value={spec.label}
            aria-label={t('opFieldParamLabel')}
            onChange={(e) => patchParam(key, { label: e.target.value })}
          />
          <Select
            value={spec.type}
            options={PARAM_TYPES.map((v) => ({ value: v, label: v }))}
            onChange={(v) => patchParam(key, { type: v as FlowParamSpec['type'] })}
          />
          <Input
            value={spec.default == null ? '' : String(spec.default)}
            placeholder={t('opFieldParamDefault')}
            onChange={(e) => patchParam(key, { default: parseParam(e.target.value, spec.type) })}
          />
          <Button
            danger
            onClick={() => {
              const next = { ...(def.params || {}) }
              delete next[key]
              patch({ params: next })
            }}
          >
            {t('opRowRemove')}
          </Button>
        </div>
      ))}
      <Button
        data-testid="coe-param-add"
        onClick={() => {
          const key = `p${Object.keys(def.params || {}).length + 1}`
          patch({ params: { ...(def.params || {}), [key]: { label: key, type: 'str', default: '' } } })
        }}
      >
        {t('opRowAdd')}
      </Button>
    </div>
  )

  const ports = (
    <div className="wb-op-editor-table" data-testid="coe-ports">
      {(['inputs', 'outputs'] as const).map((side) => (
        <div key={side}>
          <strong>{side === 'inputs' ? t('opFieldInputs') : t('opFieldOutputs')}</strong>
          {(def[side] || []).map((port, idx) => (
            <div className="wb-op-editor-row" key={`${side}-${idx}`}>
              <Input
                value={port.name}
                aria-label={t('opFieldPortName')}
                onChange={(e) => patchPorts(side, idx, { name: e.target.value })}
              />
              <Select
                value={port.type}
                options={PORT_TYPES.map((v) => ({ value: v, label: v }))}
                onChange={(v) => patchPorts(side, idx, { type: String(v) })}
              />
              {side === 'inputs' && (
                <Switch
                  checked={Boolean(port.required)}
                  onChange={(v) => patchPorts(side, idx, { required: v })}
                />
              )}
              <Button
                danger
                onClick={() => patchPorts(side, idx, null)}
              >
                {t('opRowRemove')}
              </Button>
            </div>
          ))}
          <Button
            data-testid={`coe-${side}-add`}
            onClick={() => patchPorts(side, -1, { name: `port${(def[side] || []).length + 1}`, type: 'image', required: false })}
          >
            {t('opRowAdd')}
          </Button>
        </div>
      ))}
    </div>
  )

  const impl = def.kind === 'script' ? (
    <div className="wb-op-editor-form">
      <label>{t('opFieldScript')}</label>
      <Input.TextArea
        data-testid="coe-script"
        rows={14}
        value={def.script?.code ?? ''}
        onChange={(e) => patch({ script: { code: e.target.value } })}
      />
      <span className="panel-hint">{t('opScriptHint')}</span>
    </div>
  ) : (
    <div className="wb-op-editor-form">
      <label>{t('opFieldComposite')}</label>
      <Input.TextArea
        data-testid="coe-composite"
        rows={14}
        value={compositeText}
        onChange={(e) => {
          setCompositeText(e.target.value)
          try {
            patch({ composite: JSON.parse(e.target.value) as Record<string, unknown> })
            setCompositeInvalid(false)
          } catch {
            // 编辑中途非法 JSON 保留输入原文不落盘（不回滚未完成编辑）；
            // 保存时拒绝对非法 JSON 提交，由桥层做最终校验
            setCompositeInvalid(true)
          }
        }}
      />
    </div>
  )

  return (
    <div data-testid="coe-root">
      <Tabs
        items={[
          { key: 'info', label: t('opTabInfo'), children: info },
          { key: 'params', label: t('opTabParams'), children: params },
          { key: 'ports', label: t('opTabPorts'), children: ports },
          { key: 'impl', label: t('opTabImpl'), children: impl },
        ]}
      />
      <div className="btn-row">
        <span style={{ flex: 1 }} />
        <Button data-testid="coe-cancel" onClick={onCancel}>{t('opCancel')}</Button>
        <Button type="primary" loading={saving} data-testid="coe-save" onClick={() => void save()}>
          {t('opSave')}
        </Button>
      </div>
    </div>
  )
}

function parseParam(text: string, typ: FlowParamSpec['type']) {
  if (typ === 'int') return Number.parseInt(text, 10) || 0
  if (typ === 'float') return Number.parseFloat(text) || 0
  if (typ === 'bool') return text.toLowerCase() === 'true'
  return text
}
