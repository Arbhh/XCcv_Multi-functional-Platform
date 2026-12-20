/** 底部极简状态栏：分辨率 / 缩放 / 坐标 / RGB / 当前工具 / 保存态。 */
import { useTranslation } from 'react-i18next'
import { useAnnotateStore } from '../store'

export default function StatusBar() {
  const { t } = useTranslation('annotate')
  const image = useAnnotateStore((s) => s.image)
  const zoomPct = useAnnotateStore((s) => s.zoomPct)
  const cursor = useAnnotateStore((s) => s.cursor)
  const rgb = useAnnotateStore((s) => s.rgb)
  const tool = useAnnotateStore((s) => s.tool)
  const dirty = useAnnotateStore((s) => s.dirty)
  const savedAt = useAnnotateStore((s) => s.savedAt)

  const saveText = dirty ? t('status.unsaved') : savedAt ? t('status.saved') : t('status.ready')

  return (
    <div className="annot-status" data-testid="annot-status">
      <span className="annot-status-item" data-testid="annot-status-size">
        <span className="annot-status-k">{t('status.resolution')}</span>
        <span className="annot-status-v">
          {image ? `${image.width}×${image.height}` : t('status.noImage')}
        </span>
      </span>
      <span className="annot-status-item" data-testid="annot-status-zoom">
        <span className="annot-status-k">{t('status.zoom')}</span>
        <span className="annot-status-v">{zoomPct}%</span>
      </span>
      <span className="annot-status-item" data-testid="annot-status-coords">
        <span className="annot-status-k">{t('status.coords')}</span>
        <span className="annot-status-v">{cursor ? `${cursor.x}, ${cursor.y}` : '--'}</span>
      </span>
      <span className="annot-status-item" data-testid="annot-status-rgb">
        <span className="annot-status-k">{t('status.rgb')}</span>
        <span className="annot-status-v">{rgb || '--'}</span>
      </span>
      <span className="annot-status-item" data-testid="annot-status-tool">
        <span className="annot-status-k">{t('status.tool')}</span>
        <span className="annot-status-v">{t(`toolbar.${tool}`)}</span>
      </span>
      <span className="annot-status-tail" data-testid="annot-status-save">{saveText}</span>
    </div>
  )
}
