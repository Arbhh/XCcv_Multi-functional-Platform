import { App as AntdApp, Button } from 'antd'
import { useTranslation } from 'react-i18next'
import { useAnnotateStore } from '../../store'
import type { AnnotCardDef } from '../registry'

function FileOpsCard() {
  const { t } = useTranslation('annotate')
  const { message } = AntdApp.useApp()
  const root = useAnnotateStore((s) => s.root)
  const currentPath = useAnnotateStore((s) => s.currentPath)
  const batch = useAnnotateStore((s) => s.batch)
  const reviewBusy = useAnnotateStore((s) => s.reviewBusy)
  const loadList = useAnnotateStore((s) => s.loadList)
  const pickRoot = useAnnotateStore((s) => s.pickRoot)
  const saveCurrent = useAnnotateStore((s) => s.saveCurrent)
  const setBatchDialogOpen = useAnnotateStore((s) => s.setBatchDialogOpen)
  const runReview = useAnnotateStore((s) => s.runReview)

  const onSave = async () => {
    if (!currentPath) {
      void message.info(t('card.fileops.saveEmpty'))
      return
    }
    const res = await saveCurrent()
    if (res.ok) void message.success(t('card.fileops.saved', { bytes: res.bytes ?? 0 }))
    else if (res.error) void message.error(t('card.fileops.saveFailed', { err: res.error }))
    else void message.info(t('card.fileops.saveEmpty'))
  }

  return (
    <div className="annot-card-content annot-btn-col">
      <Button size="small" data-testid="annot-fileops-pick" onClick={() => void pickRoot()}>
        {t('card.fileops.pickDir')}
      </Button>
      <Button
        size="small"
        data-testid="annot-fileops-refresh"
        disabled={!root}
        onClick={() => void loadList(root)}
      >
        {t('card.fileops.refresh')}
      </Button>
      <Button
        size="small"
        type="primary"
        data-testid="annot-fileops-save"
        disabled={!currentPath}
        onClick={() => void onSave()}
      >
        {t('card.fileops.save')}
      </Button>
      <Button
        size="small"
        data-testid="annot-fileops-batch"
        disabled={!root || !!batch}
        onClick={() => setBatchDialogOpen(true)}
      >
        {t('card.fileops.batch')}
      </Button>
      <Button
        size="small"
        data-testid="annot-fileops-review"
        disabled={!currentPath || reviewBusy}
        onClick={() => void runReview()}
      >
        {t('card.fileops.review')}
      </Button>
    </div>
  )
}

export const fileOpsCard: AnnotCardDef = {
  id: 'fileops',
  titleKey: 'card.fileops.title',
  component: FileOpsCard,
  defaultVisible: true,
  order: 20,
}
