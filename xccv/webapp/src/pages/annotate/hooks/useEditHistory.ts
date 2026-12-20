/**
 * 撤销/重做订阅（栈本体在 store，≥100 步）：供键盘与界面消费 canUndo/canRedo。
 */
import { useAnnotateStore } from '../store'

export function useEditHistory(): { canUndo: boolean; canRedo: boolean } {
  const past = useAnnotateStore((s) => s.past.length)
  const future = useAnnotateStore((s) => s.future.length)
  return { canUndo: past > 0, canRedo: future > 0 }
}
