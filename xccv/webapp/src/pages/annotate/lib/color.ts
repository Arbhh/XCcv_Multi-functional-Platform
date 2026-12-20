/**
 * 标注类别配色：与原版一致——按标签在标签列表中的行号取固定调色板，
 * 同标签同色；画布、标签列表、标注列表、统计共用本模块（禁按形状序号取色）。
 */

export const LABEL_COLORMAP: [number, number, number][] = [
  [0, 159, 230], [178, 114, 0], [233, 180, 86], [115, 158, 0], [66, 228, 240],
  [0, 94, 213], [167, 121, 204], [0, 0, 0], [89, 89, 89], [227, 206, 166],
  [66, 3, 15], [135, 79, 130], [14, 167, 141], [68, 141, 194], [38, 66, 118],
  [211, 152, 162], [85, 169, 104], [39, 53, 35], [199, 84, 137], [140, 137, 242],
]

/** 按类别行号取色（未登记标签兜底第 0 色，与原版行为一致） */
export function labelColor(label: string, classes: string[]): string {
  let idx = classes.indexOf(label)
  if (idx < 0) idx = 0
  const [r, g, b] = LABEL_COLORMAP[idx % LABEL_COLORMAP.length]
  return `rgb(${r},${g},${b})`
}
