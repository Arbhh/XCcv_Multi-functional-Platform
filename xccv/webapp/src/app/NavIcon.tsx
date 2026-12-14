/**
 * 主界面左侧导航图标：程序化 SVG，1:1 复刻桌面端 ui_widgets.nav_icon
 * 的线性风格（ai 四角星 / trad 调节滑杆 / flow 流程节点 / deploy 上行箭头
 * / settings 齿轮 / doc 文档 / about 信息圈），描边随 currentColor。
 */

interface Props {
  kind: 'ai' | 'trad' | 'flow' | 'deploy' | 'settings' | 'doc' | 'about'
  size?: number
}

/** 四角星路径（外接半径 ro / 内半径 ri，中心 cx,cy） */
function star4(cx: number, cy: number, ro: number, ri: number): string {
  const pts: string[] = []
  for (let i = 0; i < 8; i++) {
    const ang = (-90 + i * 45) * (Math.PI / 180)
    const r = i % 2 === 0 ? ro : ri
    pts.push(`${(cx + r * Math.cos(ang)).toFixed(2)},${(cy + r * Math.sin(ang)).toFixed(2)}`)
  }
  return `M${pts.join('L')}Z`
}

export default function NavIcon({ kind, size = 22 }: Props) {
  const s = 24
  const stroke = {
    stroke: 'currentColor',
    strokeWidth: 2,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    fill: 'none',
  }
  const fillStroke = { ...stroke, fill: 'currentColor' }
  const body = (() => {
    switch (kind) {
      case 'ai':
        return (
          <>
            <path d={star4(12, 12, 7.2, 2.9)} {...fillStroke} />
            <path d={star4(18.7, 5.8, 2.9, 1.2)} {...fillStroke} />
          </>
        )
      case 'trad':
        return (
          <>
            <line x1={4.3} y1={7.2} x2={19.7} y2={7.2} {...stroke} />
            <line x1={4.3} y1={12} x2={19.7} y2={12} {...stroke} />
            <line x1={4.3} y1={16.8} x2={19.7} y2={16.8} {...stroke} />
            <circle cx={14.9} cy={7.2} r={2} {...stroke} style={{ fill: 'var(--xc-panel)' }} />
            <circle cx={9.1} cy={12} r={2} {...stroke} style={{ fill: 'var(--xc-panel)' }} />
            <circle cx={14.9} cy={16.8} r={2} {...stroke} style={{ fill: 'var(--xc-panel)' }} />
          </>
        )
      case 'flow':
        return (
          <>
            <rect x={7.7} y={4.3} width={8.6} height={5.3} rx={1.6} {...stroke} />
            <line x1={12} y1={9.6} x2={12} y2={12.5} {...stroke} />
            <line x1={7.7} y1={12.5} x2={16.3} y2={12.5} {...stroke} />
            <line x1={7.7} y1={12.5} x2={7.7} y2={14.9} {...stroke} />
            <line x1={16.3} y1={12.5} x2={16.3} y2={14.9} {...stroke} />
            <rect x={3.8} y={14.9} width={7.7} height={5.3} rx={1.6} {...stroke} />
            <rect x={12.5} y={14.9} width={7.7} height={5.3} rx={1.6} {...stroke} />
          </>
        )
      case 'deploy':
        return (
          <>
            <line x1={12} y1={4.8} x2={12} y2={14.9} {...stroke} />
            <polyline points="8.6,9.6 12,4.8 15.4,9.6" {...stroke} />
            <line x1={4.3} y1={19.2} x2={19.7} y2={19.2} {...stroke} />
          </>
        )
      case 'settings':
        return (
          <>
            <circle cx={12} cy={12} r={4.8} {...stroke} />
            {Array.from({ length: 8 }, (_, i) => {
              const ang = i * 45 * (Math.PI / 180)
              const r1 = 6.2
              const r2 = 8.2
              return (
                <line
                  key={i}
                  x1={12 + r1 * Math.cos(ang)}
                  y1={12 + r1 * Math.sin(ang)}
                  x2={12 + r2 * Math.cos(ang)}
                  y2={12 + r2 * Math.sin(ang)}
                  {...stroke}
                />
              )
            })}
          </>
        )
      case 'doc':
        return (
          <>
            <rect x={6} y={3.8} width={12} height={16.4} rx={1.8} {...stroke} />
            <line x1={9} y1={8.4} x2={15} y2={8.4} {...stroke} />
            <line x1={9} y1={12} x2={15} y2={12} {...stroke} />
            <line x1={9} y1={15.6} x2={12.6} y2={15.6} {...stroke} />
          </>
        )
      case 'about':
        return (
          <>
            <circle cx={12} cy={12} r={8.2} {...stroke} />
            <line x1={12} y1={11} x2={12} y2={16.2} {...stroke} />
            <circle cx={12} cy={7.8} r={1.1} {...fillStroke} />
          </>
        )
    }
  })()
  return (
    <svg width={size} height={size} viewBox={`0 0 ${s} ${s}`} aria-hidden="true">
      {body}
    </svg>
  )
}
