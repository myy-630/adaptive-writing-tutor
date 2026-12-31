import { useEffect, useMemo, useRef, useState } from 'react'
import type { KnowledgePath, SessionView } from './types'

type MapNode = SessionView['grammar_map'][number]

export function GrammarMindMap({ path, nodes }: { path?: KnowledgePath | null; nodes: MapNode[] }) {
  const target = path?.target.node
  const map = useMemo(() => {
    const values = nodes.length ? nodes : target ? [{ id: target.id, label: target.label, parent_id: null }] : []
    const byId = new Map(values.map(node => [node.id, node]))
    const children = new Map<string, MapNode[]>()
    for (const node of values) {
      if (node.parent_id && byId.has(node.parent_id)) {
        children.set(node.parent_id, [...(children.get(node.parent_id) ?? []), node])
      }
    }
    for (const siblings of children.values()) siblings.sort((a, b) => a.label.localeCompare(b.label, 'zh-CN'))
    const pathIds = new Set<string>()
    let current = target ? byId.get(target.id) : undefined
    while (current && !pathIds.has(current.id)) {
      pathIds.add(current.id)
      current = current.parent_id ? byId.get(current.parent_id) : undefined
    }
    const roots = values.filter(node => !node.parent_id || !byId.has(node.parent_id))
    return { byId, children, pathIds, roots }
  }, [nodes, target?.id, target?.label])
  const initialExpanded = () => new Set(map.pathIds.size ? map.pathIds : map.roots.map(node => node.id))
  const [expanded, setExpanded] = useState(initialExpanded)
  const viewport = useRef<HTMLDivElement>(null)
  const targetBranch = useRef<HTMLDivElement>(null)
  useEffect(() => { setExpanded(initialExpanded()) }, [map])
  useEffect(() => {
    const frame = requestAnimationFrame(() => {
      if (!viewport.current || !targetBranch.current) return
      const viewportRect = viewport.current.getBoundingClientRect()
      const targetRect = (targetBranch.current.querySelector<HTMLElement>(':scope > .mindmap-node') ?? targetBranch.current).getBoundingClientRect()
      if (targetRect.right > viewportRect.right) {
        viewport.current.scrollLeft += targetRect.right - viewportRect.right + 20
      }
    })
    return () => cancelAnimationFrame(frame)
  }, [map])

  function toggle(id: string) {
    setExpanded(previous => {
      const next = new Set(previous)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  function renderNode(node: MapNode, ancestors: Set<string>) {
    if (ancestors.has(node.id)) return null
    const nextAncestors = new Set(ancestors).add(node.id)
    const children = map.children.get(node.id) ?? []
    const active = node.id === target?.id
    const nodeClass = `mindmap-node${active ? ' is-target' : map.pathIds.has(node.id) ? ' is-path' : ''}`
    return <li key={node.id}><div className="mindmap-branch" ref={active ? targetBranch : undefined}>
      {children.length ? <button type="button" className={nodeClass} aria-expanded={expanded.has(node.id)} onClick={() => toggle(node.id)}>
        <span>{node.label}</span>{active && <small>当前知识点</small>}<span className="mindmap-toggle" aria-hidden="true">{expanded.has(node.id) ? '−' : '+'}</span>
      </button> : <span className={nodeClass}><span>{node.label}</span>{active && <small>当前知识点</small>}</span>}
      {children.length > 0 && expanded.has(node.id) && <ul>{children.map(child => renderNode(child, nextAncestors))}</ul>}
    </div></li>
  }

  return <div className="knowledge-path">
    <div className="mindmap-heading"><div><span className="mindmap-eyebrow">本轮知识点</span><strong>{target?.label ?? '当前版本暂未确定'}</strong></div>{path && <span className="mindmap-evidence">{path.target.evidence_count === 0 ? '尚无独立作答证据' : `待验证 · ${path.target.evidence_count} 条独立证据`}</span>}</div>
    {target && <div className="mindmap-breadcrumb" aria-label="知识分类路径">{Array.from(map.pathIds).reverse().map((id, index) => <span key={id}>{index > 0 && <i aria-hidden="true">›</i>}{map.byId.get(id)?.label}</span>)}</div>}
    <p className="mindmap-help">{target ? '高亮显示知识分类路径；点击节点展开，左右滑动查看。' : '当前版本暂无可标注的知识点；可以展开分类浏览语法思维导图。'}</p>
    <div className="mindmap-scroll" role="region" aria-label="语法思维导图" tabIndex={0} ref={viewport}>
      <ul className="mindmap-tree">{map.roots.map(node => renderNode(node, new Set()))}</ul>
    </div>
    {path && path.prerequisites.length > 0 && <div className="mindmap-prerequisites"><span>前置基础</span><div>{path.prerequisites.map(item => <span key={item.node.id}>{item.node.label} · {item.evidence_count === 0 ? '尚未验证' : `${item.evidence_count} 条独立证据`}</span>)}</div><small>这些是知识图谱中与当前知识点相连的前置知识。</small></div>}
  </div>
}
