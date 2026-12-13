import { useEffect, useState } from 'react';
import { ArrowRight, BookOpen, CheckCheck, ChevronRight, CircleDot, GitBranch, GitFork, History, Layers3, ListTree, Pause, Play, RotateCcw, ScanLine, SkipForward, Timer } from 'lucide-react';

type Branch = 'left' | 'right';
type Child = {id: number; branch: Branch; count: number; state: 'chosen' | 'queued'};
export type TreeEvent = {
  type: 'visited' | 'split' | 'leaf_visit' | 'queued' | 'revisited' | 'pruned';
  node_id: number; count?: number; parent_count?: number; parent_id?: number | null;
  children?: Child[]; query_projection?: number; threshold?: number; selected_branch?: Branch;
  scored?: number; lower_bound?: number; reason?: string;
};
export type Trace = {events: TreeEvent[]; limited?: boolean; trace_truncated?: boolean; vectors_scored?: number; leaves_visited?: number};
type Node = {id: number; count?: number; parent?: number; branch?: Branch; decision?: Child['state']; state?: string; split?: TreeEvent; last?: TreeEvent};
const labels: Record<string,string> = {chosen:'Chosen',queued:'Queued',visited:'Visited',split:'Split',revisited:'Revisited',leaf_visit:'Scored',pruned:'Pruned'};
const label = (s?: string) => s && labels[s] || 'Recorded';
const fmt = (value?: number) => value?.toLocaleString() ?? '—';

function graph(events: TreeEvent[]) {
  const nodes = new Map<number, Node>();
  function update(id: number, fields: Partial<Node>) {
    nodes.set(id, {id, ...nodes.get(id), ...fields});
  }
  for (const event of events) {
    const count = event.parent_count ?? event.count;
    update(event.node_id, {
      state:event.type, last:event, ...(count === undefined ? {} : {count}),
      ...(event.parent_id == null ? {} : {parent:event.parent_id}),
      ...(event.type === 'split' ? {split:event} : {})
    });
    for (const child of event.children ?? []) {
      update(child.id, {count:child.count, decision:child.state, state:child.state, branch:child.branch, parent:event.node_id});
    }
  }
  return nodes;
}

function explanation(node: Node) {
  const split = node.split;
  if (split && split.query_projection !== undefined && split.threshold !== undefined) {
    const p = split.query_projection, t = split.threshold;
    const chosen = split.selected_branch ?? split.children?.find(child => child.state === 'chosen')?.branch;
    const relation = p === t ? 'equals' : p < t ? 'is below' : 'is above';
    return 'The query projection (' + p.toPrecision(5) + ') ' + relation + ' the threshold (' + t.toPrecision(5) + ').' +
      (chosen ? ' Search chose the ' + chosen + ' child first and queued its sibling.' : '');
  }
  if (node.last?.reason === 'leaf_budget') return 'The leaf budget ran out with this branch still queued.';
  if (node.state === 'leaf_visit') return 'Search scored ' + fmt(node.last?.scored) + ' vectors in this leaf.';
  if (node.state === 'pruned') return 'The branch’s lower bound' + (node.last?.lower_bound != null ? ' (' + node.last.lower_bound.toPrecision(5) + ')' : '') + ' exceeded the current cutoff.';
  if (node.state === 'revisited') return 'Search returned to this previously queued branch.';
  if (node.state === 'queued') return 'This alternative was queued when its sibling was chosen.';
  if (node.state === 'chosen') return 'This child was selected at the parent split.';
  return 'Search entered this node with ' + fmt(node.count) + ' candidates.';
}

export function SearchTree({trace, mode, latency, teaching = false, names = {}}: {
  trace?: Trace; mode?: string; latency?: number; teaching?: boolean; names?: Record<number,string>
}) {
  const events = trace?.events ?? [];
  const [step, setStep] = useState(teaching ? 0 : -1);
  const [playing, setPlaying] = useState(false);
  const [focus, setFocus] = useState<number>();
  const [speed, setSpeed] = useState(900);
  useEffect(() => {
    if (!playing) return;
    if (step >= events.length - 1) { setPlaying(false); return; }
    const timer = window.setTimeout(() => setStep(step + 1), speed);
    return () => window.clearTimeout(timer);
  }, [playing, step, events.length, speed]);
  const visible = step < 0 ? events : events.slice(0, step + 1);
  const nodes = graph(visible);
  const active = events[step]?.node_id;
  const root = events[0]?.node_id;
  const selected = nodes.get(focus ?? active ?? root);
  const center = selected?.split || selected?.parent == null ? selected : nodes.get(selected.parent) ?? selected;
  const trail: Node[] = [];
  for (let n = selected; n && !trail.some(a => a.id === n?.id); n = n.parent == null ? undefined : nodes.get(n.parent)) trail.unshift(n);
  const pending = [...nodes.values()].filter(n => n.last?.reason === 'leaf_budget');
  function inspect(id: number) { setPlaying(false); setFocus(id); }
  function jump(next: number) { setPlaying(false); setFocus(undefined); setStep(next); }
  function card(n: Node) {
    const state = n.state ?? '';
    return <button key={n.id} className={'diagram-node ' + state} aria-pressed={selected?.id === n.id} data-node={n.id} data-count={n.count}
      data-active={active === n.id} onClick={() => inspect(n.id)}>
      <span className="node-lane">{n.branch ? n.branch + ' branch' : n.id === root ? 'Root' : 'Recorded node'}{active === n.id && <CircleDot size={13} aria-label="Active event"/>}</span>
      <strong>{names[n.id] ?? ('Node ' + n.id)}</strong>
      <small>{fmt(n.count)} candidates</small>
      <span className={'node-state ' + state}>{n.decision && n.decision !== state ? label(n.decision) + ' · ' : ''}{label(state)}</span>
    </button>;
  }
  const noTrace = mode === 'Exact Semantic' ? 'Exact Semantic scores the full vector index without branching.'
    : mode?.includes('Keywords') ? 'This keyword search used the term index. Choose Semantic Tree or Hybrid to explore branches.'
    : trace || mode ? 'This search returned no recorded tree events.' : 'Run a Semantic Tree or Hybrid search to explore its decisions.';
  return <section className="tree-workspace panel" aria-label="Search tree">
    <header className="panel-head"><span className="section-icon"><GitFork size={19}/></span><h2>Search tree</h2><span className="head-meta">{teaching ? 'Teaching example' : 'Traversal'}</span></header>
    {trace && <div className="tree-metrics">
      <span><ScanLine/>{fmt(trace.vectors_scored)} scored</span><span><Layers3/>{fmt(trace.leaves_visited)} leaves</span>
      {latency !== undefined && <span title="API retrieval time, including query encoding"><Timer/>{latency.toFixed(2)} ms</span>}
    </div>}
    {center && selected ? <>
      <div className="diagram-stage">
        <nav className="diagram-trail" aria-label="Tree ancestors">{trail.map((n,i) => <span key={n.id}>{i > 0 && <ChevronRight size={12}/>}<button aria-current={n.id === selected.id ? 'location' : undefined} onClick={() => inspect(n.id)}>{n.id === root ? 'Root' : '#' + n.id}</button></span>)}</nav>
        <div className="diagram-parent">{card(center)}</div>
        {!!center.split?.children?.length && <div className="diagram-children">{center.split.children.map(child => card(nodes.get(child.id)!))}</div>}
      </div>
      <div className="tree-legend" aria-label="Node states"><span>Solid · chosen or visited</span><span>Dashed · queued</span><span>Filled · scored</span><span>Red · pruned</span></div>
      <div className="node-inspector"><b><GitBranch size={15}/> Node {selected.id} · {fmt(selected.count)} candidates</b><p>{explanation(selected)}</p></div>
      <div className="tree-controls"><button aria-label="Reset" title="Reset to the first event" onClick={() => jump(0)}><RotateCcw/>Reset</button>
        <button className="control-primary" onClick={() => {setFocus(undefined); if (!playing && (step < 0 || step >= events.length - 1)) setStep(0); setPlaying(!playing);}}>
          {playing ? <Pause/> : <Play/>}{playing ? 'Pause' : 'Play'}</button>
        <button disabled={step === events.length - 1} onClick={() => jump(Math.min(step + 1,events.length - 1))}><SkipForward/>Step</button>
        <label className="replay-speed">Speed<select aria-label="Replay speed" value={speed} onChange={e=>setSpeed(Number(e.target.value))}><option value={1400}>0.5×</option><option value={900}>1×</option><option value={300}>3×</option></select></label>
        <span className="step-counter">{step < 0 ? 'Overview' : (step + 1) + ' / ' + events.length}</span></div>
      <div className="replay-timeline"><input type="range" aria-label="Replay event" min={0} max={events.length-1} value={Math.max(step,0)} onChange={e=>jump(Number(e.target.value))}/><button aria-pressed={step<0} onClick={()=>jump(-1)}>Overview</button></div>
      {trace?.limited && <div className="budget-note"><b>Leaf budget reached.</b> Results are approximate.
        {pending.length > 0 && <details><summary>{pending.length} recorded pending branches</summary><div className="pending-list">{pending.map(n => <button key={n.id} onClick={() => inspect(n.id)}>#{n.id} · {fmt(n.count)}</button>)}</div></details>}</div>}
      <details className="diagram-log"><summary><History size={15}/> Event history <span>{events.length}</span></summary>
        <ol>{events.map((e,i) => <li key={i}><button onClick={() => jump(i)} aria-current={step === i ? 'step' : undefined}>{label(e.type)} · #{e.node_id} · {fmt(e.parent_count ?? e.count)} candidates</button></li>)}</ol>
      </details>
    </> : <div className="empty-stage"><ListTree size={29}/><h3>{mode ? 'No tree traversal' : 'Explore a search path'}</h3><p>{noTrace}</p><a href="#how-it-works">View the teaching example <ArrowRight size={14}/></a></div>}
    {trace?.trace_truncated && <p className="trace-notice">Partial trace. Replay shows the first {events.length} recorded events. Metrics cover the whole search.</p>}
  </section>;
}

export { HowItWorks } from './PracticeGuide';
