import { useEffect, useRef, useState } from 'react';
import type { CSSProperties } from 'react';
import { ArrowUpRight, Check, LoaderCircle, MessagesSquare, X } from 'lucide-react';
import { FailureNotice, RequestFailure } from './requestErrors';

export type Message = {id:string; conversation_id:string; role:string; text:string; ts:string; parent_id?:string; order_depth?:number};
type Conversation = {messages:Message[]; message_count:number; highlight_message_id?:string};
export async function api<T>(url:string,init?:RequestInit): Promise<T> {
  let res: Response;
  try { res = await fetch(url,init); }
  catch (error) {
    if (init?.signal?.aborted) throw error;
    throw new RequestFailure('connection');
  }
  if (!res.ok) {
    throw new RequestFailure(res.status === 403 ? 'private' : res.status === 404 ? 'missing' : [400,413,415,422].includes(res.status) ? 'invalid' : [502,503,504].includes(res.status) ? 'connection' : 'server', res.status);
  }
  try { return await res.json(); }
  catch { throw new RequestFailure('server', res.status); }
}

export function ConversationDrawer({match, close}:{match:Message;close:()=>void}) {
  const dialog = useRef<HTMLDialogElement>(null), highlighted = useRef<HTMLElement>(null);
  const [data,setData] = useState<Conversation>(), [error,setError] = useState<unknown>(), [attempt,retry] = useState(0);
  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  },[]);
  useEffect(() => {
    const controller = new AbortController();
    setError(undefined); setData(undefined);
    api<Conversation>('/api/conversations/' + encodeURIComponent(match.conversation_id) + '?highlight=' + encodeURIComponent(match.id), {signal:controller.signal})
      .then(result => {if (!controller.signal.aborted) setData(result);}).catch(e => {if (!controller.signal.aborted) setError(e);});
    return () => controller.abort();
  },[match,attempt]);
  useEffect(() => {if (data) highlighted.current?.scrollIntoView({block:'center'});},[data]);
  return <dialog ref={dialog} className="drawer-dialog" aria-labelledby="thread-title" onCancel={close} onClick={e=>{if(e.target===dialog.current)close();}}>
    <section className="conversation-drawer"><header><div><span className="overline"><MessagesSquare size={14}/> Conversation</span><h2 id="thread-title">{match.conversation_id}</h2></div><button className="icon-button" aria-label="Close conversation" onClick={close}><X size={18}/></button></header>
      {error ? <div className="drawer-state"><FailureNotice error={error} retry={()=>retry(n=>n+1)}/></div>
      : !data ? <div role="status" className="drawer-state"><LoaderCircle className="spin"/>Loading conversation…</div>
      : <><div className="drawer-summary"><Check size={15}/> {data.message_count} messages{data.highlight_message_id && ' · Match highlighted'}</div>
      <div className="conversation-messages">{data.messages.map(m=><article key={m.id} ref={m.id===match.id?highlighted:undefined} className={'conversation-message '+(m.id===match.id?'highlight':'')} style={{'--depth':Math.min(m.order_depth??0,6)} as CSSProperties}>
        <div className="message-meta"><b>{m.role}</b><small>{m.id===match.id?'Matching message':m.ts?.slice(0,10)}</small></div><p>{m.text}</p>{m.parent_id&&<small>Reply to {m.parent_id}</small>}
      </article>)}</div></>}
    </section></dialog>;
}

type Measurement = {method?:string; leaf_budget?:number|string|null; p50_retrieval_ms:number; p95_retrieval_ms:number;recall_at_10:number;mean_vectors_scored:number};
export type Report = {dataset:string; kind:string; messages:number; vectors:number; encoder?:string; revision?:string; created_at?:string; retrieval?:Measurement[]; summary?:Measurement[]};
export function Reports({reports,error,retry}:{reports:Report[];error:unknown;retry:()=>void}) {
  return <div className="content reports"><header className="page-heading"><h1>Benchmark reports</h1><p>Saved measurements of retrieval speed and recall on this machine.</p></header>{!!error&&<FailureNotice error={error} retry={retry}/>}
    {['real','synthetic'].map(kind=>{
      const group=reports.filter(r=>kind==='real'?r.kind==='real':r.kind!=='real');
      return <section className="report-group" key={kind}><h2>{kind==='real'?'Real-data runs':'Synthetic runs'} <span>{group.length}</span></h2>
        {!group.length && <p>No saved runs in this group.</p>}{group.map((r,i)=><article className="report-card panel" key={r.created_at??i}><h3>{r.dataset}</h3><p>{r.messages.toLocaleString()} messages · {r.vectors.toLocaleString()} vectors · {r.encoder??'Encoder unrecorded'}</p>
          <div className="table-scroll" tabIndex={0}><table><thead><tr>{['Method / budget','p50','p95','Recall@10','Vectors scored'].map(h=><th key={h}>{h}</th>)}</tr></thead>
          <tbody>{(r.retrieval??r.summary??[]).map((m,j)=><tr key={j}><td>{m.method??'Semantic Tree'}{m.leaf_budget!=null?' · '+(m.leaf_budget||'unbounded'):''}</td><td>{m.p50_retrieval_ms.toFixed(2)} ms</td><td>{m.p95_retrieval_ms.toFixed(2)} ms</td><td>{(100*m.recall_at_10).toFixed(1)}%</td><td>{m.mean_vectors_scored.toLocaleString()}</td></tr>)}</tbody></table></div>
        </article>)}</section>;
    })}<a className="back-link" href="#search">Back to search <ArrowUpRight size={14}/></a></div>;
}
