import { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, ArrowRight, ArrowUpRight, BookOpen, Check, ChevronRight, CircleAlert, Clock3, Database, FileText, Folder, GitFork, HardDrive, Layers3, LoaderCircle, LockKeyhole, MessageSquareText, Search, SlidersHorizontal, SquareTerminal, X, History, Upload } from 'lucide-react';
import { SearchTree, HowItWorks } from './TreeWorkspace';
import type { Trace } from './TreeWorkspace';
import { api, ConversationDrawer, Reports } from './panels';
import type { Message, Report } from './panels';
import { FailureNotice, RequestFailure } from './requestErrors';
import { DatasetExamples, FirstTimeGuide } from './GettingStarted';
import './workspace.css';
import './tree-workspace.css';

type Status={dataset:string;messages:number;vectors:number;encoder:string;index_version?:string;encoder_warning?:string;private_session?:boolean;session_state?:string;cleanup_pending?:boolean;session_timeout_seconds?:number;expires_at?:number};
type ResponseData={mode:string;query:string;effective_query:string;result_count:number;latency_ms:number;limited:boolean;results:Message[];
  trace:{tree?:Trace;exact?:{matches:number}};decision?:{fallback:boolean;reason?:string;mode?:string;latency_ms:number}};
const modes=['Semantic Tree','Exact Semantic','Exact Keywords','Ranked Keywords','Hybrid'];
const links=[{id:'search',name:'Search workspace',icon:Search},{id:'benchmarks',name:'Benchmarks',icon:Activity},{id:'how-it-works',name:'How it works',icon:BookOpen}];
const examples=['How did I improve my PDF chatbot’s retrieval?','ERR_CERT_DATE_INVALID','Why does a Python generator use less memory?'];
function pageFromHash(){return links.find(l=>'#'+l.id===location.hash)?.id??'search';}
type Notice={type:'loading'|'success'|'error';text:string;error?:unknown};
type SearchAction={query:string;mode:string;google:boolean;budget:number};
const modeHints: Record<string,string> = {
  'Semantic Tree':'Explore related ideas. Increase the leaf budget to check more candidates.',
  'Exact Semantic':'Compare every vector in the index for the complete semantic ranking.',
  'Exact Keywords':'Find messages containing every normalized query term.',
  'Ranked Keywords':'Rank messages by their matching words and phrases.',
  'Hybrid':'Combine keyword matches with semantic tree results.',
  'Auto':'Let Google suggest a mode before local retrieval.'
};

function App(){
  const [page,setPage]=useState(pageFromHash), [status,setStatus]=useState<Status>(), [statusError,setStatusError]=useState<unknown>();
  const [reports,setReports]=useState<Report[]>([]), [reportError,setReportError]=useState<unknown>();
  const [query,setQuery]=useState(''), [mode,setMode]=useState('Semantic Tree'), [budget,setBudget]=useState(8), [assist,setAssist]=useState(false);
  const [response,setResponse]=useState<ResponseData>(), [sequence,setSequence]=useState(0), [loading,setLoading]=useState(false), [error,setError]=useState<unknown>();
  const [ending,setEnding]=useState(false);
  const [endError,setEndError]=useState<unknown>();
  const [sessionMessage,setSessionMessage]=useState('');
  const identity=useRef<string>();
  const [guideOpen,setGuideOpen]=useState(true);
  const lastAction=useRef<SearchAction>();
  const importRetry=useRef<File>();
  const [recent,setRecent]=useState<string[]>([]);
  const [visibleResults,setVisibleResults]=useState(5);
  const [match,setMatch]=useState<Message>(), [notice,setNotice]=useState<Notice>();
  const searchRequest=useRef<AbortController>(), input=useRef<HTMLInputElement>(null), upload=useRef<HTMLInputElement>(null);
  const refreshStatus=useCallback(async()=>{try{setStatus(await api<Status>('/api/status'));setStatusError(undefined);}catch(e){setStatusError(e);}},[]);
  useEffect(()=>{refreshStatus();},[refreshStatus]);
  const clearWorkspace=useCallback(()=>{
    searchRequest.current?.abort();
    setQuery('');setResponse(undefined);setSequence(n=>n+1);setRecent([]);setMatch(undefined);
    setLoading(false);setError(undefined);setEndError(undefined);setAssist(false);setMode(m=>m==='Auto'?'Hybrid':m);
    lastAction.current=undefined;importRetry.current=undefined;setNotice(undefined);
    if(upload.current)upload.current.value='';
  },[]);
  useEffect(()=>{
    if(!status)return;
    const next=status.index_version+'|'+Boolean(status.private_session)+'|'+status.session_state;
    if(identity.current&&identity.current!==next)clearWorkspace();
    identity.current=next;
    if(status.private_session||status.cleanup_pending)setAssist(false);
    if(status.session_state==='expired')setSessionMessage('Your temporary session expired. The public collection is active again.');
  },[status,clearWorkspace]);
  useEffect(()=>{
    const onVisible=()=>{if(document.visibilityState==='visible')void refreshStatus();};
    window.addEventListener('focus',onVisible);document.addEventListener('visibilitychange',onVisible);
    const timer=status?.expires_at?window.setTimeout(()=>void refreshStatus(),Math.max(1000,status.expires_at*1000-Date.now()+200)):undefined;
    return()=>{window.removeEventListener('focus',onVisible);document.removeEventListener('visibilitychange',onVisible);if(timer)clearTimeout(timer);};
  },[status,refreshStatus]);
  async function endSession(){
    searchRequest.current?.abort();setMatch(undefined);setEnding(true);setEndError(undefined);
    try{
      const result=await api<{deleted:boolean;cleanup_pending:boolean}>('/api/session/end',{method:'POST'});
      if(result.deleted){clearWorkspace();setSessionMessage('The uploaded chats and their search index were deleted.');}
      else{clearWorkspace();setSessionMessage('Deletion is pending. Some files remain on the server. Automatic cleanup will retry; you can retry End session.');}
      await refreshStatus();
    }catch(e){setEndError(e);setSessionMessage('Session deletion could not be confirmed. Use End session to retry.');}
    finally{setEnding(false);}
  }

  const refreshReports=useCallback(()=>{api<Report[]>('/api/reports').then(r=>{setReports(r);setReportError(undefined);}).catch(setReportError);},[]);
  useEffect(()=>{refreshReports();},[page,refreshReports]);
  useEffect(()=>{
    function route(){setPage(pageFromHash());setMatch(undefined);window.scrollTo(0,0);}
    function shortcut(e:KeyboardEvent){if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'&&input.current&&!document.querySelector('dialog[open]')){e.preventDefault();input.current.focus();input.current.select();}}
    window.addEventListener('hashchange',route);window.addEventListener('keydown',shortcut);
    return ()=>{window.removeEventListener('hashchange',route);window.removeEventListener('keydown',shortcut);searchRequest.current?.abort();};
  },[]);
  async function search(text:string,selectedMode=mode,google=assist,leafBudget=budget){
    if(status?.private_session||status?.cleanup_pending){google=false;if(selectedMode==='Auto')selectedMode='Hybrid';}
    searchRequest.current?.abort();
    setResponse(undefined);setSequence(n=>n+1);setMatch(undefined);
    setQuery(text);setMode(selectedMode);setAssist(google);
    lastAction.current={query:text,mode:selectedMode,google,budget:leafBudget};
    if(!text.trim()){setLoading(false);setError(new RequestFailure('invalid'));input.current?.focus();return;}
    setGuideOpen(false);
    const controller=new AbortController();searchRequest.current=controller;
    setLoading(true);setError(undefined);
    try{
      const result=await api<ResponseData>('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},signal:controller.signal,
        body:JSON.stringify({query:text.trim(),mode:selectedMode,leaf_budget:leafBudget,k:10,google_assist:google})});
      if(!controller.signal.aborted){setResponse(result);setVisibleResults(5);setSequence(n=>n+1);setRecent(items=>[text.trim(),...items.filter(item=>item!==text.trim())].slice(0,5));}
    }catch(e){if(!controller.signal.aborted)setError(e);}
    finally{if(!controller.signal.aborted)setLoading(false);}
  }
  async function importFile(file?:File){
    if(!file)return;
    setAssist(false);setSessionMessage('');
    importRetry.current=file;
    setNotice({type:'loading',text:'Indexing your export…'});
    try{
      const body=new FormData();body.append('file',file);
      const result=await api<{imported:number}>('/api/import/chatgpt',{method:'POST',body});
      searchRequest.current?.abort();setResponse(undefined);setMatch(undefined);setLoading(false);setError(undefined);
      await refreshStatus();setNotice({type:'success',text:result.imported.toLocaleString()+' messages imported into a temporary session'});importRetry.current=undefined;
    }catch(e){setNotice({type:'error',text:'Import failed',error:e});if(e instanceof RequestFailure&&e.status===409)await refreshStatus();}
    finally{if(upload.current)upload.current.value='';}
  }
  const privateSession=Boolean(status?.private_session||status?.cleanup_pending);
  const timeout=status?.session_timeout_seconds;
  const timeoutLabel=timeout==null?'':timeout>=60?(timeout/60).toLocaleString()+' minutes':timeout.toLocaleString()+' seconds';
  const tree=response?.trace.tree, exactTotal=response?.mode==='Exact Keywords'?response.trace.exact?.matches:undefined;
  const treeMode=['Hybrid','Semantic Tree','Auto'].includes(mode);
  return <div className="shell">
    <aside className="sidebar"><a href="#search" className="brand"><span className="brand-mark"><GitFork size={24}/></span>RecallTree</a>
      <div className="side-label">Workspace</div><nav className="primary-nav" aria-label="Main navigation">{links.map(({id,name,icon:Icon})=><a key={id} href={'#'+id} aria-current={page===id?'page':undefined}><Icon size={17}/><span>{name}</span>{id==='benchmarks'&&<small>{reports.length}</small>}</a>)}</nav>
      <div className="source-block"><div className="side-label">Active index</div><div className="dataset-name"><Database size={16}/><b>{status?.dataset??'Loading index…'}</b></div><p>{status?status.messages.toLocaleString()+' messages':'Connecting…'}</p>
      </div><button className="import-button" disabled={notice?.type==='loading'||ending||timeout==null||status?.cleanup_pending} onClick={()=>upload.current?.click()} aria-label="Import chat export"><Upload size={16}/><span>Import chat export</span></button><input hidden type="file" ref={upload} accept=".json,application/json" onChange={e=>importFile(e.target.files?.[0])}/>
      <p className="upload-privacy">{timeout==null?'Loading upload session policy...':`Private session upload. Your file stays separate from the main dataset and is searched on this server. Use End session to delete the uploaded chats and their search index. If you leave without ending the session, they?re automatically deleted after ${timeoutLabel} of inactivity.`}</p>
      {(privateSession||status?.session_state==='cleanup_pending'||ending)&&<div className="session-controls"><strong>{status?.private_session?'Temporary upload ? '+status.messages.toLocaleString()+' messages':'Deletion pending'}</strong><p>End session deletes the imported chats and their search index from RecallTree.</p><button disabled={ending||notice?.type==='loading'} onClick={endSession}>{ending?'Deleting...':'End session'}</button></div>}
      {notice?.type==='error'?<FailureNotice error={notice.error} retry={()=>importFile(importRetry.current)}/>:notice&&<p role="status" className={'import-state '+notice.type}>{notice.text}</p>}
      <div className="side-bottom"><HardDrive size={17}/><div><strong>Local workspace</strong><small>On this device</small></div></div>
    </aside><main><header className="topbar"><div><Folder size={15}/><span>Workspace</span><ChevronRight size={13}/><strong>{links.find(l=>l.id===page)?.name}</strong></div><span className="index-pill"><i/>{statusError?'Connection issue':status?'Index online':'Connecting'}</span></header>
    {page==='how-it-works'?<HowItWorks/>:page==='benchmarks'?<Reports reports={reports} error={reportError} retry={refreshReports}/>:<div className="content">
      <header className="page-heading search-heading"><div><h1>Search workspace</h1><p>Explore your conversation history and follow each search through the index.</p></div><button className="guide-link help-reopen" aria-expanded={guideOpen} onClick={()=>setGuideOpen(x=>!x)}><BookOpen size={15}/> First time here?</button></header>
      <div className={guideOpen?'query-layout with-guide':'query-layout'}><section className="query-panel panel" aria-label="Search controls"><form onSubmit={e=>{e.preventDefault();search(query);}}>
        <label htmlFor="query" className="overline">Search query</label>
        <div className="query-row"><div className="query-field"><Search size={19}/><input aria-label="Search query" autoComplete="off" id="query" ref={input} value={query} placeholder="Search a topic, phrase, or error code…" onChange={e=>setQuery(e.target.value)}/>{query&&<button type="button" className="clear-query" aria-label="Clear query" onClick={()=>{setQuery('');input.current?.focus();}}><X size={15}/></button>}<kbd>Ctrl K</kbd></div>
        <button className="search-button" disabled={loading}>{loading?<LoaderCircle className="spin" size={16}/>:<ArrowRight size={16}/>}<span>Search</span></button></div>
        <div className="filters"><label><SlidersHorizontal size={14}/> Mode <select value={mode} onChange={e=>setMode(e.target.value)}>{assist&&<option value="Auto">Auto (Google)</option>}{modes.map(m=><option key={m}>{m}</option>)}</select></label>
        <label><Layers3 size={14}/> Budget <select value={budget} disabled={!treeMode} onChange={e=>setBudget(Number(e.target.value))}>{[1,4,8,16,0].map(x=><option key={x} value={x}>{x===0?'Unbounded':x+(x===1?' leaf':' leaves')}</option>)}</select></label>
        <label className="assist"><input type="checkbox" checked={assist} disabled={privateSession||notice?.type==='loading'} onChange={e=>{setAssist(e.target.checked);if(!e.target.checked&&mode==='Auto')setMode('Hybrid');}}/><span className="switch"/>Google assist</label></div></form>
        {privateSession&&<p className="assist-note">Google assist is disabled for temporary uploads so private search queries stay on this server.</p>}
        <p className="mode-help">{modeHints[mode]}</p>{assist&&<p className="assist-note">Google receives your entered query to suggest a search. Conversations stay local.</p>}</section>{guideOpen&&<FirstTimeGuide close={()=>setGuideOpen(false)}/>}</div>
      <p className="collection-caption"><Database size={13}/> Searching <strong>{status?.dataset??'your collection'}</strong>{status?' / '+status.messages.toLocaleString()+' messages':''}</p>
      {sessionMessage&&<p role="status" className="session-message">{sessionMessage}</p>}
      <DatasetExamples dataset={status?.dataset} version={status?.index_version} search={(q,m)=>search(q,m,false)}/>
      {recent.length>0&&<div className="recent-searches"><History size={14}/><span>Recent</span>{recent.map(q=><button key={q} onClick={()=>{setQuery(q);search(q);}}>{q}</button>)}</div>}
      {!!endError&&<FailureNotice error={endError} retry={endSession}/>}
      {!!error&&<FailureNotice error={error} retry={()=>{const action=lastAction.current;if(error instanceof RequestFailure&&error.kind==='invalid')search(query,mode,assist);else if(action)search(action.query,action.mode,action.google,action.budget);}}/>}
      {!!statusError&&<FailureNotice error={statusError} retry={refreshStatus}/>}
      {status?.encoder_warning&&<p className="error-note" role="alert">The configured encoder is unavailable. Check the backend configuration.</p>}
      {response&&query.trim()!==response.query&&<p className="draft-note">Query edited. Press Enter to update the results.</p>}
      <div className="work-area"><section className="results-list" aria-label="Search results" aria-busy={loading}><header className="results-heading"><div className="section-icon"><MessageSquareText size={18}/></div><div><h2>Search results</h2><p>{loading?'Searching the local index…':response?'Top '+response.result_count+' results'+(exactTotal!=null?' of '+exactTotal.toLocaleString()+' matches':''):'Enter a query to search this index.'}</p></div>
        {response&&<span className="timing"><Clock3 size={13}/>{response.latency_ms.toFixed(2)} ms</span>}</header>
        {response&&<div className="result-context"><span className="mode-tag">{response.mode}</span><span title={response.query}>“{response.query}”</span></div>}
        {response?.decision&&<p className="assist-note">{response.decision.fallback?'Local fallback · '+response.decision.reason:'Suggested '+response.decision.mode} · {response.decision.latency_ms} ms{response.query!==response.effective_query&&' · '+response.effective_query}</p>}
        {loading&&<div className="search-loading" role="status"><LoaderCircle className="spin" size={16}/> Searching your local index...</div>}
        {!response&&!loading&&!error&&<div className="welcome-state"><span className="welcome-icon"><Search size={25}/></span><h3>Find something worth remembering.</h3><p>Ask a question, enter a phrase, or try an example above.</p><div><Database size={14}/>{status?status.messages.toLocaleString()+' messages ready to search':'Connecting to your index...'}</div></div>}
        {response?.results.slice(0,visibleResults).map((r,i)=><article key={r.id} className="result-card"><div className="card-meta"><span className="rank">#{i+1}</span><span className="role">{r.role}</span><time>{dateLabel(r.ts)}</time></div><MessagePreview text={r.text} query={response.effective_query}/><footer><span title={r.conversation_id}><FileText size={13}/>{r.conversation_id}</span><button onClick={()=>setMatch(r)}>Open conversation <ArrowUpRight size={13}/></button></footer></article>)}
        {response&&response.results.length>visibleResults&&<button className="show-more" onClick={()=>setVisibleResults(response.results.length)}>Show all {response.results.length} results <ArrowRight size={14}/></button>}
        {response&&!response.result_count&&<div className="empty-results"><Search/> <h3>No matching messages</h3><p>Try fewer terms or choose another search mode.</p></div>}
      </section><SearchTree key={sequence} trace={tree} latency={response?.latency_ms} mode={response?.mode}/></div>
      <footer className="workspace-footer"><span><LockKeyhole size={13}/> Local retrieval · {status?.encoder??'Connecting'}</span><a href="#benchmarks">View benchmark reports <ArrowUpRight size={13}/></a></footer>
    </div>}</main>{match&&<ConversationDrawer match={match} close={()=>setMatch(undefined)}/>}</div>;
}
function MessagePreview({text,query}:{text:string;query:string}){
  const terms=[...new Set(query.toLowerCase().match(/[\p{L}\p{N}_-]{3,}/gu)??[])].filter(t=>!['the','how','did','does','why','can','was','and','for','with','what'].includes(t));
  const first=terms.map(t=>text.toLowerCase().indexOf(t)).filter(n=>n>=0).sort((a,b)=>a-b)[0]??0;
  const start=Math.max(0,first-70),excerpt=text.slice(start,start+480);
  const parts=excerpt.split(/([\p{L}\p{N}_-]+)/u);
  return <p className="result-text">{start>0?'? ':''}{parts.map((part,i)=>terms.includes(part.toLowerCase())?<mark key={i}>{part}</mark>:part)}{start+480<text.length?' ?':''}</p>;
}
function dateLabel(ts:string){
  if(!ts)return '';
  const date=new Date(/^\d+(\.\d+)?$/.test(ts)?Number(ts)*1000:ts);
  return Number.isNaN(date.valueOf())?'':date.toLocaleDateString(undefined,{month:'short',day:'numeric',year:'numeric'});
}
createRoot(document.getElementById('root')!).render(<App/>);
