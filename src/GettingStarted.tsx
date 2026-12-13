import { useEffect, useState } from 'react';
import { ArrowUpRight, X } from 'lucide-react';
import { api } from './panels';

export function FirstTimeGuide({close}: {close: () => void}) {
  return <aside className="first-time panel" aria-label="First time guide"><header><h2>First time here?</h2><button aria-label="Dismiss first time guide" onClick={close}><X size={15}/></button></header>
    <ol><li>Check which collection you’re searching.</li><li>Try an example or type a topic.</li><li>Open a result to read the conversation.</li><li>Press Play to see where the app looked.</li></ol>
  </aside>;
}

type Example = {query: string; mode: string; label: string; verify: string};
const synthetic: Example[] = [
  {query:'How did I improve my PDF chatbot’s retrieval?',mode:'Semantic Tree',label:'PDF retrieval',verify:'pdf'},
  {query:'ERR_CERT_DATE_INVALID',mode:'Exact Keywords',label:'Error code',verify:'ERR_CERT_DATE_INVALID'},
  {query:'Why does a Python generator use less memory?',mode:'Semantic Tree',label:'Python generators',verify:'python'}
];
const oasst: Example[] = [
  {query:'pdf',mode:'Semantic Tree',label:'PDFs',verify:'pdf'},
  {query:'python',mode:'Semantic Tree',label:'Python',verify:'python'}
];

export function DatasetExamples({dataset,version,search}: {dataset?:string;version?:string;search:(query:string,mode:string)=>void}) {
  const [verified,setVerified] = useState<Example[]>([]);
  const [state,setState] = useState('checking');
  useEffect(()=>{
    const controller=new AbortController();
    setVerified([]); setState('checking');
    const candidates=dataset==='Synthetic demo'?synthetic:dataset==='OpenAssistant/oasst1'?oasst:[];
    if (!candidates.length) {setState('personal');return ()=>controller.abort();}
    Promise.all(candidates.map(async example=>{
      const result=await api<{result_count:number}>('/api/search',{
        signal:controller.signal,method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({query:example.verify,mode:'Exact Keywords',k:1,google_assist:false})
      });
      return result.result_count>0?example:undefined;
    })).then(items=>{
      if (!controller.signal.aborted) {setVerified(items.filter((x):x is Example=>!!x));setState('ready');}
    }).catch(()=>{if(!controller.signal.aborted)setState('unavailable');});
    return ()=>controller.abort();
  },[dataset,version]);
  return <div className="examples" aria-label="Collection examples">
    {verified.length>0?<><span>Try a query</span>{verified.map(example=><button key={example.query} title={example.mode} onClick={()=>search(example.query,example.mode)}>{example.label}<ArrowUpRight size={12}/></button>)}</>
    :<span>{state==='checking'?'Checking collection examples…':state==='personal'?'Try a topic you remember discussing.':'Type a topic to search this collection.'}</span>}
  </div>;
}
