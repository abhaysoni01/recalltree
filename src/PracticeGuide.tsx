import { useState } from 'react';
import { ArrowRight, BookOpen, FileText, RotateCcw } from 'lucide-react';

const notes = [
  {group:'PDFs', text:'Use smaller sections when searching a long PDF.'},
  {group:'PDFs', text:'A scanned page was missing. Run OCR, then add it to the PDF search.'},
  {group:'Spreadsheets', text:'Freeze the first row so column names stay visible.'},
  {group:'Spreadsheets', text:'Use a filter to find duplicate entries.'}
];
const stages = [
  {title:'A tip you want to find again', text:'Imagine you saved four notes. Two are about PDFs and two are about spreadsheets. Let’s look for the missing-page tip.'},
  {title:'Start with all four notes', text:'Here are the notes in your collection. Grouping related notes helps the app decide where to look first.'},
  {title:'Check the PDF pile first', text:'Your question mentions a PDF page, so the app checks the two PDF notes first. The spreadsheet pile can wait.'},
  {title:'Read the two PDF notes', text:'The note about OCR explains what to do with the missing page. Open the result to read its full conversation.'}
];

export function HowItWorks() {
  const [step,setStep]=useState(0);
  return <section className="content guide-page">
    <header className="page-heading"><span className="overline"><BookOpen size={15}/> A quick practice</span><h1>Find a note together</h1><p>Where was the tip about a missing PDF page?</p></header>
    <section className="practice panel" aria-label="Practice search">
      <div className="practice-progress" aria-label={'Step '+(step+1)+' of 4'}>{stages.map((s,i)=><span key={s.title} className={i<=step?'done':''}/>)}</div>
      <div aria-live="polite"><h2>{stages[step].title}</h2><p>{stages[step].text}</p></div>
      {step===0?<div className="practice-intro"><FileText size={34}/><strong>Four notes. One useful tip.</strong><span>Click Next to look through them.</span></div>
      :<div className="note-piles">{['PDFs','Spreadsheets'].filter(group=>step<3||group==='PDFs').map(group=><section key={group} className={'note-pile '+(step>=2&&group==='PDFs'?'checking':'')+(step===2&&group==='Spreadsheets'?' waiting':'')}><h3>{group}{step>=2&&<small>{group==='PDFs'?'Checking first':'Waiting'}</small>}</h3>{notes.filter(note=>note.group===group).map((note,i)=><article key={note.text} className={'practice-note '+(step===3&&i===1?'useful':'')}><FileText size={17}/><p>{note.text}</p>{step===3&&i===1&&<strong>Useful tip found</strong>}</article>)}</section>)}</div>}
      <div className="practice-controls"><button onClick={()=>setStep(0)}><RotateCcw size={15}/>Reset</button><span>{step+1} / 4</span>{step<3?<button className="control-primary" onClick={()=>setStep(s=>s+1)}>Next<ArrowRight size={15}/></button>:<a href="#search">Try a real search<ArrowRight size={15}/></a>}</div>
    </section>
    <section className="guide-section"><h2>Pick a way to search</h2><div className="guide-modes"><article><h3>Keywords</h3><p>“I remember the word OCR.” Use Keywords for a word you remember or an error code.</p></article><article><h3>Semantic Tree</h3><p>“What was that missing-page tip?” Use Semantic Tree when you remember the idea.</p></article><article><h3>Hybrid</h3><p>“A missing page in my PDF.” Use Hybrid when you want both words and ideas to help.</p></article></div></section>
    <details className="technical-details panel"><summary>Technical details</summary><p>The app uses an embedding to represent each message. At a split, a threshold separates two branches. It scores messages in a leaf and can revisit a queued branch that might improve the results.</p><p>A leaf budget limits how many groups it checks. A smaller budget can finish sooner and miss relevant messages. Live searches show the actual recorded tree and candidate counts.</p></details>
    <a className="back-link" href="#search">Try a real search<ArrowRight size={15}/></a>
  </section>;
}
