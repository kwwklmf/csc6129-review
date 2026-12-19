'use strict'
;(() => {
  const $ = q => document.querySelector(q)
  const reader = $('.reader')
  const forced = document.documentElement.classList.contains('forced')
  const download = $('a.download')
  if(download && location.protocol==='file:'){
    download.className='secondary mode'
    download.removeAttribute('download')
  }
  function keepMode(a){
    const path=a.getAttribute('href')
    if(a.classList.contains('mode')){
      const file=location.pathname.split('/').pop()||'index.html'
      a.href=file+(forced?'':'?view=compact')+location.hash
      a.textContent=forced?'自动排版':'手表模式'
    }else if(forced && /^[\w-]+\.html(#|$)/.test(path)){
      a.setAttribute('href',path.replace('.html','.html?view=compact'))
    }
  }
  document.querySelectorAll('a').forEach(keepMode)
  addEventListener('hashchange',()=>document.querySelectorAll('.mode').forEach(keepMode))
  document.querySelectorAll('[data-action]').forEach(btn=>btn.addEventListener('click',()=>{
    const open=btn.dataset.action==='open'
    reader.querySelectorAll('details').forEach(d=>{d.open=open})
    refresh()
  }))

  // Load the same local index over HTTPS or file:// only after the first search.
  const input=$('#query'),clear=$('#clear'),panel=$('#results'),matches=$('#matches')
  let loading=false
  function load(){
    if(loading || window.CSC6129) return
    loading=true
    const s=document.createElement('script')
    s.src='search.js'
    s.onload=()=>{loading=false;search()}
    s.onerror=()=>{loading=false;$('#hits').textContent='索引加载失败，请确认 search.js 与页面在同一目录。'}
    document.head.append(s)
  }
  const norm=s=>s.normalize('NFKC').toLowerCase().replace(/[-‐‑–—\s_.()]/g,'')
  function search(){
    const term=input.value.trim()
    clear.hidden=panel.hidden=!term
    matches.textContent=''
    if(!term) return
    if(!window.CSC6129){$('#hits').textContent='加载中…';load();return}
    const q=norm(term)
    const id=/^(?:id|编号|考纲)?0?(\d{1,2})$/.exec(q)
    const week=/^(?:w|week|l|lecture|第)0?(\d{1,2})(?:周|讲)?$/.exec(q)
    const problem=/^[aqst]\d+[a-d]?$/.test(q)
    const tokens=term.split(/\s+/).map(norm).filter(Boolean)
    const results=[]
    for(const row of window.CSC6129){
      let score=0
      if(id){if(row.ids.includes(Number(id[1])))score=row.number?2:3}
      else if(week){if(row.weeks.includes(week[1]))score=row.number?2:3}
      else if(problem){if(norm(row.number).startsWith(q))score=norm(row.number)===q?5:4}
      else{
        const title=norm(row.title)
        row.normalized??=norm(row.title+' '+row.meta+' '+row.content)
        if(q && title.includes(q))score=4
        else if(tokens.length && tokens.every(t=>row.normalized.includes(t)))score=row.number?1:2
      }
      if(score)results.push({row,score})
    }
    results.sort((a,b)=>b.score-a.score)
    $('#hits').textContent=results.length?'找到 '+results.length+' 条结果':'没有匹配项。可试试 PPO、ID 21 或 Q1(c)。'
    const frag=document.createDocumentFragment()
    for(const {row} of results){
      const a=document.createElement('a'),small=document.createElement('small')
      a.href=row.url
      a.textContent=row.title
      small.textContent=row.meta
      a.append(small)
      keepMode(a)
      frag.append(a)
    }
    matches.append(frag)
  }
  input.addEventListener('focus',load)
  input.addEventListener('input',search)
  clear.addEventListener('click',()=>{input.value='';search();input.focus()})
  input.addEventListener('keydown',e=>{
    if(e.isComposing)return
    if(e.key==='Enter' && matches.firstChild)matches.firstChild.click()
    if(e.key==='Escape')clear.click()
  })
  matches.addEventListener('click',e=>{
    if(e.target.closest('a') && !e.metaKey && !e.ctrlKey){input.value='';search()}
  })
  addEventListener('pageshow',()=>{if(input.value)search()})

  // Keep the intact MathML for accessibility. Only a long row needs a
  // visible copy split at operators. Fractions, roots and scripts stay atomic.
  const ns='http://www.w3.org/1998/Math/MathML'
  const equations=Array.from(reader.querySelectorAll('.eq'))
  const wide=new Map()
  function units(row){
    const parts=[]
    function walk(node){
      if(node.localName==='mrow' && !node.attributes.length){
        Array.from(node.children).forEach(walk)
      }else parts.push(node)
    }
    Array.from(row.children).forEach(walk)
    return parts
  }
  function split(row,level){
    const groups=[]
    let list=[],depth=0
    function flush(){if(list.length)groups.push(list);list=[]}
    for(const node of units(row)){
      const op=node.localName==='mo'?node.textContent:''
      const gap=node.localName==='mspace' && parseFloat(node.getAttribute('width'))>.35
      const prior=list[list.length-1]
      const boundary=/^(=|≔|≤|≥|<|>|≠|≈|⇔|⇒|⟹|→|←|∈|∝|≡|∼|↦|⊥|∧|∨|≃)$/.test(op)
      const basic=/^(\+|−|±|×|·|∣)$/.test(op)
      const inside=depth<=level
      if(gap){flush();continue}
      if(inside && (boundary || (basic && prior && prior.localName!=='mo')) && list.length)flush()
      if(level>1 && list.length>=4 && !/^[,;.\])}]$/.test(op))flush()
      list.push(node)
      if(/^[([{]$/.test(op))depth++
      if(/^[)\]}]$/.test(op))depth=Math.max(0,depth-1)
      if(inside && (op===',' || op===';'))flush()
    }
    flush()
    return groups
  }
  function makePieces(entry,level){
    const {el,math,source}=entry
    const copy=document.createElement('span')
    copy.className='breaks'
    copy.setAttribute('aria-hidden','true')
    for(const group of split(math,level)){
      const m=document.createElementNS(ns,'math')
      if(math.hasAttribute('displaystyle'))m.setAttribute('displaystyle','true')
      const row=document.createElementNS(ns,'mrow')
      row.append(...group.map(n=>n.cloneNode(true)))
      m.append(row)
      if(copy.childNodes.length)copy.append(document.createElement('wbr'))
      copy.append(m)
    }
    el.classList.add('wrapped')
    el.replaceChildren(source,copy)
    entry.pieces=copy.children
  }
  function reflow(){
    for(const [el,{math}] of wide){el.replaceChildren(math);el.classList.remove('wrapped')}
    wide.clear()
    const parents=new Map()
    for(const el of equations){
      if(el.closest('details:not([open])'))continue
      const math=el.firstElementChild
      const width=Math.max(math.scrollWidth,math.getBoundingClientRect().width)
      if(!width)continue
      const p=el.closest('p,li,td,th,h4,blockquote')||reader
      if(!parents.has(p)){
        const style=getComputedStyle(p)
        parents.set(p,p.clientWidth-parseFloat(style.paddingLeft)-parseFloat(style.paddingRight)-2)
      }
      const room=parents.get(p)
      if(width<=room || room<=0)continue
      wide.set(el,{el,math,room,source:document.createElement('span')})
    }
    for(const item of wide.values()){
      item.source.className='source'
      item.source.append(item.math)
      makePieces(item,0)
    }
    for(let level=1;level<=2;level++){
      const redo=[]
      for(const item of wide.values()){
        if(Array.from(item.pieces).some(m=>m.getBoundingClientRect().width>item.room-5))redo.push(item)
      }
      if(!redo.length)break
      for(const item of redo)makePieces(item,level)
    }
    const adjust=[]
    for(const {room,pieces} of wide.values()){
      for(const m of pieces){
        const width=Math.max(m.scrollWidth,m.getBoundingClientRect().width)
        if(width>room-5)adjust.push([m,Math.min(1,(room-6)/width)])
      }
    }
    for(const [m,factor] of adjust)m.style.fontSize=(factor*100)+'%'
  }
  let frame=0,prevWidth=0
  function refresh(){
    if(frame || !equations.length)return
    frame=requestAnimationFrame(()=>{
      frame=0
      prevWidth=reader.clientWidth
      reflow()
    })
  }
  if(equations.length){
    const resize=()=>{if(reader.clientWidth!==prevWidth)refresh()}
    addEventListener('resize',resize)
    if(window.ResizeObserver)new ResizeObserver(resize).observe(reader)
    reader.addEventListener('toggle',refresh,true)
    reflow()
    prevWidth=reader.clientWidth
    const ready=()=>{
      refresh()
      const hash=location.hash.slice(1)
      if(hash)requestAnimationFrame(()=>document.getElementById(hash)?.scrollIntoView())
    }
    if(document.fonts)document.fonts.ready.then(ready)
    else ready()
  }
})()
