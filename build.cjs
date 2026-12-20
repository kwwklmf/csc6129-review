'use strict'
const fs = require('node:fs')
const assert = require('node:assert/strict')
const {marked} = require('marked')
const katex = require('katex')

process.chdir(__dirname)
fs.mkdirSync('docs', {recursive:true})
const read = f => fs.readFileSync('content/'+f+'.md','utf8').trim()
const write = (f,s) => fs.writeFileSync('docs/'+f, s.replace(/[ \t]+$/gm,'').trimEnd()+'\n')
const escape = s => s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const link = (href,s,cl='') => `<a href="${href}"${cl?' class="'+cl+'"':''}>${s}</a>`
const span = (cl,s) => `<span class="${cl}">${s}</span>`
const blocks = (s,tag='##') => s.split(new RegExp('^'+tag+' ','gm')).slice(1).map(x => {
  const [h,...lines] = x.trim().split('\n')
  return [h.trim().split(' | '),lines.join('\n').trim()]
})
const before = (s,tag) => s.split(new RegExp('^'+tag+' ','m'))[0].trim()
const num = s => s.split(',').map(Number)
const pad = s => String(s).padStart(2,'0')
const range = s => s.split(',').flatMap(pair=>{
  const [a,b=a]=pair.trim().split('–').map(Number)
  assert(a>0 && b>=a,pair)
  return Array.from({length:b-a+1},(_,i)=>a+i)
})
const pdf = s => s.replaceAll(',',', ')
const lectureTitles = ['有限 MDP 与动态规划','蒙特卡洛与时序差分','价值函数逼近与半梯度','策略梯度与 REINFORCE','Actor–Critic 与 PPO','语言生成与人类反馈','直接偏好优化 DPO','可验证奖励与 GRPO','同策略蒸馏']
const scope = read('scope').split('\n').filter(x=>/^\| \d/.test(x)).map(line=>{
  const [id,week,pages,en,zh,aim]=line.split('|').slice(1,-1).map(x=>x.trim())
  return {id:+id,week,pages,en,zh,aim,items:[],refs:[],file:'lecture-'+week.replace('–','-')+'.html'}
})
const group = id => {const g=scope.find(x=>x.id===+id); assert(g,'Unknown ID '+id); return g}
assert.deepEqual(scope.map(g=>g.id),[7,8,9,10,11,12,13,14,16,17,19,21,22,23,24,25,28,29,33])
const pageCount = scope.reduce((n,g)=>n+range(g.pages).length,0)
assert.equal(pageCount,228)
const lectures = [...new Set(scope.map(x=>x.week))].map((week,index)=>{
  const groups=scope.filter(x=>x.week===week)
  const file=groups[0].file
  const items=blocks(read(file.slice(0,-5))).map(([[id,pages,kind,en,zh],body])=>{
    const g=group(id)
    assert.equal(g.week,week)
    const sub=Object.fromEntries(blocks(body,'###').map(([[k],v])=>[k,v]))
    const item={id:+id,pages,kind,en,zh,body,anchor:'t'+id+'-'+(g.items.length+1),statement:before(body,'###'),
      explanation:sub['中文解释'],algo:sub['伪代码与代价'],proof:sub.Proof || sub.Derivation,open:!!sub.Derivation}
    assert(item.statement && item.proof && item.explanation && zh && en, en)
    if(kind==='Algorithm')assert(item.algo,en)
    g.items.push(item)
    return item
  })
  for(const g of groups){
    const covered = new Set(g.items.flatMap(i=>range(i.pages)))
    assert.deepEqual(covered,new Set(range(g.pages)),'Page coverage ID '+g.id)
  }
  return {groups,file,week,title:lectureTitles[index],items,no:week.split('–').map(pad).join('–')}
})
const allItems=lectures.flatMap(l=>l.items)
assert.equal(allItems.length,53)
const solutions = new Map(blocks(read('solutions')).map(([[name,ids,pages],body])=>{
  const [approach,solution,final]=body.split(/^### (?:Solution|Final)\n/m).map(s=>s.trim())
  assert(approach&&solution&&final,name)
  return [name,{ids:num(ids),pages,approach,solution,final}]
}))
const sample=read('sample-final')
function questions(isExam) {
  const doc=isExam?sample:read('assignments').replace(/^# Assignment .*$/gm,'')
  const file=isExam?'sample-final.html':'exercises.html'
  return blocks(doc).map(([[head,en,ids,zh],body],k)=>{
    const key=isExam?'Q'+(k+1):head
    const common=before(body,'###')
    const anchor=key.toLowerCase().replace('.','-')
    const parts=blocks(body,'###').map(([[label,refs],text],i)=>{
      const code=key+label.slice(0,3)
      const row={label,code,anchor:anchor+'-'+label[1]}
      if(isExam){
        const [question,short,detail]=text.split(/^#### (?:Short|Detail)\n/m).map(s=>s.trim())
        assert(question&&short&&detail,code)
        Object.assign(row,{question,short,detail,ids:num(refs),pages:String(k+2)})
      }else{
        assert(solutions.has(code),code)
        Object.assign(row,{question:text,...solutions.get(code)})
      }
      row.href=file+'#'+row.anchor
      for(const id of row.ids)group(id).refs.push(row)
      return row
    })
    return {head,anchor,key,en,zh,common,parts,ids:ids?num(ids):[],isExam,file}
  })
}
const problems=questions(false), exam=questions(true)
assert.deepEqual(problems.map(p=>p.parts.length),[4,4,4,4,4,4])
assert.equal(solutions.size,24)
assert.deepEqual(exam.map(p=>p.parts.length),[4,3,3])

let formulas=0
function math(src,block){
  const tex=src.trim()
  if(tex.includes('\\begin{aligned}'))return tex.replace('\\begin{aligned}','').replace('\\end{aligned}','')
    .split('\\\\').filter(x=>x.trim()).map(x=>math(x.replaceAll('&',''),true)).join('')
  const m=katex.renderToString(tex,{output:'mathml',displayMode:block,throwOnError:true,strict:'ignore',trust:false})
  let node=m.slice(m.indexOf('<math'),m.indexOf('</math>')+7)
    .replace(/<annotation[\s\S]*?<\/annotation>/g,'').replace(/<\/?semantics>/g,'')
    // Chromium computes KaTeX's relative mpadded width as an absolute width.
    // Let the native mover derive its width from the full action/reward label.
    .replaceAll('<mpadded width="+0.6em" lspace="0.3em">','').replaceAll('</mpadded>','')
    .replace('display="block"','displaystyle="true"')
  assert(node && !node.includes('merror'),tex)
  formulas++
  return span('eq'+(block?' display':''),node)
}
function table(t){
  const headers=Array.from(t.matchAll(/<th(?: [^>]*)?>(.*?)<\/th>/gs),m=>m[1])
  assert(headers.length)
  let i=0
  const html=t.replace(/<th [^>]*>/g,'<th>').replace('<table>',`<table class="cols-${headers.length}">`)
    .replace(/<td(?: [^>]*)?>(.*?)<\/td>/gs,(_,val)=>`<td><span class="col" aria-hidden="true">${headers[i++%headers.length]}</span><span class="val">${val}</span></td>`)
  assert.equal(i%headers.length,0)
  return html
}
function md(raw){
  const equations=[]
  const text=raw.trim().replace(/\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g,(_,b,s)=>'∯'+(equations.push(math(b||s,!!b))-1)+'∯')
  assert(!text.includes('$'),text.slice(-300))
  const html=marked.parse(text,{gfm:true}).trim()
    .replace(/<table>[\s\S]*?<\/table>/g,table)
    .replace(/∯(\d+)∯/g,(_,i)=>equations[i])
  assert(!html.includes('∯'))
  return html
}
function english(s,cls=''){return `<div class="${cls}" lang="en">${md(s)}</div>`}
const search=[]
function addResult(url,title,meta,ids,text,number=''){
  const weeks=[...new Set(ids.flatMap(id=>group(id).week.split('–')))]
  const content=[...ids.map(id=>group(id).zh+' '+group(id).en),text].join(' ').replace(/[\\$*_#~|{}]/g,' ').replace(/\s+/g,' ')
  search.push({url,title,meta,ids,weeks,content,number})
}

const pages=[]
const mainNav=[['index.html','总目录'],['topics.html','知识点'],['exercises.html','习题'],['sample-final.html','样卷']]
const logo=`<svg width="28" height="26" viewBox="0 0 28 26" aria-hidden="true" fill="currentColor"><path d="M5 13 21 5M5 13l16 8" stroke="currentColor" stroke-width="1.7"/><circle cx="5" cy="13" r="4.2"/><circle cx="22" cy="5" r="3.6" stroke="currentColor" stroke-width="1.7" fill="white"/><circle cx="22" cy="21" r="4.3"/></svg>`
const findBox=`<div class="finder" role="search"><div class="query"><svg width="16" height="16" viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="8" cy="8" r="6"/><path d="m12.5 12.5 5 5"/></svg><input id="query" type="search" placeholder="搜索知识点、ID 或题号" aria-label="全站搜索" autocomplete="off" enterkeyhint="search"><button id="clear" hidden>清空</button></div><div id="results" hidden><div role="status" id="hits"></div><div id="matches"></div></div></div>`
function page(file,title,cls,lead,main) {
  pages.push(file)
  const nav=mainNav.map(([url,txt])=>`<a href="${url}"${file===url?' aria-current="page"':''}>${txt}</a>`).join('')
  write(file,`<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,shrink-to-fit=no">
<meta name="color-scheme" content="only light">
<meta name="robots" content="noindex,noarchive">
<title>${escape(title)} · CSC6129</title>
<link rel="stylesheet" href="reader.css">
<link id="compact" rel="stylesheet" href="compact.css" media="screen and (max-width:360px)">
<script>if(new URLSearchParams(location.search).get('view')==='compact'){document.getElementById('compact').media='screen';document.documentElement.className='forced'}</script>
<script defer src="reader.js"></script>${cls==='methods'?'\n<link rel="stylesheet" href="methods.css"><script defer src="methods.js"></script>':''}
</head>
<body id="top" class="${cls}">
<header><div class="bar"><a class="brand" href="index.html" aria-label="CSC6129 强化学习总目录">${logo}<span>CSC6129</span></a><nav aria-label="主导航">${nav}</nav></div></header>
<main class="reader">${lead}
${findBox}
${main}
<footer>${link('index.html','总目录')}${link('#top','回到顶部 ↑')}<a class="mode" href="${file}?view=compact">手表模式</a></footer>
</main></body></html>`)
}
const intro = (h,en='',meta='')=>`<div class="lead">${meta?'<div class="over">'+meta+'</div>':''}<h1>${h}</h1>${en?span('sub',en):''}</div>`
const back = (label='本讲目录',more='')=>`<nav class="back" aria-label="返回目录">${more}${link('#toc','↑ '+label)}${link('index.html','总目录')}</nav>`
const controls = (noun,close='收起')=>`<div class="controls"><button data-action="open">展开全部${noun}</button><button data-action="close">${close}全部${noun}</button></div>`
const choices=[['exercises.html','全部 Exercise','24 小问'],['topics.html','知识点索引','19 项'],['sample-final.html','2026 期末样卷','32 分'],['csc6129-offline.zip','离线 ZIP','下载 ↓']]
const homeLinks=choices.map(([u,label,n],i)=>`<a href="${u}" class="${i===0?'primary':'secondary'}${i===3?' download':''}"${i===3?' download':''}>${label}<b>${n}${i===3?'':' →'}</b></a>`).join('')
const rows=lectures.map(l=>`<div class="directory"><a class="title" href="${l.file}"><strong><span>Lecture </span>${l.no}</strong><span>${l.title}</span><span class="arr">›</span></a><div class="numbers">${l.groups.map(g=>link(l.file+'#id-'+g.id,String(g.id))).join('')}</div>${link(l.file+'#toc',String(l.items.length),'count')}</div>`).join('\n')
page('index.html','强化学习 · 总目录','home',intro('强化学习','Reinforcement Learning')+
  `<p class="summary">Week 3–12 · 19 个考纲编号 · 53 个知识点与英文推导</p>`,
  `<div class="choices">${homeLinks}<a class="method-link" href="methods.html"><strong>方法与公式对照</strong><span>看公式认方法 · 看名字写公式</span><b>11 组 →</b></a></div>
  <div class="directory legend"><span>分讲目录</span><span>考纲 ID</span><span>条目</span></div>
  ${rows}
  <section class="notes"><h2>考试说明</h2><p>正式期末考试共 5 题，100 分，限时 2 小时。不得使用计算器和小抄，分数与根式保留精确值。随课提供的 Sample Final 是 3 题缩编样卷。</p>
  <p>范围依据 <em>Topics Included in the Final Exam</em> 第 3–6 页。按原编号保留跳号，Week 4–5 使用合并讲义，Week 10 使用修订版。点击考纲 ID 可直达对应内容。</p></section>`)
const quick = links=>`<nav class="quick" aria-label="快速跳转">${links.join('')}</nav>`
function itemList(g,local){
  return g.items.map(i=>`<a class="itemlink" href="${local?'':g.file}#${i.anchor}"><span>${i.zh}<small lang="en">${escape(i.en)}</small></span><span class="loc">${pdf(i.pages)}</span></a>`).join('')
}
const practice=blocks(read('practice')).map(([[code,list,title,kind],raw])=>{
  const [question,why,steps,answer]=raw.split(/^### (?:思路|解答|答案)\n/m).map(t=>t.trim())
  const ids=num(list),anchor=code.toLowerCase(),href='exercises.html#'+anchor
  assert(question&&why&&steps&&answer,code)
  for(const id of ids)group(id).refs.push({code,href,practice:true})
  return {code,ids,anchor,href,title,kind,question,why,steps,answer}
})
assert.equal(practice.length,36)
function extraExercise(p){
  const {code,title,anchor,kind,href,ids,question,why,steps,answer}=p
  const meta='AI 补充自测 · '+kind+' · ID '+ids.join(', ')
  addResult(href,code+' · '+title,meta,ids,[question,why,steps,answer].join(' '),code)
  return `<article class="part" id="${anchor}"><div class="over">AI 补充 · ${kind}</div><h3>${code} · ${title}</h3>
    ${md(question)}
    ${fold('answer',true,'解题思路与分步解答',`<div class="steps"><h4>思路</h4>${md(why)}<h4>解答</h4>${md(steps)}<div class="final"><h4>最终答案</h4>${md(answer)}</div></div>`,'解答')}
    <div class="related">${cross(ids)}</div>${back('题号目录',link('#practice','自测目录'))}</article>`
}
const guideSource=read('methods')
const guide=blocks(guideSource).map(([[heading],text])=>{
  const tags=text.match(/^<!-- ([a-z-]+) \| ([\d,]+) \| (.+?) -->\n/)
  assert(tags,heading)
  const [,key,indices,label]=tags
  const ids=num(indices)
  ids.forEach(group)
  return {key,ids,label,heading,text:text.slice(tags[0].length).trim()}
})
assert.equal(guide.length,11)
assert.equal(new Set(guide.map(g=>g.key)).size,guide.length)
assert.deepEqual(new Set(guide.flatMap(g=>g.ids)), new Set(scope.map(g=>g.id)))
const mainComparison={10:'prediction',19:'policy',22:'feedback',28:'group'}
const guideLinks = id => guide.filter(g=>g.ids.includes(id) && g.key!=='ratios' && (!mainComparison[id]||mainComparison[id]===g.key))
  .map(g=>link('methods.html#'+g.key,g.label))
function guidePage(){
  const example=`<div class="experiment" hidden>
    <div role="group" aria-label="在 B 抽中的动作"><strong>实际选中</strong><button data-choice="right" aria-pressed="true">右</button><button data-choice="left" aria-pressed="false">左</button></div>
    <div role="group" aria-label="策略在 B 选左的概率"><strong>选左概率</strong>${[25,50,75].map(p=>`<button data-prob="${p}" aria-pressed="${p===50}">${p}%</button>`).join('')}</div>
    <div><label><input type="checkbox" id="terminal"> 到 B 就终止</label><button id="restore">重置</button></div>
    <p role="status" id="observation"></p>
  </div>`
  const start=before(guideSource,'##').replace(/^# .+$/m,'').trim()
  const toc=`<nav id="toc" class="guide-index" aria-label="公式目录">${guide.map(g=>link('#'+g.key,span('serial',g.heading.slice(0,2))+g.label)).join('')}${link('#compare',span('serial','↳')+'路口手算')}</nav>`
  const sections=guide.map(g=>{
    addResult('methods.html#'+g.key,'公式对照 · '+g.label,'方法辨认 · ID '+g.ids.join(', '),g.ids,g.text)
    const sources=g.ids.map(id=>{
      const x=group(id)
      return link(x.file+'#id-'+id,`W${x.week} · ID ${id} · pp. ${pdf(x.pages)}`)
    }).join(' / ')
    const body=md(g.text).replace('<!-- demo -->',example).replace('<h3>同一条记录','<h3 id="compare">同一条记录')
    return `<section class="group" id="${g.key}"><h2>${g.heading}</h2>${body}
    <div class="related">课件与推导 ${sources}</div>${back('公式目录')}</section>`
  })
  page('methods.html','方法与公式对照','methods',intro('方法与公式对照','','CSC6129 · Week 3–12 · AI 整理'),
    toc+`<div class="orientation">${md(start)}</div>`+sections.join('\n'))
}

const refs=g=>`<div class="related">公式对照 ${guideLinks(g.id).join(' / ')}</div>`+[false,true].map(isPractice=>{
  const set=g.refs.filter(x=>!!x.practice===isPractice)
  if(!set.length)return ''
  return `<div class="related">${isPractice?'补充自测':'对应题目'} ${set.map(r=>link(r.href,r.code)).join(' ')}</div>`
}).join('')

page('topics.html','知识点索引','topics',intro('知识点索引','Topics Included in the Final Exam','CSC6129 · Week 3–12'),
  `<div id="toc"><p class="muted">19 个原始编号，按课件 PDF 页码定位。可搜索「策略梯度」「PPO」「ID 21」或「A2.2(c)」。</p>${quick(scope.map(g=>link('#id-'+g.id,''+g.id)))}</div>`+
  scope.map(g=>`<section class="group" id="id-${g.id}"><div class="over">Week ${g.week} · PDF pp. ${pdf(g.pages)}</div><h2>${link(g.file+'#id-'+g.id,'ID '+g.id+' · '+g.zh+' ›')}</h2><div class="eng">${g.en}</div><p>${g.aim}。</p>${itemList(g,false)}${refs(g)}${back('编号索引')}</section>`).join(''))
function fold(cls,open,title,body,verb){
  return `<details class="${cls}"${open?' open':''}><summary>${title} <span class="show">展开${verb}</span><span class="hide">收起${verb}</span></summary>${body}</details>`
}
function lectureItem(l,i){
  const meta=`Week ${l.week} · ID ${i.id} · ${i.kind} · PDF pp. ${pdf(i.pages)}`
  addResult(l.file+'#'+i.anchor,i.zh+' · '+i.en,meta,[i.id],i.body)
  return `<article id="${i.anchor}"><div class="over">ID ${i.id} · ${i.kind} · PDF pp. ${pdf(i.pages)}</div><h3>${i.zh}</h3>
  <div class="eng" lang="en">${escape(i.en)}</div>
  ${english(i.statement,'statement')}
  <h4>中文解释</h4>${md(i.explanation)}
  ${i.algo?'<h4>伪代码与代价</h4>'+md(i.algo):''}
  ${fold('proof',i.open,i.open?'Derivation · 课内推导':'Proof · AI 补充',english(i.proof,'steps'),'证明')}
  ${back('本讲目录',link('topics.html#id-'+i.id,'ID '+i.id+' 索引'))}</article>`
}
for(const [n,l] of lectures.entries()){
  const toc=l.groups.map(g=>`<div class="tocgroup"><a href="#id-${g.id}">ID ${g.id} · ${g.zh}</a>${itemList(g,true)}</div>`).join('')
  const content=l.groups.map(g=>`<section class="unit" id="id-${g.id}"><h2>ID ${g.id} · ${g.zh}</h2><div class="eng" lang="en">${g.en}</div>${refs(g)}${g.items.map(i=>lectureItem(l,i)).join('\n')}</section>`).join('')
  const next=[lectures[n-1],lectures[n+1]].map((s,k)=>s?link(s.file,(k?'下一讲 ':'上一讲 ')+'· '+s.title):'').join('')
  page(l.file,'Lecture '+l.no+' · '+l.title,'lecture',
    intro(l.title,'','CSC6129 · Lecture '+l.no+' · Week '+l.week),
    `<div id="toc"><div class="sectionline"><h2>本讲目录</h2><span>${l.items.length} 个知识点 · PDF 页码</span></div>${toc}</div>
    <p class="muted">按课件整理，中文讲解、英文表述与伪代码由 AI 编写。课内推导默认展开，补充证明默认收起。</p>
    ${controls('证明')}${content}<nav class="next">${next}</nav>`)
}

function questionGuide(list){
  return `<div id="toc" class="question-guide">${list.map(p=>`<div>${link('#'+p.anchor,p.key,'problem-key')}${p.parts.map(r=>link('#'+r.anchor,r.label.slice(0,3))).join('')}<span>${p.zh||['概念辨析','价值迭代','编辑偏好'][+p.key[1]-1]}</span></div>`).join('')}</div>`
}
function cross(ids){
  return ids.map(id=>{
    const g=group(id)
    return link(g.file+'#id-'+id,'W'+g.week+' · ID '+id+' '+g.zh)
  }).join(' / ')
}
function question(p){
  const {key,anchor,head,common,isExam}=p
  const numQuestion=+key.at(-1)
  const label=isExam?'Sample Final · PDF p. '+(numQuestion+1):`Assignment ${key[1]} · Problem ${numQuestion} (5 pts) · PDF p. ${numQuestion}`
  const title=isExam?head:key+' · '+p.en
  const intro=`<div class="over">${label}</div><h2 lang="en">${escape(title)}</h2>
    ${isExam?'':'<div class="eng">'+p.zh+'</div>'}
    <h4>Original Question · 公共题干</h4>${english(common,'original')}`
  return `<section id="${anchor}" class="problem">${intro}${p.parts.map(r=>{
    const {code,ids}=r
    const extra=code==='A2.2(a)'?'<p class="limit">范围提示 · 这里只用题目给出的 GAE 递推式算优势和目标。考纲列出的 PPO 内容从使用这些估计量开始。</p>':''
    const heading=isExam?['基本概念','价值迭代','编辑偏好'][numQuestion-1]:p.zh
    addResult(r.href,code+' · '+heading,label+' · ID '+ids.join(', '),ids,
      [title,common,r.question,r.short,r.detail,r.approach,r.solution,r.final].filter(Boolean).join('\n'),code)
    let answer
    if(isExam){
      answer=`<div class="short"><h4>Short Answer <small>据卷内参考答案</small></h4>${english(r.short)}</div>`+
        fold('detail',false,'Detailed Solution · AI 补充',english(r.detail,'steps'),'详解')
    }else{
      const body=`<div class="steps"><h4>解题思路 <small>AI 补充</small></h4>${md(r.approach)}
        <h4>Solution <small>随附作业答稿整理</small></h4>${english(r.solution)}
        <div class="final"><h4>最终答案 <small>AI 复核</small></h4>${md(r.final)}</div></div>`
      answer=fold('answer',true,'解题思路与分步解答',body,'解答')
    }
    return `<article class="part" id="${r.anchor}"><h3>${key} ${r.label}</h3>
      ${english(r.question,'original')}${extra}${answer}
      <div class="related">${cross(ids)}${isExam?'':'<br>课件页码 · '+r.pages}</div>
      ${back('题号目录',link('#'+anchor,'公共题干'))}</article>`
  }).join('\n')}</section>`
}
page('exercises.html','全部 Exercise','exercises',intro('全部 Exercise','Assignments 1 & 2','CSC6129 · Fall 2026'),
  `<p class="muted">6 道原题，24 个计分小问，含 A1.2(c) 的零分思考题。英文解答根据随附作业答稿整理，未经教师认定。中文思路与答案复核由 AI 补充。</p>
  ${questionGuide(problems)}
  <div class="practice-nav">${link('#practice','补充自测 36 题 ›')} ${link('#s1','判断')} ${link('#s11','单选')} ${link('#s16','推导与计算')} ${link('#t1','方法对比')}</div>
  ${controls('解答','隐藏')}${problems.map(question).join('\n')}
  <section id="practice" class="problem"><div class="over">AI 补充 · 36 题</div><h2>考纲内自测</h2><p class="muted">S1–30 来自期末复习笔记，T1–6 来自传统方法对比笔记。沿用各自原题号。这些是自编练习，题干和解答按考纲整理，独立于两份作业及样卷。</p>
  ${quick(practice.map(p=>link('#'+p.anchor,p.code)))}${controls('解答','隐藏')}
  ${practice.map(extraExercise).join('\n')}</section>`)
const cover=before(sample,'##').replace(/^# .+$/m,'').trim()
page('sample-final.html','2026 期末样卷','exam',intro('期末样卷','Sample Final Examination','CSC6129 · 2026 · 3 题 / 32 分'),
  `<p class="muted">缩编样卷，附卷内参考答案。正式考试为 5 题、100 分。英文短答默认显示，详解由 AI 按参考答案补全。</p>
  ${questionGuide(exam)}${controls('详解')}
  <div class="cover">${english(cover)}</div>${exam.map(question).join('\n')}`)
guidePage()
assert.equal(search.length,123+guide.length)
write('search.js','window.CSC6129 = '+JSON.stringify(search)+';')
fs.writeFileSync('docs/.nojekyll','')
for(const f of ['reader.css','compact.css','reader.js','methods.css','methods.js'])fs.copyFileSync('assets/'+f,'docs/'+f)
console.log({pages:pages.length,scope:scope.length,pdfPages:pageCount,items:allItems.length,open:allItems.filter(i=>i.open).length,algorithms:allItems.filter(i=>i.algo).length,formulas,search:search.length})
