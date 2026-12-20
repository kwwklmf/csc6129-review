// Run with Playwright installed, after npm run package.
const {chromium,webkit}=require('playwright')
const fs=require('node:fs')
const {pathToFileURL}=require('node:url')
const path=require('node:path')
const assert=require('node:assert/strict')
const root=process.argv[2]||pathToFileURL(path.resolve('docs')+'/').href
const files=fs.readdirSync('docs').filter(f=>f.endsWith('.html')).sort()
const widths=(process.env.WIDTHS||'162,198,216,360,375,1280').split(',').map(Number)
const shots=process.env.SHOTS
const errors=[]
const settle=page=>page.evaluate(async()=>{
  await document.fonts.ready
  for(let i=0;i<4;i++)await new Promise(r=>requestAnimationFrame(r))
})
function metrics(){
  const root=document.documentElement,main=document.querySelector('main')
  const width=root.clientWidth
  const style=getComputedStyle(main)
  const bad=[],tiny=[],leaks=[]
  for(const el of document.querySelectorAll('main math,main mover *,main a,main button,main pre,main td,main span.loc,main input,header a')){
    if(el.closest('.source,details:not([open])'))continue
    const box=el.getBoundingClientRect()
    if(!box.width)continue
    const record=[el.closest('[id]')?.id,el.localName,el.textContent.slice(0,74),Math.round(box.x),Math.round(box.right),parseFloat(getComputedStyle(el).fontSize).toFixed(1)]
    if(box.x<-.6||box.right>width+.6)bad.push(record)
    if(el.localName==='math'&&Number(record[5])<8.5)tiny.push(record)
  }
  const visible=main.innerText
  if(/\\[a-zA-Z]+|[$∯]|\*\*|~~~|^###|\bnull\b|undefined(?! at)/m.test(visible))leaks.push(visible.match(/.{0,20}(?:\\[a-zA-Z]+|[$∯]|\*\*|~~~|^###|\bnull\b|undefined(?! at)).{0,32}/gm)?.slice(0,5))
  return {width,overflow:root.scrollWidth-width,font:style.fontSize,line:style.lineHeight,pad:main.getBoundingClientRect().x,sticky:getComputedStyle(document.querySelector('header')).position,wrapped:main.querySelectorAll('.wrapped').length,tiny,bad,leaks}
}
async function testGuide(p,snap){
  const values=()=>p.locator('.experiment + table tbody tr').evaluateAll(rows=>rows.map(row=>Array.from(row.querySelectorAll('.val')).slice(2).map(c=>Number(c.textContent))))
  const validate=async()=>{
    const m=await p.evaluate(metrics)
    assert.equal(m.overflow,0)
    assert.deepEqual(m.bad,[])
    assert.deepEqual(m.leaks,[])
  }
  for(const width of [162,375,1280]){
    await p.setViewportSize({width,height:width<400?640:890})
    await settle(p)
    for(const prob of [25,50,75]){
      await p.locator('[data-prob="'+prob+'"]').click()
      for(const direction of ['left','right']){
        await p.locator('[data-choice="'+direction+'"]').click()
        const left=direction==='left'
        assert.deepEqual(await values(),[
          left?[3,2.5]:[1,1.5], left?[3.5,2.75]:[1.5,1.75],
          [1.5+prob/50,1.75+prob/100],[3.5,2.75],[2,2]
        ])
        await validate()
      }
    }
    await p.locator('#terminal').check()
    assert.deepEqual(await values(),Array(5).fill([1,1.5]))
    assert.equal(await p.locator('.experiment button:disabled').count(),5)
    await p.locator('#restore').click()
    assert.deepEqual(await values(),[[1,1.5],[1.5,1.75],[2.5,2.25],[3.5,2.75],[2,2]])
    const bar=p.locator('#targets .recall')
    await bar.getByText('遮名称').click()
    assert.equal(await p.locator('#targets td.masked:first-child').count(),5)
    const first=p.locator('#targets .cols-3 tbody tr').first()
    assert(await first.locator('td:first-child .val').isHidden())
    await first.locator('button').click()
    assert(await first.locator('td:first-child .val').isVisible())
    await bar.getByText('遮公式').click()
    assert.equal(await p.locator('#targets td.masked:nth-child(2)').count(),5)
    await first.locator('button').click()
    assert.equal(await p.locator('#targets td.masked').count(),4)
    await bar.evaluate(el=>el.scrollIntoView())
    await snap('recall-'+width)
    await validate()
    await bar.getByText('全显示').click()
    assert.equal(await p.locator('.masked').count(),0)
    assert.equal(await p.locator('.recall').count(),12)
    for(const col of [1,2]){
      const remaining=await p.evaluate(col=>{
        document.querySelectorAll('.recall').forEach(b=>b.children[col].click())
        return document.querySelectorAll('td.masked').length
      },col)
      assert.equal(remaining,await p.locator('.cols-3 tbody tr').count())
      await validate()
      await p.evaluate(()=>document.querySelectorAll('.uncover').forEach(btn=>btn.click()))
      assert.equal(await p.locator('td.masked').count(),0)
      assert.equal(await p.locator('.recall button:first-child[aria-pressed="true"]').count(),12)
    }
    await validate()
  }
}
async function test(engine,name){
  const b=await engine.launch({headless:true})
  let tests=0,wrapped=0,tiny=0,anchors=0
  try{
    const p=await b.newPage({viewport:{width:1280,height:870},deviceScaleFactor:1})
    p.setDefaultTimeout(8000)
    p.on('pageerror',err=>errors.push([name,'page error',err.message]))
    p.on('console',m=>{if(m.type()==='error')errors.push([name,m.text().slice(0,120)])})
    async function snap(label){
      if(shots)await p.screenshot({path:path.join(shots,name+'-'+label+'.png')})
    }
    for(const file of files){
      if(process.env.ONLY && file!==process.env.ONLY)continue
      await p.goto(root+file,{waitUntil:'load'})
      const state=await p.evaluate(()=>({open:document.querySelectorAll('details[open]').length,total:document.querySelectorAll('details').length,links:document.querySelectorAll('a').length}))
      anchors+=state.links
      if(file==='exercises.html'){assert.equal(state.open,60);assert.equal(state.total,60)}
      if(file==='sample-final.html'){assert.equal(state.open,0);assert.equal(state.total,10);assert.equal(await p.locator('.short:visible').count(),10)}
      if(file.startsWith('lecture-'))assert.equal(state.total,await p.locator('article').count())
      if(state.total){
        const toggle=async a=>p.locator('[data-action="'+a+'"]').first().click()
        await toggle('close')
        assert.equal(await p.locator('details[open]').count(),0)
        await p.locator('details summary').first().click()
        assert.equal(await p.locator('details[open]').count(),1)
        await toggle('open')
        assert.equal(await p.locator('details[open]').count(),state.total)
      }
      for(const width of widths){
        await p.setViewportSize({width,height:width<400?610:895})
        await settle(p)
        const m=await p.evaluate(metrics)
        tests++
        if(m.width!==width||m.overflow||m.bad.length||m.leaks.length||Math.abs(parseFloat(m.font)-(width<=360?10.8:14))>.02||(width<=360&&(Math.abs(parseFloat(m.line)-13.5)>.02||m.sticky!=='static'||m.pad!==4))){
          errors.push([name,file,width,{...m,tiny:undefined,bad:m.bad.slice(0,5)}])
        }
        if(m.tiny.length){tiny+=m.tiny.length;console.log('small',name,file,width,m.tiny.slice(0,3))}
        wrapped+=m.wrapped
        if(shots&&[162,375,1280].includes(width)&&['index.html','methods.html','lecture-8.html','exercises.html','sample-final.html','topics.html'].includes(file)){
          const id={'lecture-8.html':'t21-2','exercises.html':'a2-2-c','sample-final.html':'q1-c'}[file]||'top'
          await p.evaluate(id=>{document.getElementById(id).scrollIntoView()},id)
          await settle(p)
          await snap(file+'-'+width)
          if(file==='methods.html'){
            for(const fragment of ['targets','compare','approx','policy','ratios']){
              await p.locator('#'+fragment).evaluate(el=>el.scrollIntoView())
              await settle(p)
              await snap(fragment+'-'+width)
            }
          }
        }
      }
      if(file==='methods.html')await testGuide(p,snap)
    }
    await p.setViewportSize({width:900,height:750})
    await p.goto(root+'index.html?view=compact')
    await settle(p)
    assert.equal((await p.evaluate(metrics)).font,'10.8px')
    const box=p.locator('#query')
    for(const [q,href] of [['策略梯度','lecture-7'],['Bellman','lecture-3'],['ID 21','lecture-8'],['07','lecture-3'],['W5','lecture-4-5'],['Lecture 12','lecture-12'],['Q1(c)','sample-final'],['A2.2(c)','exercises'],['S30','exercises']]){
      await box.fill(q)
      await p.waitForFunction(href=>document.querySelector('#matches a')?.href.includes(href+'.html?view=compact#'),href)
    }
    await box.fill('概率比分母')
    await p.locator('#matches a[href="methods.html?view=compact#ratios"]').click()
    await p.waitForURL('**/methods.html?view=compact#ratios')
    await settle(p)
    const guideLayout=await p.evaluate(metrics)
    assert.equal(guideLayout.font,'10.8px')
    assert.equal(guideLayout.overflow,0)
    await p.locator('#ratios .back a[href="#toc"]').click()
    await p.locator('.guide-index a[href="#compare"]').click()
    await p.waitForURL('**/methods.html?view=compact#compare')
    await p.locator('.bar nav a').first().click()
    await p.waitForURL('**/index.html?view=compact')
    await box.fill('PPO')
    await p.locator('#matches a[href*="lecture-8.html?view=compact#t21-2"]').first().click()
    await p.waitForURL('**/lecture-8.html?view=compact#t21-2')
    await settle(p)
    const top=await p.locator('#t21-2').evaluate(el=>el.getBoundingClientRect().top)
    if(top<-.5||top>12)errors.push([name,'hash position',top])
    await p.locator('#t21-2 .back a[href="#toc"]').click()
    await p.waitForURL('**/lecture-8.html?view=compact#toc')
    await p.locator('.bar nav a').first().click()
    await p.waitForURL('**/index.html?view=compact')
    await box.fill('不存在的检索词')
    await p.locator('#hits').filter({hasText:'没有匹配项'}).waitFor()
    await p.locator('#clear').click()
    assert(await p.locator('#results').isHidden())
    await p.locator('footer a.mode').click()
    await p.waitForURL('**/index.html')
    await settle(p)
    assert.equal((await p.evaluate(metrics)).font,'14px')
    console.log({name,tests,wrapped,tiny,anchors,errors:errors.length})
  }finally{await b.close()}
}
;(async()=>{
  for(const [name,b] of Object.entries({chromium,webkit})){
    if(!process.env.ENGINE||process.env.ENGINE===name)await test(b,name)
  }
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>{
  if(errors.length){console.log(JSON.stringify(errors.slice(0,15)));process.exitCode=1}
})
