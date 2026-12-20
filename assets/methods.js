'use strict'
;(() => {
  // Preserve the space taken by the original MathML so revealing an answer
  // never moves the row or changes the width available for line breaks.
  for(const table of document.querySelectorAll('.methods .cols-3')){
    const rows=Array.from(table.tBodies[0].rows)
    const bar=document.createElement('div')
    bar.className='recall'
    bar.setAttribute('role','group')
    bar.setAttribute('aria-label','本表默写练习')
    const modes=['全显示','遮名称','遮公式']
    const choose=mode=>{
      Array.from(bar.children).forEach((btn,i)=>btn.setAttribute('aria-pressed',String(i===mode)))
      table.querySelectorAll('td.masked').forEach(reveal)
      if(!mode)return
      rows.forEach((row,i)=>{
        const cell=row.cells[mode-1]
        const btn=document.createElement('button')
        btn.type='button'
        btn.className='uncover'
        btn.textContent=mode===1?'看名称':'看公式'
        btn.setAttribute('aria-label','第 '+(i+1)+' 行，'+btn.textContent)
        btn.addEventListener('click',()=>{
          const next=table.querySelectorAll('.uncover')
          const j=Array.from(next).indexOf(btn)
          const keyboard=btn.matches(':focus-visible')
          reveal(cell)
          if(next.length===1)choose(0)
          if(keyboard)(next[j+1]||next[j-1]||bar.firstElementChild).focus({preventScroll:true})
        })
        cell.classList.add('masked')
        cell.append(btn)
      })
    }
    function reveal(td){
      td.classList.remove('masked')
      td.querySelector('.uncover')?.remove()
    }
    modes.forEach((name,i)=>{
      const btn=document.createElement('button')
      btn.type='button'
      btn.textContent=name
      btn.addEventListener('click',()=>choose(i))
      bar.append(btn)
    })
    choose(0)
    table.before(bar)
  }

  const experiment=document.querySelector('.experiment')
  const output=experiment.nextElementSibling
  const rows=Array.from(output.tBodies[0].rows)
  const terminal=experiment.querySelector('#terminal')
  const observation=experiment.querySelector('#observation')
  const actions=experiment.querySelectorAll('[data-choice]')
  const probabilities=experiment.querySelectorAll('[data-prob]')
  let left=false,prob=50
  function show(change){
    const end=terminal.checked
    const p=prob/100
    const name=left?'左':'右'
    for(const btn of actions){
      btn.disabled=end
      btn.setAttribute('aria-pressed',String((btn.dataset.choice==='left')===left))
    }
    for(const btn of probabilities){
      btn.disabled=end
      btn.setAttribute('aria-pressed',String(Number(btn.dataset.prob)===prob))
    }
    const estimates=[5,1], second=[2,6], rewards=[4,0]
    const a=left?0:1
    const best=estimates.indexOf(Math.max(...estimates))
    const expected=p*estimates[0]+(1-p)*estimates[1]
    const values=[rewards[a],estimates[a],expected,estimates[best],second[best]]
    const reasons=[
      name+'转实得 '+rewards[a],
      name+'转估值 '+estimates[a],
      p+' × 5 + '+(1-p)+' × 1 = '+expected,
      'max(5, 1) = '+values[3],
      '表 1 选左，表 2 查左得 '+values[4]
    ]
    rows.forEach((row,i)=>{
      const value=end?0:values[i]
      const y=1+0.5*value
      const q=2+0.5*(y-2)
      const cols=row.querySelectorAll('.val')
      row.classList.toggle('changed',change==='action'&&i<2||change==='prob'&&i===2)
      cols[1].textContent=end?'终止，取 0':reasons[i]
      cols[2].textContent=String(y)
      cols[3].textContent=String(q)
    })
    observation.textContent=end?'到 B 就结束，保留奖励 1。没有下一动作，五个目标都等于 1，新值都是 1.5。':
      change==='action'?'实际改选'+name+'。MC 改用真实奖励 '+rewards[a]+'，Sarsa 改查 '+estimates[a]+'。其余三行不变。':
      change==='prob'?'只改策略概率，仍抽中'+name+'。只有 Expected Sarsa 改变，下一步的加权估值为 '+expected+'。':
      '试着只改一个条件。看哪些方法的目标跟着变。'
  }
  for(const btn of actions)btn.addEventListener('click',()=>{
    const value=btn.dataset.choice==='left'
    if(left!==value){left=value;show('action')}
  })
  for(const btn of probabilities)btn.addEventListener('click',()=>{
    const value=Number(btn.dataset.prob)
    if(prob!==value){prob=value;show('prob')}
  })
  terminal.addEventListener('change',()=>show('end'))
  experiment.querySelector('#restore').addEventListener('click',()=>{
    terminal.checked=false
    prob=50
    left=false
    show('restore')
  })
  show('initial')
  experiment.hidden=false
})()
