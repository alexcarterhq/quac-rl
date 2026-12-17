'use strict';
(() => {
  const el = id => document.getElementById(id);
  if (!window.FOLLOWUP || !window.EDGES) { el('errors').hidden = false; return; }
  const info = {
    quac: ['Original cutoff', 'Draw a threshold below the fitted rank. Weight by twice the rank to compensate for different sampling probabilities.'],
    returns: ['Return distribution', 'Propagate the distribution of future returns. Compare the mean action value to that distribution.'],
    shared: ['Shared TD target', 'Train both heads on the same distribution of bootstrapped returns. Only Q sees the action.'],
    win: ['Pairwise win probability', 'Compare independent return draws from the two heads. Half of tied outcomes count as wins.'],
    logtail: ['More upper-tail training', 'Change the proposal and weights to spread the expected loss evenly across requests under ideal ranks.'],
    power: ['Smooth best-of-k', 'Upweight high ranks as if selecting the best of several independent actions. A request of 0.9 corresponds to ten draws.'],
    pit: ['Batch calibration', 'Replace the state-relative score by its percentile across a minibatch. A uniform marginal does not imply calibration within a state.'],
    reject: ['Independent threshold', 'Draw the request before looking at the score and mask out actions that fall short.'],
    signed: ['Keep rejected actions', 'Train on both sides of independently chosen thresholds, with a separate rejection flag. Request accepted examples at inference.'],
    exact: ['Direct rank', 'Condition directly on the estimated rank. A separate cloning stream shares its zero code with very low scores.'],
    marked: ['Direct rank + null flag', 'Give cloning a distinct input feature. Small positive requests still describe low-ranked actions.'],
    naive: ['Uncorrected cutoff', 'Draw a request below the rank without compensating for the sampling density.'],
    bins: ['201 support points', 'Increase the resolution of both categorical heads from 51 to 201.'],
    slow: ['Slower target update', 'Move the target network 0.5% toward the current parameters after each step instead of 2%.'],
    drop: ['30% unconditional', 'Reserve 30% of examples for cloning instead of 25%.'],
    mid: ['Midrank for ties', 'Use half of the probability mass at a tied score instead of a random fraction.'],
    optimistic: ['Optimistic bootstrap', 'Use the 90th percentile of next-state values in the TD target. This is independent of the request.'],
    shuffle: ['Shuffled ranks', 'Permute the ranks within each batch to break the link between the condition and action.'],
    bc: ['Separate cloning', 'Train the actor with no quality request. This control has a single setting.'],
    binary: ['Median cutoff', 'Train a binary positive branch on scores above 0.5. The positive flag has no continuous q value.'],
    decile: ['0.9 cutoff', 'Train a binary positive branch on scores above 0.9. The fraction retained depends on the fitted ranks.']
  };
  let data, choice;
  const metric = el('measure'), first = el('first'), second = el('second');
  function selectRows() {
    data = window.FOLLOWUP.filter(r => r.task === (metric.value === 'pendulum' ? 'pendulum' : 'time'));
    [first,second].forEach((s,i) => {
      const keep = s.value;
      const names = Object.keys(info).filter(n => data.some(r=>r.variant===n));
      s.replaceChildren(...names.map(n => new Option(info[n][0],n)));
      s.value = names.includes(keep) ? keep : (i ? 'shared' : 'quac');
    });
    update();
  }
  const isFlag = r => ['binary','decile'].includes(r.variant);
  const label = q => q === 1 ? 'Positive' : q === 0 ? '0' : String(q);
  function values(r) {
    const rank = metric.value === 'rank';
    const source = rank ? r.counterfactual : r.values;
    return new Map(Object.entries(source).map(([q,x]) => [+q,rank ? x.rank : x]));
  }
  const fmt = x => x === undefined ? '—' : x.toFixed(metric.value==='rank'?3:2).replace('-','−');
  function update() {
    choice = [first,second].map(s => data.find(r=>r.variant===s.value));
    const names = choice.map(r => info[r.variant][0]);
    const series = choice.map(values);
    const grid = [...new Set(series.flatMap(x=>[...x.keys()]))].sort((a,b)=>a-b);
    el('key1').textContent=names[0];
    el('key2').textContent=names[1];
    el('heading').textContent={rank:'Mean action rank',time:'Hits per simulated minute',pendulum:'Mean episode return'}[metric.value];
    el('caption').textContent = 'Settings are spaced equally. ' + (choice.some(isFlag) ? 'A positive flag is a separate category. ' : '') +
      (metric.value==='rank' ? 'Ranks compare mean returns at matched states. A rank of 0.5 is the reference midpoint.' :
      'Mean across five matched training seeds. The original 0, 0.3, 0.6 and 0.9 sweep includes an additional stress test at 0.99.');
    el('notes').replaceChildren(...choice.map(r=>{
      const box=document.createElement('div'), h=document.createElement('h3'), p=document.createElement('p');
      h.textContent=info[r.variant][0]; p.textContent=info[r.variant][1];
      box.append(h,p);
      const run=window.SUPPORT?.[r.task+'_'+r.variant];
      if(run){
        const msg=document.createElement('p');
        msg.textContent=run.requests===0
          ? 'The highest training request was '+run.peak.toFixed(3)+'. The result at 0.9 relies on extrapolation.'
          : 'Across five seeds, '+run.requests.toLocaleString('en-US')+' of 3.84 million training requests reached 0.9. They received '+(100*run.share).toFixed(3)+'% of the total policy weight.';
        box.append(msg);
      } else if(r.sampled_above90===0 && !['bc','binary','decile','power'].includes(r.variant)){
        const caution=document.createElement('p');
        caution.textContent='No scores reached 0.9 in '+r.sampled_scores.toLocaleString('en-US')+' logged examples on this task. High requests may extrapolate.';
        box.append(caution);
      }
      return box;
    }));
    el('thead').innerHTML='<tr><th scope="col">Request</th>'+names.map(n=>'<th scope="col">'+n+'</th>').join('')+'</tr>';
    el('values').innerHTML=grid.map(q=>'<tr><th scope="row">'+label(q)+'</th>'+series.map(m=>'<td>'+fmt(m.get(q))+'</td>').join('')+'</tr>').join('');
    el('readout').textContent = choice.map((r,i)=>{
      if (r.variant==='bc') return 'Separate cloning scored '+fmt(series[i].get(0))+'.';
      const end=r.endpoint;
      return names[i]+' went from '+fmt(series[i].get(0))+' at zero to '+fmt(series[i].get(end))+(end===1?' with the positive flag.':' at 0.9.');
    }).join(' ');
    draw();
  }
  function draw(){
    if (!choice) return;
    const svg=el('sweep'), w=Math.max(230,svg.getBoundingClientRect().width), h=w<480 ? 256 : 304;
    const series=choice.map(values), grid=[...new Set(series.flatMap(x=>[...x.keys()]))].sort((a,b)=>a-b);
    const ticks=grid.filter(q=>q!==.01);
    const all=series.flatMap(s=>[...s.values()]);
    let lo=0,hi=100;
    if (metric.value==='rank') hi=1;
    if (metric.value==='pendulum'){
      lo=Math.floor((Math.min(...all)-5)/40)*40;hi=Math.ceil((Math.max(...all)+5)/40)*40;
    }
    const left=w<400?39:54, right=ticks.includes(1)?36:20;
    const x=q=>left+(ticks.length < 2 ? .5 :ticks.indexOf(q)/(ticks.length-1))*(w-left-right);
    const y=v=>h-36-(v-lo)/(hi-lo)*(h-58);
    let html='<title id="charttitle">'+el('heading').textContent+'</title><desc id="chartdesc">'+el('readout').textContent+' Full values follow the chart.</desc>';
    function line(x1,y1,x2,y2,stroke) { return '<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'" stroke="'+stroke+'"/>'; }
    function text(x,y,value,anchor) {return '<text x="'+x+'" y="'+y+'" font-size="12" fill="#d7e2fb" text-anchor="'+anchor+'">'+value+'</text>';}
    for(let j=0;j<=4;j++){
      const v=lo+(hi-lo)*j/4;
      html+=line(left,y(v),w-right,y(v),'#394c68')+text(left-8,y(v)+4,v,'end');
    }
    ticks.forEach(q=>{html+=text(x(q),h-9,label(q),'middle');});
    series.forEach((s,i)=>{
      const c=i?'#fcd066':'#9ee8fc';
      const pts=ticks.filter(q=>s.has(q)).map(q=>[x(q),y(s.get(q)),q]);
      if(pts.length>2)html+='<polyline fill="none" stroke="'+c+'" stroke-width="3" '+(i?'stroke-dasharray="8 5"':'')+' points="'+pts.map(p=>p[0]+','+p[1]).join(' ')+'"/>';
      pts.forEach(([cx,cy,q])=>{
        html+='<g fill="'+c+'"><title>'+info[choice[i].variant][0]+' · '+label(q)+' · '+fmt(s.get(q))+'</title>';
        html+=i?'<rect x="'+(cx-4.5)+'" y="'+(cy-4.5)+'" width="9" height="9"/>':'<circle cx="'+cx+'" cy="'+cy+'" r="6.5"/>';
        html+='</g>';
      });
    });
    svg.setAttribute('viewBox','0 0 '+w+' '+h);
    svg.innerHTML=html;
  }
  for(const [i,row] of window.EDGES.entries()){
    const hits=row.reduce((n,x)=>n+x,0), title=['Overall','Intermediate','Fine'][i];
    const div=document.createElement('div');div.className='edge';
    div.innerHTML='<b>'+title+'</b>'+row.map(x=>'<i aria-hidden="true" class="'+(x?'up':'down')+'"></i>').join('')+'<strong>'+hits+' / 12</strong>';
    el('edgegrid').append(div);
  }
  metric.addEventListener('change',selectRows);
  [first,second].forEach(s=>s.addEventListener('change',update));
  selectRows();
  window.addEventListener('resize',draw);
})();
