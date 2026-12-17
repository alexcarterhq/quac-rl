'use strict';
const by = id => document.getElementById(id);
const number = n => n.toLocaleString('en-US');
const select = (el, opts) => el.replaceChildren(...opts.map(([val, label]) => new Option(label, val)));

function setupReplay(paths) {
  const trial = by('trial'), setting = by('setting'), play = by('play'), scrub = by('scrub');
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  select(trial, Array.from({length:12}, (_,i) => [i, String(i+1).padStart(2,'0')]));
  let handle = 0;
  const point = ([x,y]) => [230 + 195*x, 172 - 195*y];
  function arm([a,b]) {
    const u = .45 * Math.cos(a), v = .45 * Math.sin(a);
    return [point([0,0]), point([u,v]), point([u+.35*Math.cos(a+b), v+.35*Math.sin(a+b)])];
  }
  const line = ([x,y], [a,b], w, color) =>
    `<line x1="${x}" y1="${y}" x2="${a}" y2="${b}" stroke="${color}" stroke-linecap="round" stroke-width="${w}"/>`;
  const dot = ([x,y], r, fill, stroke='none', width=0) =>
    `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`;
  function trail(path, color, dashed) {
    const pts = path.map(j => arm(j)[2].join(',')).join(' ');
    return `<polyline fill="none" stroke="${color}" stroke-width="2.6" points="${pts}" stroke-linejoin="round" stroke-linecap="round" ${dashed?'stroke-dasharray="2 6"':''}/>`;
  }
  const get = q => paths['time:quac:' + q][+trial.value];
  const pose = (path,t) => {
    const u = Math.min(t,path.length-1);
    const a=path[Math.floor(u)], b=path[Math.ceil(u)];
    return arm(a.map((v,i)=>v+(b[i]-v)*(u-Math.floor(u))));
  };
  function draw(t) {
    const selected = get(setting.value), base = get('0');
    const [root, joint, tip] = pose(selected.path,t), goal = point(selected.goal);
    const ghost = pose(base.path,t)[2];
    const fg='var(--trail)', bg='var(--dark)', gold='var(--goal)';
    const body = (p,q)=>line(p,q,21,bg)+line(p,q,16,'#496995')+line(p,q,10,'#e4edf9');
    by('motion').innerHTML = [
      dot(root,156,'none','#3d5170',1),dot(root,88,'none','#384b66',1),
      line([64,172],[396,172],1,'#344764'),line([230,6],[230,338],1,'#344764'),
      dot(goal,.055*195,'url(#targets)',gold,2),dot(goal,2,gold),
      trail(base.path,'var(--trail0)',true),dot(ghost,4,bg,'var(--trail0)',2),
      trail(selected.path,fg,false),dot(arm(selected.path[0])[2],3.5,bg,fg,1.5),
      body(root,joint),body(joint,tip),dot(root,16,bg,'#c7d8ed',3),
      dot(root,7,'#819abe'),dot(joint,12,bg,'#d7e4fc',3),dot(joint,4,fg),
      dot(tip,7,bg,fg,3),dot(tip,2,fg),dot(goal,.055*195,'none',gold,1.5)
    ].join('');
    scrub.value = Math.round(t);
    const time = (t/10).toFixed(1);
    scrub.setAttribute('aria-valuetext',time+' seconds');
    by('clock').textContent=time+' s';
  }
  function stop() {
    cancelAnimationFrame(handle);
    handle=0;
    play.textContent=reduce.matches?'Step':'Replay';
  }
  function reset() {
    stop();
    draw(24);
    const outcome = p => p.success ? 'hit in '+((p.path.length-1)/10).toFixed(1)+' s' : 'timed out';
    const q=setting.value;
    by('outcome').textContent='q = '+q+' '+outcome(get(q))+(q==='0'?'.':'. Reference at q = 0 '+outcome(get('0'))+'.');
  }
  play.addEventListener('click',()=>{
    if (reduce.matches) return draw((+scrub.value+1)%25);
    if (handle) {
      stop();
      play.textContent='Resume';
      return;
    }
    const start=performance.now()-(+scrub.value===24?0:+scrub.value*100);
    play.textContent='Pause';
    function frame(now) {
      const t=Math.min(24,Math.max(0,(now-start)/100));
      draw(t);
      if (t<24) handle=requestAnimationFrame(frame);
      else stop();
    }
    handle=requestAnimationFrame(frame);
  });
  scrub.addEventListener('input',()=>{stop();draw(+scrub.value);});
  trial.addEventListener('change',reset);
  setting.addEventListener('change',reset);
  reduce.addEventListener('change',reset);
  reset();
}

function setupResults(data) {
  const {summary,paired}=data, task=by('task'), metric=by('metric'), variant=by('variant');
  const measures={
    throughput:['Hits per simulated minute','Hits divided by total simulated time across successes and failures. No reset or inference time. Higher is better.'],
    success:['Success rate','Fraction of trials that hit the target by 24 steps. Higher is better.'],
    steps:['Steps used','Failures use all 24 steps. Lower is better. Each step lasts 0.1 seconds.'],
    distance:['Final distance (cm)','Mean distance between fingertip and target when the trial ends. Lower is better.'],
    returns:['Episode return','Undiscounted reward over 200 steps. Bars show distance below zero. Shorter is better.'],
    upright:['Upright time','Fraction of steps within 0.2 radians of vertical and angular speed at most 1 rad/s. Higher is better.']
  };
  const names={quac:'QuAC reconstruction', shuffle:'Shuffled ranks', binary:'Binary cutoff', naive:'Without rank correction', returns:'Return distribution', mid:'Midrank ties', exact:'Exact rank (exploratory)'};
  const notes={time:'Earlier hits cost less. A timeout adds a full horizon of cost.',noik:'The policy has no analytic inverse-kinematics feature. Its offline data is unchanged.',sparse:'Only the first hit earns reward. The per-step discount is 0.97.',pendulum:'Swing the pendulum upright and hold it there using bounded torque.'};
  const variants={quac:'Draw a request below the action rank and correct for the sampling probability.',shuffle:'Permute the ranks within each minibatch before assigning requests.',binary:'Use an unconditional stream and one positive stream for ranks above 0.5. The positive switch is labeled 1.',naive:'Use the same sampler as QuAC with unit weights. This overrepresents low ranks at small positive q.',returns:'Propagate categorical return distributions, then rank expected Q against realized-return estimates.',mid:'Replace the random tie fraction with one half.', exact:'In this exploratory test, use the estimated rank itself as the label outside a separate unconditional stream.'};
  const perc=k=>k==='success'||k==='upright';
  function show() {
    const t=task.value,k=metric.value,m=variant.value;
    const fmt = v=>(v*(perc(k)||k==='distance'?100:1)).toFixed(2)+(perc(k)?'%':'');
    const rows=summary.filter(r=>r.task===t && (r.variant===m||r.variant==='bc')).sort((a,b)=>(a.variant==='bc')-(b.variant==='bc') || a.q-b.q);
    const max=perc(k)?1:k==='steps'?24:Math.max(...rows.map(r=>Math.abs(r[k].mean))) * 1.08;
    const name=r=>r.variant==='bc'?'Separate BC':'q = '+r.q;
    by('description').textContent=notes[t]+' '+variants[m];
    by('plot-title').textContent=measures[k][0];
    by('definition').textContent=measures[k][1]+' SD is the sample standard deviation across five seeds.';
    by('bars').innerHTML=rows.map(r=>{
      const a=r[k];
      return `<div class="bar ${r.variant==='bc'?'baseline':''}"><span>${name(r)}</span><div class="rail" aria-hidden="true"><div class="fill" style="width:${100*Math.abs(a.mean)/max}%;${a.mean<0?'right:0':''}"></div></div><span class="number">${fmt(a.mean)} ± ${fmt(a.sd)}</span></div>`;
    }).join('');
    by('seeds').innerHTML=rows.map(r=>`<div class="row"><strong>${name(r)}</strong>${r[k].seeds.map((v,i)=>`<span>Seed ${i} &nbsp;${fmt(v)}</span>`).join('')}</div>`).join('');
    const pair=paired.find(p=>p.task===t && p.metric===k && p.left===m && p.right===m && p.q_left===.9);
    if(pair){
      const pretty=v=>(v*(perc(k)?100:1)).toFixed(2);
      by('contrast').textContent='At q = 0.9 versus q = 0, the mean paired change was '+pretty(pair.delta)+(perc(k)?' percentage points':'')+' (95% t interval '+pretty(pair.lower)+' to '+pretty(pair.upper)+').';
    } else {
      by('contrast').textContent='Separate BC always receives the unconditional request. The other rows share a checkpoint within each seed.';
    }
  }
  function configure(){
    const keys=task.value==='pendulum'?['returns','upright']:['throughput','success','steps','distance'];
    const options=Object.entries(names).filter(([m])=>summary.some(r=>r.task===task.value && r.variant===m));
    select(metric,keys.map(k=>[k,measures[k][0]]));
    select(variant,options);
    show();
  }
  task.addEventListener('change',configure);
  variant.addEventListener('change',show);
  metric.addEventListener('change',show);
  configure();
  by('replicates').textContent=number(data.runs)+' training runs produced '+number(data.trials)+' evaluation episodes, including repeated conditions. Each seed has 512 arm trials per setting or 64 Pendulum trials per setting.';
}
try {
  setupReplay(window.STUDY.paths);
  setupResults(window.STUDY);
} catch (error) {
  by('loaderror').hidden=false;
  document.querySelector('.demo').hidden=true;
  by('results').hidden=true;
  console.error(error);
}
