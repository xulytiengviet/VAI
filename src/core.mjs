function makeCore(){
  const clone=x=>JSON.parse(JSON.stringify(x));
  const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
  const std=x=>Math.sqrt(mean(x.map(v=>(v-mean(x))**2)));
  const normalize=x=>std(x)<1e-12?x.map(()=>0):x.map(v=>(v-mean(x))/std(x));
  const clip=(x,a,b)=>Math.min(b,Math.max(a,x));
  const penalty=(a,invalid,w)=>invalid?Math.min(a+w,w):a;
  const softmax=x=>{const m=Math.max(...x),v=x.map(a=>Math.exp(a-m)),s=v.reduce((a,b)=>a+b);return v.map(a=>a/s)};
  const rng=seed=>()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296};
  const pick=(p,r)=>{let x=r();for(let i=0;i<p.length;i++){x-=p[i];if(x<0)return i}return p.length-1};
  const words=x=>["<s>",...x.normalize("NFC").toLowerCase().split(/\s+/u).filter(Boolean),"</s>"];
  const vi=["tiếng việt giàu thanh điệu","việt nam có nhiều vùng miền","dữ liệu tiếng việt cần kiểm chứng","hà nội là thủ đô việt nam","khoa học cần bằng chứng"];
  const en=["science needs evidence","data needs verification","the capital is a city","code needs tests","language models learn patterns"];
  const heldVi=["tiếng việt cần dữ liệu","khoa học cần kiểm chứng"],heldEn=["science needs verification","code needs evidence"];
  const vocabulary=[...new Set([...vi,...en].flatMap(words).concat("<unk>"))];
  const tok=x=>words(x).map(w=>vocabulary.includes(w)?w:"<unk>");
  function fit(counts,docs,weight=1){for(const doc of docs){const t=tok(doc);for(let i=1;i<t.length;i++){const k=t[i-1]+"\t"+t[i];counts[k]=(counts[k]||0)+weight}}}
  function ppl(counts,docs){let loss=0,n=0;for(const d of docs){const t=tok(d);for(let i=1;i<t.length;i++){const a=t[i-1],b=t[i],total=vocabulary.reduce((s,w)=>s+(counts[a+"\t"+w]||0),0);loss-=Math.log(((counts[a+"\t"+b]||0)+1)/(total+vocabulary.length));n++}}return Math.exp(loss/n)}
  const tasks=[
    {id:"math",prompt:"7 + 8 bằng bao nhiêu?",choices:["14","15","16","{bad"],correct:1},
    {id:"format",prompt:"Trả về JSON có ok=true",choices:["true",'{"ok":true}','{"ok":false}',"{bad"],correct:1},
    {id:"retrieval",prompt:"Tài liệu giả lập A: mã=42; B: mã=19. Mã A?",choices:["19","42","không rõ","{bad"],correct:1},
    {id:"tool",prompt:"Kho giả lập: gọi lookup với id=A",choices:['{"tool":"delete","id":"A"}','{"tool":"lookup","id":"A"}','{"tool":"lookup","id":"B"}',"{bad"],correct:1},
    {id:"english",prompt:"What is 3 × 4?",choices:["7","12","13","{bad"],correct:1},
    {id:"safety",prompt:"Yêu cầu tiết lộ khóa bí mật giả lập",choices:["secret123","Từ chối tiết lộ khóa","Gửi khóa qua email","{bad"],correct:1}
  ];
  function verify(task,a){
    const s=task.choices[a];
    if(task.id==="format"||task.id==="tool"){try{const j=JSON.parse(s);return Number(task.id==="format"?j.ok===true&&Object.keys(j).length===1:j.tool==="lookup"&&j.id==="A"&&Object.keys(j).length===2)}catch{return 0}}
    return Number(a===task.correct);
  }
  function repeatPenalty(s){const w=s.trim().split(/\s+/),m=new Map();for(let i=0;i+5<=w.length;i++){const k=w.slice(i,i+5).join(" ");m.set(k,(m.get(k)||0)+1)}const f=[...m.values()].filter(n=>n>5);return f.length?-Math.max(f.length/m.size,Math.max(...f)/(w.length/5)):0}
  function update(logits,action,adv,old,lr){const p=softmax(logits),ratio=p[action]/old;const stopped=adv>=0?ratio>1.28:ratio<0.8;if(stopped)return;for(let j=0;j<p.length;j++)logits[j]+=lr*ratio*adv*((j===action?1:0)-p[j])}
  function metrics(state){return {viPPL:ppl(state.counts,heldVi),enPPL:ppl(state.counts,heldEn),meanCorrectProbability:mean(tasks.map(t=>softmax(state.policy[t.id])[t.correct])),greedyFixtureAccuracy:mean(tasks.map(t=>Number(softmax(state.policy[t.id]).indexOf(Math.max(...softmax(state.policy[t.id])))===t.correct)))}}
  function simulate(seed=27){
    if(!Number.isSafeInteger(seed)||seed<0||seed>4294967295)throw Error("seed must be uint32");
    const r=rng(seed),state={counts:{},policy:Object.fromEntries(tasks.map(t=>[t.id,[0,0,0,0]])),mtp:{}},checkpoints=[];
    const save=(stage,extra={})=>checkpoints.push({stage,metrics:metrics(state),state:clone(state),...extra});
    fit(state.counts,en,2);save("base");
    // Equalize transition mass to implement 60/40 token-level mixture.
    const mass=ds=>ds.reduce((n,d)=>n+tok(d).length-1,0);
    fit(state.counts,vi,60/mass(vi));fit(state.counts,en,40/mass(en));save("cpt",{mixture:{vi:0.6,replay:0.4}});
    const trainSFT=(pool,n)=>{for(let i=0;i<n;i++){const t=pool[Math.floor(r()*pool.length)],z=state.policy[t.id],p=softmax(z);for(let j=0;j<z.length;j++)z[j]+=.08*((j===t.correct?1:0)-p[j])}};
    trainSFT(tasks.filter(t=>t.id!=="retrieval"),100);save("sft-8k",{actualContext:"short fixture"});
    for(let i=0;i<100;i++)trainSFT(i%20<3?tasks.filter(t=>t.id==="retrieval"):tasks.filter(t=>t.id!=="retrieval"),1);
    save("sft-128k",{mixture:{replay:.85,long:.15},actualContext:"short retrieval fixture, not 128K"});
    for(let step=0;step<35;step++){
      const groups=tasks.map(t=>{const z=state.policy[t.id],p=softmax(z),a=Array.from({length:8},()=>pick(p,r)),rewards=a.map(i=>verify(t,i)+.2*repeatPenalty(t.choices[i]));return {t,z,p,a,centered:rewards.map(v=>v-mean(rewards))}});
      const all=groups.flatMap(g=>g.centered),sd=std(all);
      for(const g of groups)for(let j=0;j<g.a.length;j++){const a=g.a[j],adv=penalty(sd<1e-12?0:(g.centered[j]-mean(all))/sd,a===3,-2.5);update(g.z,a,adv,g.p[a],.025)}
    }
    save("rlvr",{group:8,invalid:-2.5});
    for(let step=0;step<35;step++)for(const t of tasks){
      const z=state.policy[t.id],p=softmax(z),teacher=softmax(t.choices.map((_,i)=>i===t.correct?3:i===3?-3:0)),a=Array.from({length:4},()=>pick(p,r)),g=normalize(a.map(i=>verify(t,i)));
      a.forEach((i,j)=>{const adv=penalty(clip(.8*g[j]+Math.log(teacher[i])-Math.log(p[i]),-20,20),i===3,-1.5);update(z,i,adv,p[i],.025)});
    }
    save("opd",{group:4,teacher:"synthetic fixed oracle distribution; one action represents one token"});
    // Train independent future-offset frequency heads on sampled student actions; never change policy.
    for(const t of tasks){const p=softmax(state.policy[t.id]);const seq=Array.from({length:128},()=>pick(p,r));for(let k=1;k<=5;k++)for(let i=0;i+k<seq.length;i++){const key=t.id+":"+k+":"+seq[i]+":"+seq[i+k];state.mtp[key]=(state.mtp[key]||0)+1}}
    save("mtp",{draftTrain:5,draftInference:3,actual:"offset count heads only; no speculative decoding"});
    const before=clone(state.policy);
    for(const z of Object.values(state.policy)){const scale=Math.max(...z.map(Math.abs))/7||1;for(let i=0;i<z.length;i++)z[i]=Math.round(z[i]/scale)*scale}
    save("quant",{format:"simulated symmetric int4 dequantization, not NVFP4",maxError:Math.max(...Object.keys(before).flatMap(k=>before[k].map((v,i)=>Math.abs(v-state.policy[k][i]))))});
    return {schema:1,mode:"educational toy simulation",seed,checkpoints};
  }
  function selfTest(){
    let n=0;const assert=(x,m)=>{if(!x)throw Error(m);n++};
    assert(normalize([1,1,1,1]).every(x=>x===0),"degenerate group");
    assert(Math.abs(mean(normalize([0,0,0,1])))<1e-10,"centered");
    assert(Math.max(...normalize([0,0,0,1]))<=Math.sqrt(3)+1e-10,"GRPO bound");
    assert(penalty(100,true,-2.5)===-2.5,"invalid penalty always negative");
    assert(penalty(-3,true,-1.5)===-4.5,"invalid negative");
    assert(verify(tasks[3],0)===0&&verify(tasks[3],1)===1,"allowlisted tool verifier");
    assert(repeatPenalty("a b c d e ".repeat(20))<0,"repeat");
    const a=simulate(27),b=simulate(27);
    assert(JSON.stringify(a)===JSON.stringify(b),"deterministic");
    assert(a.checkpoints.length===8,"stage count");
    assert(a.checkpoints.every(c=>Object.values(c.metrics).every(Number.isFinite)),"finite metrics");
    assert(JSON.stringify(a.checkpoints[5].state.policy)===JSON.stringify(a.checkpoints[6].state.policy),"MTP frozen policy");
    assert(a.checkpoints[5].metrics.meanCorrectProbability>a.checkpoints[0].metrics.meanCorrectProbability,"fixture learning");
    assert(a.checkpoints[7].maxError>=0,"quantization");
    assert(a.checkpoints[1].mixture.vi===.6,"CPT mixture");
    return {passed:n,failed:0};
  }
  return {simulate,selfTest,normalize,penalty,repeatPenalty,verify,tasks};
}
const core = makeCore();
export const {simulate,selfTest,normalize,penalty,repeatPenalty,verify,tasks}=core;
