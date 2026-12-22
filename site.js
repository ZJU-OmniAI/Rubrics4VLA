'use strict';
const $ = id => document.getElementById(id);
$('names').innerHTML=paper.authors.map((n,i)=>'<span>'+n+'<sup>'+(i===3?'2':'1')+'</sup></span>').join('');
$('abstract').textContent=paper.abstract;
$('bib').textContent=paper.bib;
$('copy').onclick=async()=>{
 try {await navigator.clipboard.writeText(paper.bib);$('copy').textContent='Copied'}
 catch(e){const r=document.createRange();r.selectNodeContents($('bib'));const sel=getSelection();sel.removeAllRanges();sel.addRange(r);$('copy').textContent='Selected'}
};
const cases=[
 ['success','Avoids the box','1.00','1.00'],['collision','Hits the box','1.00','0.80'],
 ['near-failure','At the rim','0.00','0.53'],['complete-failure','Off course','0.00','0.26']];
const evidence=['Places the bowl cleanly','Bumps the box, then places the bowl','Reaches the rim but misses placement','Carries the bowl away from the plate'];
$('rewards').innerHTML=cases.map(([, ,binary,rubric],i)=>'<tr><th scope="row">'+evidence[i]+'</th><td>'+binary+'</td><td>'+rubric+'</td></tr>').join('');
const notes=['Both succeed. Watch the blue box next to the bowl. Only the gripper on the right knocks it aside.','Both fail. On the left, the bowl reaches the rim. On the right, it moves away from the plate.'];
function bind(attr,callback){
 const buttons=[...document.querySelectorAll('[data-'+attr+']')];
 for(const b of buttons)b.onclick=()=>{buttons.forEach(o=>o.setAttribute('aria-pressed',String(o===b)));callback(b.dataset[attr])};
}
function movie(f,title,attrs){return '<video '+attrs+' muted playsinline aria-label="'+title+'" poster="assets/'+f+'.jpg" src="assets/'+f+'.mp4"></video>'}
let pause=matchMedia('(prefers-reduced-motion: reduce)').matches;
function playExamples(){
 const vids=[...$('examples').querySelectorAll('video')];
 $('replay').textContent=pause?'▶  Play':'Ⅱ  Pause';
 for(const v of vids){if(pause)v.pause();else v.play().catch(()=>{})}
}
function demo(x){
 for(const v of $('examples').querySelectorAll('video'))v.pause();
 $('examples').innerHTML=cases.slice(2*x,2*x+2).map(([f,d])=>'<figure><div class="clip">'+movie('reward-'+f,d,'loop preload="metadata"')+'</div><figcaption>'+d+'</figcaption></figure>').join('');
 $('observation').textContent=notes[Number(x)];
 if(Number(x)===0){
  const collision=$('examples').querySelectorAll('video')[1];
  // The blue box moves during frames 5–12 of this 12 fps example.
  const mark=()=>collision.parentElement.classList.toggle('contact',collision.currentTime>=5/12 && collision.currentTime<13/12);
  collision.ontimeupdate=mark;
  collision.onseeked=mark;
 }
 for(const v of $('examples').querySelectorAll('video')){
  // Each pair shares a loop period so repeated play keeps the clips aligned.
  v.onloadedmetadata=()=>{v.playbackRate=v.duration/3.4};
 }
 playExamples();
}
$('replay').onclick=()=>{pause=!pause;playExamples()};
bind('pair',demo);demo(0);
bind('lan',l=>{const v=$('talk');const playing=!v.paused;v.pause();v.poster='assets/cover-'+l+'.jpg';v.src=$('savefilm').href='assets/Rubrics4VLA-'+l+'.mp4?v=2';v.load();if(playing)v.play().catch(()=>{})});
function calc(){
 const x=[Number($('success').value),Number($('progress').value),...['safety','motion','interaction'].map(id=>Number(!$(id).checked))];
 $('out').value=(x.reduce((a,b)=>a+b)/5).toFixed(2);
 $('eq').textContent='('+x.join(' + ')+') / 5';
}
$('calc').onchange=calc;$('reset').onclick=()=>{$('calc').reset();calc()};calc();
const cols=['Method','Success ↑','Dist. ↑','Collisions ↓','Steps ↓','Success coll. ↓','Success steps ↓'];
function table(id,h,rows){
 const pi=h.indexOf('Success ↑');
 $(id).innerHTML='<div class="scroller" tabindex="0"><table><thead><tr>'+h.map(t=>'<th scope="col">'+t+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr class="'+(r.includes('Rubrics4VLA')?'ours':'')+'">'+r.map((t,i)=>'<td>'+t+(i===pi?'%':'')+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
}
function benchmark(x){
 x=Number(x);const rows=paper.results.slice(3*x,3*x+3).map(r=>r.slice(1));
 const [_,base,ours]=rows;
 const delta=[(ours[1]-base[1]).toFixed(1),...[3,4].map(i=>(100*(1-ours[i]/base[i])).toFixed(1))];
 const label=['π₀ + PPO · Four suites, three seeds','π₀.₅ + PPO · All tasks','OpenVLA-OFT + GRPO · Three tasks'][x];
 $('metrics').innerHTML='<div>'+['Success rate','Mean collisions','Mean steps'].map((n,i)=>'<div class="stat"><b>'+(i?'−':'+')+delta[i]+(i?'%':' pp')+'</b>'+n+'</div>').join('')+'</div><h4>'+label+'</h4>';
 table('table',cols,rows);
}
bind('b',benchmark);benchmark(0);
table('lib',['Suite',...cols],paper.libero);
table('twin',['Task','Method','Success ↑','Success coll. ↓','Steps ↓','Success steps ↓'],paper.robotwin);
table('robot',['Method','Success ↑','Mean collisions ↓','Mean steps ↓'],paper.real);
function robot(task){
 $('pair').innerHTML=['Success-only RL','Rubrics4VLA'].map((l,i)=>'<figure>'+movie('real-'+task+'-'+(i?'rubrics':'rl'),l+' · '+task,'controls preload="metadata"')+'<figcaption>'+l+' <span>'+(task==='can'?['Contact with pot','Controlled placement']:['Unsteady placement','Stable placement'])[i]+'</span></figcaption></figure>').join('');
 $('caption').textContent=task==='can'?'Both policies move the can beside the pot. Watch the pot shift slightly in the baseline clip.':'The red cup and blue plate move during placement in the baseline clip. These are selected qualitative examples.';
}
$('playpair').onclick=()=>{for(const v of $('pair').querySelectorAll('video')){v.currentTime=0;v.play().catch(()=>{})}};
bind('demo',robot);robot('can');
