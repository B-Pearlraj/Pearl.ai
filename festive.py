"""Christmas / New Year theme: snow, snow on the chat box, Santa gift game."""
import base64
import json
import os

_FACE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Face-PTS.png")

_JS = r"""
(()=>{
if(window.__pearlFest)return; window.__pearlFest=1;
const D=document,FACE=__FACE__,KEY='pearlFestOn',BEST='pearlFestBest';
const load=k=>{try{return localStorage.getItem(k)}catch(e){return null}};
const save=(k,v)=>{try{localStorage.setItem(k,v)}catch(e){}};
const rnd=(a,b)=>a+Math.random()*(b-a);
let on=load(KEY)!=='0',play=false,score=0,best=+load(BEST)||0,raf=0,last=0;
let flakes=[],pile=[],bits=[],drops=[],santa={x:-60,dir:1},nextDrop=0,nextFace=0;
const m={x:-999,y:-999};
const face=new Image(); if(FACE)face.src=FACE;

const css=D.createElement('style');
css.textContent=`
#fx-c{position:fixed;inset:0;pointer-events:none;z-index:999980}
#fx-bar{position:fixed;top:62px;right:16px;z-index:999995;display:flex;gap:8px;align-items:center;font:500 13px system-ui;color:#eef2ff}
#fx-bar button,#fx-score{background:#151d34;border:1px solid #ffffff26;border-radius:20px;color:inherit;padding:6px 12px;font:inherit}
#fx-bar button{cursor:pointer}#fx-bar button:focus-visible{outline:2px solid #e8c878}
#fx-title{position:fixed;top:14px;transform:translateX(-50%);z-index:999991;pointer-events:none;white-space:nowrap;font:italic 600 clamp(14px,2vw,22px) Georgia,serif;color:#f3dfae;background:#0b1020cc;padding:4px 16px;border-radius:20px}
@media(max-width:600px){#fx-title{top:110px;font-size:14px}}`;
D.head.appendChild(css);
const el=(tag,id,parent)=>{const e=D.createElement(tag);if(id)e.id=id;(parent||D.body).appendChild(e);return e};
const c=el('canvas','fx-c'),g=c.getContext('2d'),title=el('div','fx-title');
title.textContent='Merry Christmas & Happy New Year';
const bar=el('div','fx-bar'),board=el('span','fx-score',bar),game=el('button','',bar),flake=el('button','',bar);
flake.textContent='❄';
const hud=()=>{board.textContent='Score '+score+'   Best '+best;game.textContent=play?'Stop game':'🎅 Play'};

function size(){const r=devicePixelRatio||1;c.width=innerWidth*r;c.height=innerHeight*r;c.style.width='100%';c.style.height='100%';g.setTransform(r,0,0,r,0,0);
 flakes=Array.from({length:Math.min(110,innerWidth/12)},()=>({x:rnd(0,innerWidth),y:rnd(0,innerHeight),r:rnd(.8,2.4),v:rnd(20,55),p:rnd(0,6),vx:0,vy:0}))}
function apply(){
 cancelAnimationFrame(raf);play=false;drops=[];bits=[];pile=[];
 c.style.display=title.style.display=game.style.display=on?'':'none';board.style.display='none';
 flake.title=on?'Turn festive theme off':'Turn festive theme on';flake.setAttribute('aria-pressed',on);flake.style.opacity=on?1:.55;
 hud(); if(on){size();last=performance.now();raf=requestAnimationFrame(frame)}
}
flake.onclick=()=>{on=!on;save(KEY,on?'1':'0');apply()};
game.onclick=()=>{play=!play;drops=[];score=0;santa={x:-60,dir:1};const t=performance.now();nextDrop=t+700;nextFace=t+rnd(15000,30000);board.style.display=play?'':'none';hud()};

function snowOnBox(dt){
 const box=D.querySelector('[data-testid="stChatInput"]');
 if(!box){pile=[];title.style.left='50%';return}
 const r=box.getBoundingClientRect(),n=Math.max(1,Math.floor((r.width-24)/6));
 title.style.left=r.left+r.width/2+'px';
 if(pile.length!==n+1)pile=Array.from({length:n+1},()=>0);
 g.fillStyle='#f4f7ff';g.beginPath();g.moveTo(r.left+12,r.top+3);
 pile.forEach((h,i)=>{const x=r.left+12+i*6,max=11+4*Math.sin(i*.19)+2*Math.sin(i*.57);
  if(h>1.5&&Math.abs(m.x-x)<20&&m.y>r.top-30&&m.y<r.top+10){
   if(bits.length<150)bits.push({x,y:r.top-h/2,vx:rnd(-70,70),vy:rnd(-110,-20),life:1});h=0}
  else h=Math.min(max,h+dt*rnd(0,2.4));
  pile[i]=h;g.lineTo(x,r.top+2-h)});
 g.lineTo(r.left+12+n*6,r.top+3);g.fill();
}
function frame(t){
 const dt=Math.min(.05,Math.max(0,(t-last)/1000)),W=innerWidth,H=innerHeight;last=t;
 g.clearRect(0,0,W,H);g.fillStyle='#ffffffb0';
 for(const f of flakes){
  const dx=f.x-m.x,dy=f.y-m.y,d=Math.hypot(dx,dy);
  if(d<90&&d>0){const k=(90-d)*14*dt;f.vx+=dx/d*k;f.vy+=dy/d*k}
  f.vx*=.94;f.vy*=.94;f.x+=(f.vx+Math.sin(t/900+f.p)*12)*dt;f.y+=(f.v+f.vy)*dt;
  if(f.y>H+5){f.y=-5;f.x=rnd(0,W)} f.x=(f.x+W)%W;
  g.beginPath();g.arc(f.x,f.y,f.r,0,7);g.fill()}
 snowOnBox(dt);
 g.fillStyle='#fff';
 bits=bits.filter(b=>(b.life-=dt)>0);
 for(const b of bits){b.vy+=260*dt;b.x+=b.vx*dt;b.y+=b.vy*dt;g.globalAlpha=b.life;g.beginPath();g.arc(b.x,b.y,2.5,0,7);g.fill()}
 g.globalAlpha=1;
 if(play){
  g.textAlign='center';g.textBaseline='middle';
  santa.x+=santa.dir*130*dt;if(santa.x>W-40)santa.dir=-1;if(santa.x<40&&santa.dir<0)santa.dir=1;
  g.font='40px serif';g.fillText('🎅',santa.x,140);g.fillText('🛷',santa.x-santa.dir*36,152);
  const add=(k,v)=>drops.push({k,x:Math.max(30,Math.min(W-30,santa.x)),y:165,v});
  if(t>nextDrop){const p=Math.random();add(p<.65?'🎁':p<.77?'🎃':p<.88?'💀':'💣',rnd(90,160));nextDrop=t+rnd(600,1200)}
  if(t>nextFace){add('face',190);nextFace=t+rnd(20000,40000)}
  drops=drops.filter(o=>o.y<H+40);
  for(const o of drops){o.y+=o.v*dt;
   if(o.k==='face'&&face.complete&&face.naturalWidth){const s=56/Math.max(face.naturalWidth,face.naturalHeight),w=face.naturalWidth*s,h=face.naturalHeight*s;g.drawImage(face,o.x-w/2,o.y-h/2,w,h)}
   else{g.font='34px serif';g.fillText(o.k==='face'?'🌟':o.k,o.x,o.y)}}
 }
 raf=requestAnimationFrame(frame);
}
addEventListener('pointermove',e=>{m.x=e.clientX;m.y=e.clientY});
addEventListener('pointerup',e=>{if(e.pointerType!=='mouse')m.x=m.y=-999});
D.addEventListener('pointerdown',e=>{
 m.x=e.clientX;m.y=e.clientY;
 if(!on||!play||bar.contains(e.target))return;
 const i=drops.findIndex(o=>Math.hypot(o.x-m.x,o.y-m.y)<34);if(i<0)return;
 e.preventDefault();e.stopPropagation();
 const k=drops.splice(i,1)[0].k;
 if(k==='💣'){score=0;drops=[]} else score=Math.max(0,score+(k==='face'?50:k==='🎁'?10:-5));
 if(score>best){best=score;save(BEST,best)} hud();
},true);
addEventListener('resize',()=>{if(on)size()});
apply();
})();
"""


def render(run_page_script):
    face = ""
    if os.path.exists(_FACE):
        with open(_FACE, "rb") as fh:
            face = "data:image/png;base64," + base64.b64encode(fh.read()).decode()
    code = _JS.replace("__FACE__", json.dumps(face))
    # Run inside the main page (not the hidden iframe) so it survives reruns.
    run_page_script(
        "const d=window.parent.document;if(!window.parent.__pearlFest){"
        "const s=d.createElement('script');s.textContent=" + json.dumps(code) + ";"
        "d.head.appendChild(s);}"
    )
