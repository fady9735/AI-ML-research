'use client';
import { useEffect, useRef, useState } from 'react';
import { Move, RotateCcw } from 'lucide-react';
import { WingDesign, WingGeometry } from '@/lib/wing';

export default function WingViewer({geometry,design,pending}:{geometry:WingGeometry|null;design:WingDesign;pending:boolean}) {
 const canvas=useRef<HTMLCanvasElement>(null);
 const orientation=useRef({yaw:-.4,pitch:1.0,zoom:1});
 const [revision,redraw]=useState(0);
 const dragging=useRef<{x:number;y:number}|null>(null);
 const view=(yaw:number,pitch:number,zoom=1)=>{orientation.current={yaw,pitch,zoom};redraw(n=>n+1);};
 useEffect(()=>{
  const element=canvas.current;if(!element)return;
  const draw=()=>{
   const rect=element.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2);
   element.width=rect.width*dpr;element.height=rect.height*dpr;
   const ctx=element.getContext('2d');if(!ctx)return;ctx.scale(dpr,dpr);
   const w=rect.width,h=rect.height;ctx.clearRect(0,0,w,h);
   const gradient=ctx.createRadialGradient(w*.52,h*.45,10,w*.52,h*.45,w*.7);
   gradient.addColorStop(0,'#183c40');gradient.addColorStop(1,'#08171f');ctx.fillStyle=gradient;ctx.fillRect(0,0,w,h);
   const {yaw,pitch,zoom}=orientation.current,scale=w*.79/design.span*zoom;
   function project(p:number[]) {const x=p[1],y=p[0]-.25*design.root_chord,z=p[2];const xx=Math.cos(yaw)*x-Math.sin(yaw)*y,yy=Math.sin(yaw)*x+Math.cos(yaw)*y;const depth=yy*Math.cos(pitch)+z*Math.sin(pitch),factor=1/(1-depth/(design.span*3));return [w/2+xx*scale*factor,h*.52+(yy*Math.sin(pitch)-z*Math.cos(pitch))*scale*factor,depth];}
   const path=(points:number[][],close=false)=>{ctx.beginPath();points.forEach((p,i)=>{if(!i)ctx.moveTo(p[0],p[1]);else ctx.lineTo(p[0],p[1]);});if(close)ctx.closePath();};
   ctx.lineWidth=1;ctx.strokeStyle='#8ac4b710';const step=design.span/8;
   for(let i=-8;i<=8;i++){path([project([i*step,-design.span,-.14]),project([i*step,design.span,-.14])]);ctx.stroke();path([project([-design.span,i*step,-.14]),project([design.span,i*step,-.14])]);ctx.stroke();}
   if(!geometry)return;
   const vertices=geometry.vertices.map(project);
   const ordered=geometry.faces.map(face=>({face,depth:face.reduce((s,i)=>s+vertices[i][2],0)/3})).sort((a,b)=>a.depth-b.depth);
   for(const {face} of ordered){const [a,b,c]=face.map(i=>geometry.vertices[i]);const u=b.map((v,i)=>v-a[i]),v=c.map((n,i)=>n-a[i]);const normal=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];const length=Math.hypot(...normal);const light=length?Math.abs((normal[0]*.3+normal[1]*.15+normal[2]*.9)/length):.5;ctx.fillStyle=`rgb(${Math.round(48+light*66)},${Math.round(109+light*89)},${Math.round(111+light*67)})`;path(face.map(i=>vertices[i]),true);ctx.fill();ctx.strokeStyle=ctx.fillStyle;ctx.lineWidth=.4;ctx.stroke();}
   ctx.strokeStyle='#d5fff147';ctx.lineWidth=.65;geometry.sections.forEach(ring=>{path(ring.map(project),true);ctx.stroke();});
   ctx.font='10px DMSans, sans-serif';ctx.fillStyle='#8db4b7';ctx.fillText('METRES · TRUE SECTION THICKNESS',22,h-21);
   const axes=[{p:[.12,0,0],label:'X',color:'#ffaaaa'},{p:[0,.12,0],label:'Y',color:'#a4e9c7'},{p:[0,0,.12],label:'Z',color:'#91bdff'}];const origin=project([0,0,0]);for(const axis of axes){const target=project(axis.p),length=Math.hypot(target[0]-origin[0],target[1]-origin[1])||1;const dx=(target[0]-origin[0])/length*23,dy=(target[1]-origin[1])/length*23;ctx.strokeStyle=axis.color;ctx.fillStyle=axis.color;ctx.lineWidth=1.5;path([[w-46,h-39],[w-46+dx,h-39+dy]]);ctx.stroke();ctx.fillText(axis.label,w-49+dx,h-42+dy);}
   ctx.strokeStyle='#9df4d0';ctx.lineWidth=1.5;path([project([-.12,0,0]),project([-.32,0,0])]);ctx.stroke();ctx.fillText('FLOW →',w/2-24,32);
  };
  draw();const observer=new ResizeObserver(draw);observer.observe(element);return()=>observer.disconnect();
 },[geometry,design,revision]);
 return <div className="wing-viewer"><div className="wing-viewer-top"><div><span className="wing-label">LIVE GEOMETRY</span><strong>Symmetric wing / NACA sections</strong></div><span className="badge blue">3D BRANCH</span></div><canvas ref={canvas} role="img" aria-label="Interactive three-dimensional wing. Drag to rotate, scroll to zoom; arrow keys rotate." tabIndex={0} onPointerDown={e=>{e.currentTarget.setPointerCapture(e.pointerId);dragging.current={x:e.clientX,y:e.clientY};}} onPointerMove={e=>{if(!dragging.current)return;orientation.current.yaw+=(e.clientX-dragging.current.x)*.006;orientation.current.pitch=Math.max(-.5,Math.min(1.5,orientation.current.pitch+(e.clientY-dragging.current.y)*.006));dragging.current={x:e.clientX,y:e.clientY};redraw(n=>n+1);}} onPointerUp={()=>{dragging.current=null;}} onPointerCancel={()=>{dragging.current=null;}} onKeyDown={e=>{if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return;e.preventDefault();orientation.current.yaw+=(e.key==='ArrowLeft'?-.1:e.key==='ArrowRight'?.1:0);orientation.current.pitch=Math.max(-.5,Math.min(1.5,orientation.current.pitch+(e.key==='ArrowUp'?.1:e.key==='ArrowDown'?-.1:0)));redraw(n=>n+1);}}/>{pending&&<div className="wing-viewer-updating">Updating shape…</div>}<div className="wing-viewer-bottom"><span><Move size={13}/> Drag to orbit</span><div><button onClick={()=>view(-.4,1.0)}>Perspective</button><button onClick={()=>view(0,Math.PI/2)}>Top</button><button onClick={()=>view(Math.PI/2,0,3)}>Section</button><button aria-label="Zoom out" onClick={()=>{orientation.current.zoom=Math.max(.5,orientation.current.zoom-.15);redraw(n=>n+1);}}>−</button><button aria-label="Zoom in" onClick={()=>{orientation.current.zoom=Math.min(4,orientation.current.zoom+.15);redraw(n=>n+1);}}>+</button><button aria-label="Reset camera" onClick={()=>view(-.4,1.0)}><RotateCcw size={13}/></button></div></div></div>;
}
