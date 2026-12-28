'use client';
import { useMemo } from 'react';
import { airfoilPoints } from '@/lib/geometry';
import type { Design } from '@/lib/api';
export default function AirfoilVisual({ design, compact=false }: { design: Pick<Design,'m'|'p'|'t'>; compact?: boolean }) {
  const points = useMemo(()=>airfoilPoints(design),[design.m,design.p,design.t]);
  return <div className={`airfoil-visual ${compact ? 'compact' : ''}`}><div className="visual-caption"><span className="mini-dot"/> LIVE SECTION PROFILE <span className="visual-right">NACA 4-DIGIT</span></div><svg viewBox="0 0 900 485" role="img" aria-label={`Airfoil outline with ${(design.m*100).toFixed(1)} percent camber and ${(design.t*100).toFixed(1)} percent thickness`}>
    <defs><linearGradient id="foilfill" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#9af8d7" stopOpacity=".27"/><stop offset="1" stopColor="#7ab7ff" stopOpacity=".05"/></linearGradient><linearGradient id="foilstroke" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stopColor="#9af8d7"/><stop offset="1" stopColor="#70baff"/></linearGradient></defs>
    {[95,170,245,320,395].map(y=><line key={`h${y}`} x1="45" x2="855" y1={y} y2={y} stroke="#2a414a" strokeWidth="1" strokeDasharray={y===245?'5 7':'2 12'}/>)}
    {[48,248,448,648,848].map(x=><line key={`v${x}`} x1={x} x2={x} y1="74" y2="408" stroke="#223640" strokeWidth="1" strokeDasharray="2 12"/>)}
    <polygon points={points} fill="url(#foilfill)" stroke="url(#foilstroke)" strokeWidth="3"/>
    <circle cx="48" cy="245" r="5" fill="#93f0cc"/><circle cx="848" cy="245" r="4" fill="#82bdff"/>
    <text x="47" y="443" fill="#7594a1" fontSize="17" fontFamily="monospace">LEADING EDGE</text><text x="694" y="443" fill="#7594a1" fontSize="17" fontFamily="monospace">TRAILING EDGE</text>
  </svg><div className="visual-scale"><span>0.00 x/c</span><span>0.25</span><span>0.50</span><span>0.75</span><span>1.00 x/c</span></div></div>;
}
