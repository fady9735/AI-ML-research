'use client';
import Link from 'next/link';
import { ArrowRight, ArrowUpRight, Activity, Atom, BookOpenText, CircleCheck, Database, FlaskConical, Radar, Wind } from 'lucide-react';
import AirfoilVisual from '@/components/AirfoilVisual';
import { useAccess } from '@/components/AccessProvider';
import { DEFAULT_DESIGN, formatNumber } from '@/lib/api';
const steps = [
  {n:'01',title:'Explore a shape',text:'Move camber, thickness and flow controls. See the section change instantly.',href:'/lab',icon:Wind},
  {n:'02',title:'Build a dataset',text:'Run MIT XFOIL across a repeatable grid and keep every solver record.',href:'/runs',icon:Database},
  {n:'03',title:'Train a surrogate',text:'Compare regression models with airfoils held out by geometry.',href:'/runs',icon:Atom},
  {n:'04',title:'Find & verify',text:'Search for a promising design, then check it with fresh XFOIL runs.',href:'/runs',icon:Radar},
];
export default function Home() {
  const { overview, error, refresh } = useAccess();
  return <div className="page-stack"><div className="notice"><span aria-hidden="true">↗</span><span>You are in the independent 3D branch. Explore wing geometry and aerodynamics in the new <Link className="text-link" href="/wing">3D wing lab →</Link>.</span></div><div className="eyebrow"><span className="line"/> THE AERODYNAMIC RESEARCH WORKSPACE</div>
    <section className="home-hero"><div className="hero-copy"><div className="hero-kicker"><span className="glow-dot"/> FROM IDEA TO VERIFIED DESIGN</div><h1>Shape the future<br/><em>of flight.</em></h1><p>Explore airfoil geometry, learn its aerodynamic behaviour, and discover better designs with machine learning and MIT XFOIL.</p><div className="hero-actions"><Link className="button primary" href="/lab">Open the design lab <ArrowRight size={18}/></Link><Link className="button ghost" href="/reference">Explore the field guide <ArrowUpRight size={17}/></Link></div><div className="hero-foot"><FlaskConical size={15}/> 2D research · XFOIL verified checks · not flight validation</div></div><div className="hero-art"><div className="orb orb-one"/><div className="orb orb-two"/><AirfoilVisual design={DEFAULT_DESIGN} compact/><div className="floating-data"><span>SECTION / 001</span><strong>NACA 2412</strong><small>CAMBER 2% · THICKNESS 12%</small></div></div></section>
    {error && <div className="notice error">Could not load the workspace: {error} <button onClick={()=>void refresh()}>Retry</button></div>}
    <section className="stat-grid" aria-label="Research status"><div className="stat-card"><div className="stat-top"><Database size={18}/> DATA POINTS</div><strong>{formatNumber(overview?.dataset.successful || 0,0)}</strong><span>Converged XFOIL evaluations</span></div><div className="stat-card"><div className="stat-top"><Atom size={18}/> ML SURROGATE</div><strong className="stat-word">{overview?.model.ready ? 'Ready' : 'Awaiting data'}</strong><span>{overview?.model.selected || 'Train your first model'}</span></div><div className="stat-card"><div className="stat-top"><Activity size={18}/> SOLVER STATUS</div><strong className="stat-word">{overview?.solver_ready ? 'Online' : 'Offline'}</strong><span>MIT XFOIL engine</span></div></section>
    <section className="section-heading"><div><div className="eyebrow">THE RESEARCH PROCESS</div><h2>Four steps. One clear path.</h2><p>Each step connects to the project’s original research plan.</p></div><Link href="/runs" className="text-link">View all runs <ArrowUpRight size={16}/></Link></section>
    <section className="workflow-grid">{steps.map(step=><Link className="workflow-card" href={step.href} key={step.n}><div className="workflow-top"><span>{step.n} / WORKFLOW</span><step.icon size={22}/></div><h3>{step.title}</h3><p>{step.text}</p><span className="card-arrow"><ArrowUpRight size={19}/></span></Link>)}</section>
    <section className="insight-banner"><div className="insight-icon"><BookOpenText size={25}/></div><div><span className="eyebrow">NEW TO AIRFOILS?</span><h3>Every coefficient has a story.</h3><p>Our field guide explains camber, Reynolds number, lift, drag, model error and every saved data field.</p></div><Link className="button secondary" href="/reference">Read the guide <ArrowRight size={17}/></Link></section>
    <div className="page-note"><CircleCheck size={16}/> The original Streamlit app and research documents are preserved in this repository.</div>
  </div>;
}
