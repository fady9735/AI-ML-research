'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Box, Activity, ArrowUpRight, BookOpenText, ChartNoAxesCombined, FlaskConical, Gauge, Plane, Wind } from 'lucide-react';
import { AccessProvider, useAccess } from './AccessProvider';

const links = [
  { href: '/wing', label: '3D wing lab', icon: Box },
  { href: '/', label: 'Overview', icon: Gauge },
  { href: '/lab', label: 'Design lab', icon: Wind },
  { href: '/aircraft', label: 'Aircraft profiles', icon: Plane },
  { href: '/runs', label: 'Runs & data', icon: Activity },
  { href: '/reference', label: 'Field guide', icon: BookOpenText },
];
function Shell({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  const { overview, setAccess } = useAccess();
  return <div className="app-shell">
    <aside className="sidebar">
      <Link className="brand" href="/"><span className="brand-mark"><Wind size={23}/></span><span><strong>airfoil<span className="mint">lab</span></strong><small>3D RESEARCH BRANCH</small></span></Link>
      <div className="side-label">WORKSPACE</div>
      <nav className="side-nav" aria-label="Main navigation">{links.map(item => <Link key={item.href} href={item.href} className={`nav-item ${path === item.href ? 'active' : ''}`}><item.icon size={18}/><span>{item.label}</span>{path === item.href && <span className="nav-dot"/>}</Link>)}</nav>
      <div className="sidebar-bottom"><div className="side-status"><span className={`status-dot ${overview?.solver_ready ? '' : 'warn'}`}/><span>XFOIL {overview?.solver_ready ? 'available' : 'unavailable'}</span></div><p>2D sections · 3D wings.<br/>Exploratory low-speed analysis.</p><a href="https://github.com/tnt197/airfoil-ml-optimization" target="_blank" rel="noopener noreferrer">Project on GitHub <ArrowUpRight size={14}/></a></div>
    </aside>
    <div className="main-wrap"><header className="topbar"><div className="mobile-brand"><Wind size={18}/> airfoil<span>lab</span></div><div className="topbar-right"><div className="live-pill"><span className="live-dot"/> {overview?.access_role === 'viewer' ? 'VISITOR VIEW' : 'LIVE WORKSPACE'}</div>{overview?.access_role === 'viewer' && <button className="text-button" onClick={() => setAccess('')}>Change key</button>}<div className="topbar-sep"/><FlaskConical size={17}/><span className="topbar-meta">OPENAEROSTRUCT · XFOIL · ML</span></div></header><main>{children}</main><footer className="footer"><span>Airfoil Lab · Exploratory aerodynamics</span><span>Built for the research workflow <ChartNoAxesCombined size={15}/></span></footer></div>
    <nav className="mobile-nav" aria-label="Mobile navigation">{links.map(item => <Link key={item.href} href={item.href} className={path === item.href ? 'active' : ''}><item.icon size={19}/><span>{item.label}</span></Link>)}</nav>
  </div>;
}
export default function SiteShell({ children }: { children: React.ReactNode }) { return <AccessProvider><Shell>{children}</Shell></AccessProvider>; }
