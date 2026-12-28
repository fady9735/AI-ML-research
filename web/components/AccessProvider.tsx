'use client';
import { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { LockKeyhole, ArrowRight, LoaderCircle } from 'lucide-react';
import { api, Overview } from '@/lib/api';

type State = { token: string; overview: Overview | null; loading: boolean; locked: boolean; error: string; setAccess: (key: string) => void; refresh: () => Promise<void> };
const Context = createContext<State | null>(null);
export function useAccess() { const state = useContext(Context); if (!state) throw new Error('AccessProvider missing'); return state; }

export function AccessProvider({ children }: { children: React.ReactNode }) {
  const [token, setToken] = useState('');
  const [loaded, setLoaded] = useState(false);
  const [overview, setOverview] = useState<Overview | null>(null);
  const [loading, setLoading] = useState(true);
  const [locked, setLocked] = useState(false);
  const [error, setError] = useState('');
  const [draft, setDraft] = useState('');
  useEffect(() => { setToken(sessionStorage.getItem('airfoil-access-key') || ''); setLoaded(true); }, []);
  const refresh = useCallback(async () => {
    if (!loaded) return;
    setLoading(true);
    try { setOverview(await api<Overview>('/overview', token)); setLocked(false); setError(''); }
    catch (reason) { const e = reason as Error & { status?: number }; setError(e.message); setLocked(e.status === 401); }
    finally { setLoading(false); }
  }, [token, loaded]);
  useEffect(() => { void refresh(); }, [refresh]);
  function setAccess(key: string) { sessionStorage.setItem('airfoil-access-key', key); setToken(key); setDraft(''); }
  return <Context.Provider value={{ token, overview, loading, locked, error, setAccess, refresh }}>
    {loading && !overview ? <div className="center-message"><LoaderCircle className="spin" size={24}/><span>Opening research workspace…</span></div> :
     locked ? <div className="access-wrap"><div className="access-card"><div className="eyebrow">PRIVATE RESEARCH WORKSPACE</div><LockKeyhole size={36} color="var(--mint)"/><h1>Welcome to Airfoil Lab.</h1><p>Enter the access key configured for this research website. Your XFOIL jobs and models stay on this server.</p><form onSubmit={e => { e.preventDefault(); setAccess(draft.trim()); }}><input type="password" value={draft} onChange={e => setDraft(e.target.value)} placeholder="Access key" aria-label="Access key" autoComplete="off"/><button className="button primary" type="submit">Enter lab <ArrowRight size={17}/></button></form>{error && <small className="error-text">{error}</small>}</div></div> : children}
  </Context.Provider>;
}
