'use client';
import { useEffect, useState } from 'react';
import Link from 'next/link';
import { api, AircraftProfile, Requirements } from '@/lib/api';
import { useAccess } from './AccessProvider';

export function useAircraftProfiles() {
  const { token } = useAccess();
  const [profiles, setProfiles] = useState<AircraftProfile[]>([]);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    api<{profiles: AircraftProfile[]}>('/aircraft-profiles', token)
      .then(result => { if (active) { setProfiles(result.profiles); setError(''); } })
      .catch(e => { if (active) setError((e as Error).message); });
    return () => { active = false; };
  }, [token]);
  return { profiles, error };
}

export default function AircraftControls({profiles, value, onSelect, error = ''}: {
  profiles: AircraftProfile[]; value: string; onSelect: (profile: AircraftProfile) => void; error?: string;
}) {
  const profile = profiles.find(p => p.id === value);
  return <div className="aircraft-controls"><label className="select-group">Aircraft design profile
    <small>Applies a starting shape, study Reynolds number and section requirements</small>
    <select aria-label="Aircraft design profile" value={value} disabled={!profiles.length}
      onChange={e => { const next = profiles.find(p => p.id === e.target.value); if (next) onSelect(next); }}>
      {!profiles.length && <option value="research">Loading profiles…</option>}
      {profiles.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
    </select></label>
    {profile && <><p>{profile.purpose}</p><p className="scientific-note">{profile.limitation}</p>
      <Link className="text-button" href="/aircraft">Aircraft assumptions and mission calculator →</Link></>}
    {error && <p role="alert">{error}</p>}
  </div>;
}

export function RequirementInputs({value, onChange}: {value: Requirements; onChange: (v: Requirements) => void}) {
  return <div className="mini-form"><label>Minimum section lift CL
    <input aria-label="Minimum section lift CL" type="number" min="0.01" max="2" step="0.05"
      value={value.min_cl} onChange={e => onChange({...value, min_cl: Number(e.target.value)})}/></label>
    <label>Minimum thickness (% chord)<input aria-label="Minimum thickness percent" type="number" min="8" max="17.9" step="0.1"
      value={Number((value.min_thickness * 100).toFixed(1))} onChange={e => onChange({...value, min_thickness: Number(e.target.value) / 100})}/></label>
    <label className="checkbox-row"><input type="checkbox" checked={value.max_abs_cm !== null}
      onChange={e => onChange({...value, max_abs_cm: e.target.checked ? .1 : null})}/> Limit absolute pitching moment</label>
    {value.max_abs_cm !== null && <label>Maximum |CM|<input aria-label="Maximum absolute CM" type="number" min="0.001" max="1" step="0.01"
      value={value.max_abs_cm} onChange={e => onChange({...value, max_abs_cm: Number(e.target.value)})}/></label>}
    <small>Research assumptions you can edit. Thickness is a geometric requirement, not a structural strength calculation.</small>
  </div>;
}

export function meetsRequirements(c: {CL: number; CD: number; CM: number}, thickness: number, r: Requirements) {
  return c.CL >= r.min_cl && c.CD > 0 && thickness >= r.min_thickness
    && (r.max_abs_cm === null || Math.abs(c.CM) <= r.max_abs_cm);
}
