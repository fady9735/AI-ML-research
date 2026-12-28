'use client';
import { useState } from 'react';
import Link from 'next/link';
import { Info, Plane, CircleAlert, LoaderCircle } from 'lucide-react';
import AircraftControls, { useAircraftProfiles } from '@/components/AircraftControls';
import { useAccess } from '@/components/AccessProvider';
import { api } from '@/lib/api';

type Mission = {mass_kg:number;wing_area_m2:number;speed_m_s:number;chord_m:number;density_kg_m3:number;dynamic_viscosity_pa_s:number;speed_of_sound_m_s:number;load_factor:number};
type Assessment = {dynamic_pressure_pa:number;required_wing_cl:number;reynolds:number;mach:number;within_engine_envelope:boolean;limitations:string[];note:string};
const fields: {key:keyof Mission;label:string;step:string;help:string}[] = [
 {key:'mass_kg',label:'Aircraft mass (kg)',step:'1',help:'Total mass at the flight point, including payload'},
 {key:'wing_area_m2',label:'Wing planform area (m²)',step:'.1',help:'Area of both wings viewed from above'},
 {key:'speed_m_s',label:'True airspeed (m/s)',step:'.01',help:'Speed through the air, not ground speed'},
 {key:'chord_m',label:'Representative section chord (m)',step:'.01',help:'Leading-edge to trailing-edge length at the section'},
 {key:'load_factor',label:'Load factor n',step:'.1',help:'1 for steady level flight; higher values increase lift demand'},
 {key:'density_kg_m3',label:'Air density (kg/m³)',step:'.001',help:'Enter the density for your altitude and atmosphere'},
 {key:'dynamic_viscosity_pa_s',label:'Dynamic viscosity (Pa·s)',step:'.000001',help:'Air viscosity for your temperature'},
 {key:'speed_of_sound_m_s',label:'Speed of sound (m/s)',step:'.1',help:'Needed to calculate Mach number'},
];
export default function Aircraft() {
 const {token}=useAccess();
 const {profiles,error:profileError}=useAircraftProfiles();
 const [profile,setProfile]=useState('research');
 const [inputs,setInputs]=useState<Mission>({mass_kg:600,wing_area_m2:12,speed_m_s:34.03,chord_m:.22,density_kg_m3:1.225,dynamic_viscosity_pa_s:1.789e-5,speed_of_sound_m_s:340.3,load_factor:1});
 const [result,setResult]=useState<Assessment|null>(null);
 const [busy,setBusy]=useState(false);
 const [error,setError]=useState('');
 const selected=profiles.find(p=>p.id===profile);
 async function assess(e:React.FormEvent<HTMLFormElement>){e.preventDefault();setBusy(true);setError('');setResult(null);try{setResult(await api<Assessment>('/mission',token,{method:'POST',body:JSON.stringify(inputs)}));}catch(e){setError((e as Error).message);}finally{setBusy(false);}}
 return <div className="page-stack"><div className="eyebrow"><Plane size={16}/> AIRCRAFT DESIGN CONTEXT</div><div className="page-intro"><div><h1>Start with<br/><em>the mission.</em></h1><p>Explore cargo, airliner, fighter, glider and light-aircraft section studies. Calculate flight requirements separately to understand what the current model can represent.</p></div></div>
 <section className="control-panel aircraft-panel"><AircraftControls profiles={profiles} value={profile} error={profileError} onSelect={p=>setProfile(p.id)}/>{selected&&<div><h3>Provisional section study settings</h3><div className="mission-stats"><div><span>STUDY REYNOLDS</span><strong>{selected.design.reynolds.toLocaleString()}</strong></div><div><span>MINIMUM CL</span><strong>{selected.requirements.min_cl}</strong></div><div><span>MINIMUM THICKNESS</span><strong>{(selected.requirements.min_thickness*100).toFixed(0)}%</strong></div><div><span>MAXIMUM |CM|</span><strong>{selected.requirements.max_abs_cm??'Unlimited'}</strong></div></div><p>All presets maximise section lift / drag at Mach 0.1. These starting assumptions are editable and are not verified specifications for these aircraft classes.</p><div className="action-buttons"><Link className="button primary" href="/lab">Explore a section</Link><Link className="button outline" href="/runs">Configure a design search</Link></div><p className="control-footnote">Choose the same profile on the design lab or search page to apply it there.</p></div>}</section>
 <section className="control-panel"><h2>Calculate real flight requirements.</h2><p>Enter SI units. The example represents an illustrative light aircraft; the small representative chord keeps Reynolds within the starter engine range. It is not a complete wing model. Atmospheric properties are inputs, not an altitude model.</p><form onSubmit={assess}><div className="mission-form">{fields.map(f=><label className="select-group" key={f.key}>{f.label}<small>{f.help}</small><input type="number" required min="0.000000001" step="any" value={inputs[f.key]} disabled={busy} onChange={e=>{setInputs(v=>({...v,[f.key]:Number(e.target.value)}));setResult(null);}}/></label>)}</div><button className="button primary" disabled={busy}>{busy?<LoaderCircle size={16} className="spin"/>:<Plane size={16}/>} Calculate requirements</button></form></section>
 {error&&<div className="notice error" role="alert"><CircleAlert size={18}/>{error}</div>}
 {result&&<section className="result-panel"><h2>Mission calculation</h2><div className="mission-stats">{[['Required wing CL',result.required_wing_cl.toFixed(3)],['Reynolds number',result.reynolds.toLocaleString(undefined,{maximumFractionDigits:0})],['Mach number',result.mach.toFixed(4)],['Dynamic pressure',`${result.dynamic_pressure_pa.toFixed(1)} Pa`]].map(([label,value])=><div key={label}><span>{label}</span><strong>{value}</strong></div>)}</div><div className={`notice ${result.within_engine_envelope?'':'error'}`}><Info size={18}/><span>{result.within_engine_envelope?'These flow conditions fall within the starter engine envelope. Check model training coverage before using them.':'These mission conditions are outside the current modelling envelope. No surrogate or XFOIL aircraft prediction has been made.'}</span></div>{result.limitations.length>0&&<ul>{result.limitations.map(reason=><li key={reason}>{reason}</li>)}</ul>}<p>{result.note}</p><p className="scientific-note">If using wing CL as a preliminary section target, transfer it explicitly into the search requirements and verify the assumption using a three-dimensional wing model. This calculator never clips or substitutes mission conditions.</p></section>}
 <div className="page-note"><Info size={16}/> Full aircraft performance, induced drag, stability, propulsion, structural loads and high-speed compressible flow require additional models.</div></div>;
}
