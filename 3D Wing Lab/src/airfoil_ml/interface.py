"""Shared presentation layer. Fonts are bundled locally; no external font requests."""
import base64
from functools import lru_cache
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from .geometry import coordinates, Airfoil

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def stylesheet():
    fonts = ''
    for family, filename in [('Space Grotesk', 'SpaceGrotesk.ttf'), ('DM Sans', 'DMSans.ttf')]:
        path = ROOT / 'assets/fonts' / filename
        if path.exists():
            encoded = base64.b64encode(path.read_bytes()).decode()
            fonts += f'@font-face{{font-family:"{family}";src:url(data:font/ttf;base64,{encoded}) format("truetype");font-weight:100 900;font-display:swap;}}'
    return fonts + '''
    :root {color-scheme:dark; --ink:#edf4f6; --muted:#a0b3bd; --line:#24333d; --mint:#89f0c8;}
    html, body, [data-testid="stAppViewContainer"], .stApp {background:#0a1118;color:var(--ink);font-family:'DM Sans',sans-serif;}
    [data-testid="stHeader"] {background:rgba(10,17,24,.94);}
    [data-testid="stMainBlockContainer"] {max-width:1440px;padding-top:2.4rem;padding-bottom:4rem;}
    h1,h2,h3,h4,[data-testid="stMetricValue"] {font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.045em;}
    h1 {font-size:clamp(2.5rem,5vw,4.2rem)!important;font-weight:600!important;line-height:1.06!important;}
    h2 {font-size:1.65rem!important;font-weight:500!important;}
    h3 {font-size:1.1rem!important;}
    p,li,label,input,button {font-family:'DM Sans',sans-serif;}
    [data-testid="stCaptionContainer"] {color:#a0b3bd!important;line-height:1.65;}
    [data-testid="stSidebar"] {background:#0e1821;border-right:1px solid var(--line);}
    [data-testid="stSidebarNav"] {border-bottom:1px solid var(--line);padding-bottom:1rem;}
    [data-testid="stSidebar"] h2 {font-size:1.05rem!important;letter-spacing:-.02em;}
    [data-testid="stSidebar"] p {font-size:.88rem;}
    .lab-brand {display:flex;align-items:center;gap:12px;margin:0 0 28px;}
    .lab-mark {width:38px;height:38px;display:grid;place-items:center;background:#89f0c8;color:#0a1716;border-radius:11px;font-family:'Space Grotesk';font-weight:700;font-size:22px;}
    .lab-wordmark {font-family:'Space Grotesk';font-size:20px;letter-spacing:-.04em;}
    .lab-wordmark small {display:block;font-family:'DM Sans';font-size:10px;letter-spacing:.2em;color:#94aab6;margin-top:3px;}
    .lab-eyebrow {color:#89f0c8;font-size:11px;letter-spacing:.18em;font-weight:700;text-transform:uppercase;margin-bottom:16px;}
    .lab-hero {display:grid;grid-template-columns:1.4fr 1fr;gap:24px;align-items:center;padding:12px 0 22px;}
    .lab-hero h1 {margin:0 0 18px!important;padding:0!important;}
    .lab-hero p {color:#9db2bf;max-width:560px;font-size:1rem;line-height:1.7;margin:0;}
    .lab-hero svg {width:100%;height:auto;max-height:200px;}
    .lab-tag {display:inline-flex;align-items:center;gap:7px;color:#a6bebd;font:11px 'DM Sans';letter-spacing:.08em;padding:7px 11px;border:1px solid #304047;border-radius:99px;margin-top:20px;}
    .lab-tag::before {content:'';width:6px;height:6px;background:#89f0c8;border-radius:50%;}
    .lab-stats {display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:10px 0 26px;}
    .lab-stat {background:#111e28;border:1px solid #24333d;border-radius:14px;padding:18px 22px;}
    .lab-stat-label {color:#90a9b8;text-transform:uppercase;font-size:10px;letter-spacing:.13em;margin-bottom:8px;}
    .lab-stat-value {font-family:'Space Grotesk';font-size:26px;letter-spacing:-.035em;color:#edf4f6;}
    .lab-stat-note {font-size:11px;color:#94aab6;margin-top:5px;}
    [role="tablist"] {gap:6px;background:#101b24;padding:6px;border:1px solid #24333d;border-radius:12px;border-bottom:1px solid #24333d;}
    [role="tab"] {height:44px;padding:0 22px;border-radius:8px;font-family:'Space Grotesk'!important;font-size:14px;color:#99adb9;}
    [role="tab"][aria-selected="true"] {color:#0b1715!important;background:#89f0c8;}
    [data-baseweb="tab-highlight"],[data-baseweb="tab-border"],.react-aria-SelectionIndicator {display:none;}
    [role="tabpanel"] {padding-top:28px;}
    [data-testid="stVerticalBlockBorderWrapper"]>div {border-color:#24333d!important;border-radius:14px!important;}
    [data-testid="stMetric"] {background:#111e28;border:1px solid #2b3d47;border-radius:12px;padding:18px;}
    [data-testid="stMetricLabel"] {color:#a0b3bd;font-size:12px;}
    [data-testid="stMetricValue"] {color:#89f0c8;font-size:clamp(1.35rem,2.5vw,2.1rem);}
    .stButton button,.stDownloadButton button {border-radius:9px;min-height:44px;border-color:#334650;font-weight:600;transition:background .15s,border-color .15s;}
    .stButton button:hover,.stDownloadButton button:hover {border-color:#89f0c8;color:#89f0c8;}
    .stButton button[kind="primary"] {background:#89f0c8;color:#081510;border-color:#89f0c8;}
    .stButton button[kind="primary"]:hover {background:#b7ffe1;color:#081510;}
    button:focus-visible,a:focus-visible,input:focus-visible {outline:2px solid #89f0c8!important;outline-offset:3px;}
    [data-testid="stExpander"] {background:#101c26;border:1px solid #24333d;border-radius:12px;}
    [data-testid="stAlert"] {border-radius:10px;border:1px solid #2b404d;}
    [data-testid="stMarkdownContainer"] table {font-size:.9rem;border-color:#2b3d47;}
    [data-testid="stMarkdownContainer"] th {background:#172935;color:#d7e9f1;}
    [data-testid="stMarkdownContainer"] td {border-color:#2b3d47;line-height:1.7;}
    a {color:#89f0c8;}
    .lab-rule {height:1px;background:linear-gradient(90deg,#89f0c8,#24333d 40%,transparent);margin:22px 0;}
    .lab-panel-label {color:#a7c0cc;font-size:10px;letter-spacing:.17em;text-transform:uppercase;margin:0 0 12px;}
    @media(max-width:700px) {
      [data-testid="stMainBlockContainer"] {padding:1.4rem 1rem 3rem;}
      .lab-hero {grid-template-columns:1fr;gap:8px;}.lab-hero svg {max-height:120px;}
      .lab-stat {padding:12px;}.lab-stat-value {font-size:21px;}.lab-stats {gap:6px;}
      [role="tab"] {padding:0 12px;font-size:12px;}
    }
    '''


def theme():
    st.markdown('<style>' + stylesheet() + '</style>', unsafe_allow_html=True)


def brand():
    st.markdown('<div class="lab-brand"><div class="lab-mark">a</div><div class="lab-wordmark">airfoil lab<small>RESEARCH WORKSPACE</small></div></div>', unsafe_allow_html=True)


def hero(reference=False):
    if reference:
        eyebrow, title, description = 'THE FIELD GUIDE', 'Understand the science.', 'From your first airfoil to the details behind every coefficient. Explore the concepts, equations and data that power your research.'
    else:
        eyebrow, title, description = 'AIRFOIL DESIGN · MACHINE LEARNING', 'Shape the flow.', 'Explore a cross-section. Learn its behaviour. Discover a better design—with machine learning and XFOIL working together.'
    xy = coordinates(Airfoil())
    points = ' '.join(f'{40+float(x)*400:.1f},{100-float(y)*420:.1f}' for x,y in xy)
    lines = ''.join(f'<path d="M10 {v} C150 {v-25},300 {v-25},475 {v}"/>' for v in [25,45,155,180])
    svg = f'<svg viewBox="0 0 490 210" role="img" aria-label="NACA 2412 airfoil outline with decorative flow lines"><g fill="none" stroke="#28414d" stroke-width="1">{lines}</g><path d="M10 100H480" stroke="#334b56" stroke-dasharray="3 7"/><polygon points="{points}" fill="#153a3a" stroke="#89f0c8" stroke-width="1.5"/><text x="40" y="207" fill="#86a1af" font-size="10" font-family="monospace">NACA 2412 / NORMALISED SECTION</text></svg>'
    st.markdown(f'<div class="lab-hero"><div><div class="lab-eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p><span class="lab-tag">2D RESEARCH · NOT FLIGHT VALIDATION</span></div>{svg}</div>', unsafe_allow_html=True)


def stats(items):
    cards = ''.join(f'<div class="lab-stat"><div class="lab-stat-label">{escape(label)}</div><div class="lab-stat-value">{escape(str(value))}</div><div class="lab-stat-note">{escape(note)}</div></div>' for label,value,note in items)
    st.markdown('<div class="lab-stats">'+cards+'</div>', unsafe_allow_html=True)


def panel_label(text):
    st.markdown(f'<div class="lab-panel-label">{escape(text)}</div>', unsafe_allow_html=True)


def airfoil_plot(shape):
    xy=coordinates(shape)
    fig, ax=plt.subplots(figsize=(10,3.7),facecolor='#101c26')
    ax.set_facecolor('#101c26')
    ax.fill(xy[:,0],xy[:,1],color='#89f0c8',alpha=.13)
    ax.plot(xy[:,0],xy[:,1],color='#89f0c8',lw=2)
    ax.axhline(0,color='#617c8b',lw=.8,ls=(0,(3,5)))
    ax.set(aspect='equal',xlim=(-.05,1.05),ylim=(-.16,.2),xlabel='x / chord',ylabel='y / chord')
    ax.grid(color='#233540',lw=.5,alpha=.8)
    ax.tick_params(colors='#9db5c2',labelsize=9)
    ax.xaxis.label.set_color('#9db5c2');ax.yaxis.label.set_color('#9db5c2')
    for spine in ax.spines.values(): spine.set_color('#2a3d48')
    fig.tight_layout()
    return fig


def _dark_axes(axes):
    for ax in np.asarray(axes).ravel():
        ax.set_facecolor('#101c26')
        ax.tick_params(colors='#a4bac6',labelsize=9)
        ax.xaxis.label.set_color('#a4bac6');ax.yaxis.label.set_color('#a4bac6')
        ax.title.set_color('#edf4f6')
        for spine in ax.spines.values(): spine.set_color('#2a3d48')


def error_plot(report):
    fig, axes = plt.subplots(1,3,figsize=(11,3.4),facecolor='#101c26',constrained_layout=True)
    for ax, name in zip(axes,['CL','CD','CM']):
        values=[report['test'][name]['mae'],report['test'][name]['rmse']]
        ax.bar(['MAE','RMSE'],values,color=['#89f0c8','#81b9ff'],width=.45)
        ax.set(title=name,ylabel='Coefficient error')
        ax.grid(axis='y',color='#253844',alpha=.5)
        ax.set_axisbelow(True)
    _dark_axes(axes)
    return fig


def verification_plot(report):
    fig, axes=plt.subplots(1,2,figsize=(11,3.5),facecolor='#101c26',constrained_layout=True)
    for shape,label,color in [(Airfoil(),'NACA 2412','#81b9ff'),(Airfoil(*report['winner']['design'][:3]),'Checked candidate','#89f0c8')]:
        xy=coordinates(shape)
        axes[0].plot(xy[:,0],xy[:,1],label=label,color=color,lw=1.6)
    axes[0].set(aspect='equal',xlabel='x / chord',ylabel='y / chord',title='Reference vs candidate')
    axes[0].legend(facecolor='#14232d',edgecolor='#2a3d48',labelcolor='#cbdce5',fontsize=8)
    feasible=[v for v in report['verified_candidates'] if v['feasible']]
    x=[v['predicted']['CL/CD'] for v in feasible];y=[v['CL/CD'] for v in feasible]
    axes[1].scatter(x,y,c='#89f0c8',s=25)
    low,high=min(x+y),max(x+y)
    axes[1].plot([low,high],[low,high],ls='--',color='#647e8f',lw=1)
    axes[1].set(xlabel='Predicted lift / drag',ylabel='XFOIL lift / drag',title='Prediction vs verification')
    _dark_axes(axes)
    return fig
