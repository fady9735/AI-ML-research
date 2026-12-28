"""Real solver mesh check; no claim of experimental or flight validation."""
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from airfoil_ml.wing.geometry import Wing
from airfoil_ml.wing.analysis import analyse

root=Path(__file__).resolve().parents[1]
reports=[]
with threadpool_limits(limits=1):
    for span,chord in [(8,2),(16,4),(32,8)]:
        result=analyse(Wing(),model_path=root/'results/model.joblib',span_panels=span,chord_panels=chord)
        reports.append(result)
path=root/'results/wing/mesh-check.json'
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(reports,indent=2,allow_nan=False))
for r in reports:
    print(r['mesh'],r['coefficients'],f"{r['elapsed_seconds']:.2f} s")
