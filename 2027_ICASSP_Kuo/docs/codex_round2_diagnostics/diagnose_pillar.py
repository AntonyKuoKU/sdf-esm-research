"""Pillar low-loss reference and discretisation checks; no eigenvalue claim."""
from pathlib import Path
import dataclasses, json, sys, time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code_release'))
import method_b_esm as b, method_b_anyroom as A, fem_gt
from geometry_sdf import SDFGeometry
from corner_basis import solve_esm_aug, corner_bases_from_sdf
R=A.ROOMS['pillar']; geo=SDFGeometry(R['sdf'](),R['bbox'])
cfg=dataclasses.replace(b.Config(),loss=.001,use_obs_rows=False,known_strength=True,es_spacing_frac=1/4,col_spacing_frac=1/5,compute_cond=True)
pts,_,inside=geo.eval_grid(.04); pin=pts[inside]; inset=geo.inside(pin,margin=.03)
refs={}; result={'settings':{'f':cfg.f,'loss':cfg.loss,'eta':0,'src':cfg.src,'grid_h':.04},'reference':{},'esm':[]}
for h in (.02,.01):
    start=time.time(); mesh=R['mesh'](h); fem=fem_gt.FemRoom(mesh,cfg.k,cfg.src)
    refs[h]=fem.reflected(pin)
    result['reference'][str(h)]={'ndof':fem.ndof,'seconds':time.time()-start}
    print('FEM',h,result['reference'][str(h)],flush=True)
result['reference']['coarse_fine_full_refl']=float(b.nmse_db(refs[.02],refs[.01]))
result['reference']['coarse_fine_inset_refl']=float(b.nmse_db(refs[.02][inset],refs[.01][inset]))
print('reference differences',result['reference'],flush=True)
for es,gh in [(3,.005),(4,.005),(5,.005),(6,.005),(4,.0025)]:
    c=dataclasses.replace(cfg,es_spacing_frac=1/es,col_spacing_frac=1/(es+1))
    g=SDFGeometry(R['sdf'](),R['bbox'],grid_h=gh)
    Z,_=g.level_set(c.wavelength/4,c.wavelength/es)
    col,n=g.level_set(0,c.wavelength/(es+1))
    ch,nh=g.level_set(0,c.wavelength/(es+1),stagger=.5)
    extra=corner_bases_from_sdf(g,c.k,2)
    est,grad,_,diag=solve_esm_aug(c,np.zeros((0,2)),np.zeros(0),Z,col,n,extra)
    pr=est(pin,with_direct=False)
    row={'source_divisor':es,'contour_grid_h':gh,'B':len(Z),'Nc':len(col),'condition':float(diag['cond']),
         'nmse_refl_h02':float(b.nmse_db(pr,refs[.02])), 'nmse_refl_h01':float(b.nmse_db(pr,refs[.01])),
         'BC_res':float(b.bc_residual(c,ch,nh,est,grad))}
    result['esm'].append(row); print('ESM',row,flush=True)
np.savez(Path(__file__).parent/'pillar_low_loss_fields.npz',pin=pin,h02=refs[.02],h01=refs[.01])
(Path(__file__).parent/'diagnose_pillar.json').write_text(json.dumps(result,indent=2)+'\n')
