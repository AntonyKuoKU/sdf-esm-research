"""Independent noise/bias decomposition; original inputs remain read-only."""
from pathlib import Path
import dataclasses, json, sys
import numpy as np
from scipy.special import jv
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'code_release'))
import method_b_esm as b
import fem_gt
from geometry_sdf import SDFGeometry, sdf_lroom
from corner_basis import corner_bases_from_sdf
cfg = dataclasses.replace(b.Config(), es_spacing_frac=1/4, col_spacing_frac=1/5, compute_cond=False)
geo = SDFGeometry(sdf_lroom(4,6,2,3),(0,0,4,6))
Z,_ = geo.level_set(cfg.wavelength/4,cfg.wavelength/4)
C,n = geo.level_set(0,cfg.wavelength/5)
extra = corner_bases_from_sdf(geo,cfg.k,2)
def F(p):
    return np.column_stack((b.G(p,Z,cfg.k),extra.field(p),b.G(p,np.array([cfg.src]),cfg.k)))
BC = np.column_stack((b.bc_rows(C,n,Z,cfg),np.einsum('nbd,nd->nb',extra.grad(C),n),b.bc_rows(C,n,np.array([cfg.src]),cfg)))
pts,_,inside = geo.eval_grid(cfg.grid_h)
pin=pts[inside]; mask=np.linalg.norm(pin-np.array(cfg.src),axis=1)>cfg.mask_radius
pin=pin[mask]; FP=F(pin)
fem=fem_gt.FemRoom(fem_gt.tensor_mesh(4,6,.02,cutout=(2,3)),cfg.k,cfg.src)
target=fem.total(pin); denom=np.vdot(target,target).real
original=json.loads((ROOT/'verify_claude/extra_experiments.json').read_text())['exp1']['lroom']
out={'settings':{'f':cfg.f,'loss':cfg.loss,'h':.02,'w_bc':cfg.w_bc,'lam_reg':cfg.lam_reg,'B':len(Z),'Nc':len(C),'eval_count':len(pin)},'rows':[]}
for M in (2,4,8,16,32,64):
    for seed in range(5):
        rng=np.random.default_rng(seed)
        mics=geo.sample_interior(M,rng,margin=.4,avoid=np.array(cfg.src),avoid_r=.4)
        clean=fem.total(mics)
        ns=np.sqrt(np.mean(abs(clean)**2))*10**(-cfg.snr_db/20)
        noise=ns/np.sqrt(2)*(rng.standard_normal(M)+1j*rng.standard_normal(M))
        FM=F(mics); N=FM.shape[1]
        AA=np.vstack((FM/np.sqrt(M),BC/(cfg.k0*np.sqrt(len(C))),np.sqrt(cfg.lam_reg)*np.eye(N)))
        rhs=np.vstack((np.eye(M)/np.sqrt(M),np.zeros((len(C)+N,M))))
        linear=np.linalg.lstsq(AA,rhs,rcond=None)[0]
        H=FP@linear
        noiseless=H@clean; noisy=H@(clean+noise)
        reproduced=float(b.nmse_db(noisy,target))
        assert abs(reproduced-original[str(M)]['proposed'][seed])<1e-7
        bias=np.sum(abs(noiseless-target)**2)/denom
        variance=ns**2*np.sum(abs(H)**2)/denom
        # Known unit-room response + estimated amplitude is a different estimator.
        # Here h is the same FEM reference, so this is an information-limit diagnostic.
        bh=np.vdot(clean,clean+noise)/np.vdot(clean,clean)
        d=np.linalg.norm(mics[:,None]-mics[None,:],axis=-1)
        K=jv(0,cfg.k*d)
        row=dict(M=M,seed=seed,reproduced_nmse=reproduced,noiseless_nmse=float(10*np.log10(bias)),
                 expected_noise_nmse=float(10*np.log10(variance)),expected_total_nmse=float(10*np.log10(bias+variance)),
                 unit_response_beta_nmse=float(20*np.log10(abs(bh-1))),
                 expected_unit_response_nmse=float(-cfg.snr_db-10*np.log10(M)),
                 kernel_hermitian_relative_defect=float(np.linalg.norm(K-K.conj().T)/np.linalg.norm(K)))
        out['rows'].append(row)
    rows=out['rows'][-5:]
    print(M,{k:float(np.median([r[k] for r in rows])) for k in rows[0] if k not in ('M','seed')},flush=True)
(Path(__file__).parent/'diagnose_mics.json').write_text(json.dumps(out,indent=2)+'\n')
