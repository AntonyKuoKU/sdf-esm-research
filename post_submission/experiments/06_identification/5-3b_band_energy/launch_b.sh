cd "$(dirname "$0")/../../.."  # post_submission/
${PYTHON:-python} -c "
import sys;sys.path[:0]=['lib']
from fem_cache import get_fem_room; from rooms_real import make_rect; from scene import scene_cfgs
T=make_rect(objs=False)
for f in [125,150,175]+[600+50*i for i in range(17)]:
    get_fem_room(T['name'],T,scene_cfgs([float(f)],M=10,src=T['src'])[0].k)
print('FEM PRE DONE',flush=True)" > experiments/05_geometry_tolerance/fem_pre.log 2>&1
nohup ${PYTHON:-python} experiments/06_identification/5-3b_band_energy/run_landscape_band.py 10 > experiments/06_identification/5-3b_band_energy/landscape_band_M10.log 2>&1 &
nohup ${PYTHON:-python} experiments/06_identification/5-3b_band_energy/run_landscape_band.py 40 > experiments/06_identification/5-3b_band_energy/landscape_band_M40.log 2>&1 &
nohup ${PYTHON:-python} experiments/06_identification/5-3b_band_energy/run_ident_band.py --M 10 --tag _M10 > experiments/06_identification/5-3b_band_energy/ident_band_M10.log 2>&1 &
nohup ${PYTHON:-python} experiments/06_identification/5-3b_band_energy/run_ident_band.py --M 40 --tag _M40 > experiments/06_identification/5-3b_band_energy/ident_band_M40.log 2>&1 &
wait
