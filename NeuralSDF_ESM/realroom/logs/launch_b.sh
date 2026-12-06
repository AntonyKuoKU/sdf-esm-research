cd /Users/antonykuo/Desktop/NeuralSDF_ESM
.venv/bin/python -c "
import sys;sys.path[:0]=['inverse','esm_core','verify_proj','neural_sdf','realroom']
from fem_cache import get_fem_room; from rooms_real import make_rect; from scene import scene_cfgs
T=make_rect(objs=False)
for f in [125,150,175]+[600+50*i for i in range(17)]:
    get_fem_room(T['name'],T,scene_cfgs([float(f)],M=10,src=T['src'])[0].k)
print('FEM PRE DONE',flush=True)" > realroom/logs/fem_pre.log 2>&1
nohup .venv/bin/python realroom/run_landscape_band.py 10 > realroom/logs/landscape_band_M10.log 2>&1 &
nohup .venv/bin/python realroom/run_landscape_band.py 40 > realroom/logs/landscape_band_M40.log 2>&1 &
nohup .venv/bin/python realroom/run_ident_band.py --M 10 --tag _M10 > realroom/logs/ident_band_M10.log 2>&1 &
nohup .venv/bin/python realroom/run_ident_band.py --M 40 --tag _M40 > realroom/logs/ident_band_M40.log 2>&1 &
wait
