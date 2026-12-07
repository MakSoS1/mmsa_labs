"""Execute every notebook in a fresh kernel, preserving outputs even on failure."""
import os
import sys
import time
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
# Bound native threads for deterministic resource use and avoid oversubscription.
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[key]='1'
os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
os.environ['JUPYTER_RUNTIME_DIR']=str(ROOT/'.cache/jupyter')
os.environ['IPYTHONDIR']=str(ROOT/'.cache/ipython')
os.environ['PYTHONHASHSEED']='42'
os.environ['NUMBA_THREADING_LAYER']='workqueue'
for folder in ['matplotlib','jupyter','ipython']:
    (ROOT/'.cache'/folder).mkdir(parents=True,exist_ok=True)
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

class LocalKernelSpecManager(KernelSpecManager):
    def get_kernel_spec(self,kernel_name):
        from jupyter_client.kernelspec import KernelSpec
        return KernelSpec(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Python MMSA',language='python')

record=ROOT/'results/execution.json'
logs=json.loads(record.read_text()) if record.exists() else []
paths=sys.argv[1:] or ['Lab1_Univariate.ipynb','Lab2_Multivariate.ipynb','Lab3_Evaluation.ipynb']
for name in paths:
    start=time.monotonic();p=ROOT/name;n=nbformat.read(p,as_version=4)
    km=KernelManager(kernel_name='python3',kernel_spec_manager=LocalKernelSpecManager())
    def finished(cell,cell_index,**kwargs):
        if cell.cell_type=='code': print(f'{name}: completed cell {cell_index}',flush=True)
    client=NotebookClient(n,timeout=3600,resources={'metadata':{'path':str(ROOT)}},km=km,on_cell_executed=finished)
    try:
        print('Executing',name,flush=True);client.execute();status='passed'
    except Exception:
        nbformat.write(n,p);raise
    nbformat.write(n,p)
    logs=[r for r in logs if r['notebook']!=name]
    logs.append({'notebook':name,'status':status,'seconds':round(time.monotonic()-start,2),'code_cells':sum(c.cell_type=='code' for c in n.cells)})
    (ROOT/'results/execution.json').write_text(json.dumps(logs,indent=2))
    print(logs[-1],flush=True)
