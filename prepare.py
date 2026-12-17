from pathlib import Path
import io,zipfile,sys,hashlib,json,base64
import pandas as pd,numpy as np
p=Path(__file__).parent
z=zipfile.ZipFile(sys.argv[1])
models={}
for k in z.namelist():
    if not k.endswith('.pt'):continue
    stem=Path(k).stem
    _,ds,arch,seed,m=stem.split('__')
    data=z.read(k)
    assert hashlib.sha256(data).hexdigest()==json.loads(z.read('results/runs/'+stem+'.json'))['weights_sha256']
    f=zipfile.ZipFile(io.BytesIO(data))
    shapes=[(256,784),(256,),(128,256),(128,),(10,128),(10,)] if arch=='MLP' else [(32,1,3,3),(32,),(64,32,3,3),(64,),(128,3136),(128,),(10,128),(10,)]
    weights=[np.frombuffer(f.read(stem+'/data/'+str(i)),dtype='<f4').reshape(s) for i,s in enumerate(shapes)]
    key=ds+'_'+arch+'_'+m
    np.savez_compressed(p/'models'/(key+'.npz'),*weights)
    if ds=='MNIST' and arch=='MLP' and m in ['Naive','ER_1000']:
        models[m]=[base64.b64encode(w.tobytes()).decode() for w in weights]
frame=pd.read_csv(p/'results'/'accuracy_matrices.csv').query("split=='test'").groupby(['dataset','architecture','strategy','stage','task']).accuracy_pct.mean().reset_index()
html=(p/'template.html').read_text().replace('SUMMARY_JSON',pd.read_csv(p/'results'/'summary.csv').to_json(orient='records')).replace('STAGE_JSON',frame.to_json(orient='records')).replace('MODEL_JSON',json.dumps(models))
(p/'Continual_Learning_Lab.html').write_text(html)
