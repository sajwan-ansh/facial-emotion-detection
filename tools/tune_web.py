"""CPU-accelerated validation sweep for the two bundled TF.js models.

Requires Python 3.11, TensorFlow/Keras 2.15 and scikit-learn.
The same weights and crop/flip math are used in vision.js; the Node benchmark
remains the direct runtime check. No image data is written by this script.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import argparse, csv, json, time, hashlib
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/fer2013.csv'
COMPONENT = ROOT / 'web/component'

def load_model(folder):
    manifest = json.loads((folder / 'model.json').read_text())
    topology = manifest['modelTopology']['model_config']
    model = tf.keras.models.model_from_json(json.dumps(topology))
    specs = {}
    for group in manifest['weightsManifest']:
        raw = b''.join((folder / p).read_bytes() for p in group['paths'])
        offset=0
        for spec in group['weights']:
            assert spec['dtype']=='float32'
            n = int(np.prod(spec['shape']))
            specs[spec['name']] = np.frombuffer(raw, dtype='<f4', count=n, offset=offset).reshape(spec['shape'])
            offset += n*4
        assert offset==len(raw)
    for layer in model.layers:
        for variable in layer.weights:
            name = layer.name + '/' + variable.name.split('/')[-1].removesuffix(':0')
            values=specs.pop(name)
            assert tuple(variable.shape)==values.shape, (variable.shape, values.shape)
            variable.assign(values)
    assert not specs, specs.keys()
    return model

def read_split(split):
    images=[];labels=[]
    with DATA.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['Usage']!=split: continue
            x=np.fromstring(row['pixels'], sep=' ', dtype=np.int32)
            assert x.shape==(2304,) and x.min()>=0 and x.max()<=255
            y=int(row['emotion']); assert y in range(7)
            images.append(x.astype(np.uint8).reshape(48,48,1)); labels.append(y)
    return np.stack(images), np.asarray(labels)

def resize(x, size):
    return tf.image.resize(x,[size,size],method='bilinear')

def tta(model, x, size, norm, flip=True):
    x=resize(x,size)
    x = x/255. if norm=='original' else x/127.5-1.
    p=model(x,training=False).numpy()
    if flip:
        f=model(tf.reverse(x,axis=[2]),training=False).numpy()
        return p,(p+f)/2.
    return p

def predictions(split, needed=None):
    original=load_model(COMPONENT/'expression')
    mini=load_model(COMPONENT/'mini')
    x,y=read_split(split)
    result={k:[] for k in ['orig','origflip','mini','minisingle','crop4','crop8','crop12','pad4','pad8'] if needed is None or k in needed}
    start=time.time()
    for i in range(0,len(x),128):
        gray=tf.convert_to_tensor(x[i:i+128],tf.float32)
        orig,origflip=tta(original,gray,48,'original')
        single,base=tta(mini,gray,64,'mini')
        for key,p in [('orig',orig),('origflip',origflip),('minisingle',single),('mini',base)]:
            if key in result:result[key].append(p)
        for key,margin in [('crop4',2),('crop8',4),('crop12',6)]:
            if key not in result: continue
            _,p=tta(mini,gray[:,margin:-margin,margin:-margin,:],64,'mini')
            result[key].append(p)
        for key,margin in [('pad4',2),('pad8',4)]:
            if key not in result: continue
            padded=tf.pad(gray,[[0,0],[margin,margin],[margin,margin],[0,0]],constant_values=127.5)
            _,p=tta(mini,padded,64,'mini');result[key].append(p)
        if i%512==0:print(split,i,len(x),round(time.time()-start,1),flush=True)
    return y,{k:np.concatenate(v) for k,v in result.items()}

def temp(p,T):
    logits=np.log(np.clip(p,1e-9,1.0))/T
    logits-=logits.max(axis=1,keepdims=True)
    e=np.exp(logits)
    return e/e.sum(axis=1,keepdims=True)

def metrics(y,p,threshold=.45):
    pred=p.argmax(axis=1);accepted=p.max(axis=1)>=threshold
    return dict(accuracy=float(np.mean(pred==y)),macro_f1=float(f1_score(y,pred,average='macro',labels=range(7),zero_division=0)),loss=float(log_loss(y,p,labels=range(7))),coverage=float(accepted.mean()),accepted_accuracy=float(np.mean(pred[accepted]==y[accepted])) if accepted.any() else None,confusion=confusion_matrix(y,pred,labels=range(7)).tolist())

def combine(result,cfg):
    p=sum(result[k]*w for k,w in zip(cfg['views'],cfg['view_weights']))
    custom=result[cfg['custom']]
    return (1-cfg['custom_weight'])*p+cfg['custom_weight']*custom

def select(y,results):
    choices=[]
    view_choices=[(['mini'],[1.0])]
    for key in ['crop4','crop8','crop12','pad4','pad8']:
        for w in [.25,.5]:view_choices.append((['mini',key],[1-w,w]))
    for crop in ['crop4','crop8']:
        for pad in ['pad4','pad8']:
            view_choices.append((['mini',crop,pad],[.5,.25,.25]))
    for views,weights in view_choices:
        for custom in ['orig','origflip']:
            for w in [0,.05,.1,.15,.2,.25,.3]:
                cfg=dict(views=views,view_weights=weights,custom=custom,custom_weight=w)
                p=combine(results,cfg)
                m=metrics(y,p)
                # Accuracy is the user's goal; log loss breaks ties, then lower compute.
                choices.append((m['accuracy'],-m['loss'],-len(views),cfg,m))
    choices.sort(key=lambda a:a[:3],reverse=True)
    print('TOP VALIDATION CANDIDATES',flush=True)
    for a in choices[:10]: print(a[3],{k:v for k,v in a[4].items() if k!='confusion'},flush=True)
    cfg = choices[0][3].copy()
    p=combine(results,cfg)
    Ts=np.arange(.65,2.01,.05)
    T=float(min(Ts,key=lambda t:log_loss(y,temp(p,t),labels=range(7))))
    q=temp(p,T)
    baseline=metrics(y,.9*results['mini']+.1*results['orig'])
    # Match or exceed old coverage on validation (within one percentage point)
    # while maximizing accuracy of accepted labels.
    choices=[(metrics(y,q,float(t)),float(t)) for t in np.arange(.30,.801,.01)]
    feasible=[(m,t) for m,t in choices if m['coverage']>=baseline['coverage']-.01]
    selected=max(feasible,key=lambda x:(x[0]['accepted_accuracy'],x[0]['coverage']))
    cfg['temperature']=round(T,2); cfg['threshold']=round(selected[1],2)
    return cfg

def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    global DATA
    p = argparse.ArgumentParser(description="Tune inference on PublicTest; evaluate a locked configuration on PrivateTest.")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--split", choices=["PublicTest","PrivateTest"], default="PublicTest")
    p.add_argument("--config", type=Path, default=Path("outputs/web_expression_config.json"))
    p.add_argument("--report", type=Path, default=Path("outputs/web_expression_report.json"))
    args = p.parse_args()
    DATA = args.data
    if args.split == "PrivateTest":
        if not args.config.is_file():
            p.error("Select and save the configuration using PublicTest first")
        cfg = json.loads(args.config.read_text())
        needed = {"orig","mini",cfg["custom"],*cfg["views"]}
        y, r = predictions(args.split, needed)
    else:
        y, r = predictions(args.split)
        cfg = select(y,r)
        args.config.parent.mkdir(parents=True, exist_ok=True)
        args.config.write_text(json.dumps(cfg, indent=2)+"\n")
    report = {
        "split": args.split, "config": cfg, "dataset_sha256": sha256(DATA),
        "model_sha256": {f"{folder}/{name}": sha256(COMPONENT/folder/name)
                         for folder in ("expression","mini") for name in ("model.json","weights.bin")},
        "baseline": metrics(y,.9*r["mini"]+.1*r["orig"]),
        "candidate": metrics(y,temp(combine(r,cfg),cfg["temperature"]),cfg["threshold"]),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__=="__main__":
    main()
