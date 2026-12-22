"""Extension DINOv3 independiente del protocolo original; nunca altera runs_v1."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
from PIL import Image
from protocol import sha256, write_json, classification_metrics, read_predictions, environment

ROOT = Path(__file__).resolve().parents[1]
HEADS = ['softmax', 'hinge2', 'knn']
MODES = ['matched', 'validation_selected']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def identity():
    return dict(plan_sha256=sha256(ROOT/'experiment_plan.json'),
                protocol_sha256=sha256(ROOT/'protocol/protocol.json'),
                source_sha256={p.name: sha256(p) for p in sorted((ROOT/'code').glob('*.py'))})


def preflight(data):
    plan = read(ROOT/'experiment_plan.json')
    cfg = read(ROOT/'protocol/protocol.json')
    if sha256(ROOT/'protocol/protocol.json') != plan['parent_protocol_sha256']:
        raise ValueError('Protocolo diferente del fijado en el plan')
    if sha256(data/'meta.csv') != cfg['meta_sha256']:
        raise ValueError('meta.csv no corresponde a los datos del grupo')
    if sha256(data/'classes.json') != plan['classes_sha256']:
        raise ValueError('Clases diferentes del paquete original')
    if sha256(ROOT/'protocol/image_hashes.csv') != cfg['image_hashes_sha256']:
        raise ValueError('Auditoria alterada')
    meta = pd.read_csv(data/'meta.csv')
    hashes = pd.read_csv(ROOT/'protocol/image_hashes.csv')
    if len(meta) != 101000 or meta.file.duplicated().any() or meta.file.tolist() != hashes.file.tolist():
        raise ValueError('Metadatos/auditoria desalineados')
    for entry in cfg['partitions'].values():
        if sha256(ROOT/'protocol'/entry['file']) != entry['sha256']:
            raise ValueError('Particion alterada')
    for name, expected in plan['reference_source_sha256'].items():
        if sha256(ROOT/'code'/name) != expected:
            raise ValueError(f'Utilidad original alterada: {name}')
    if sha256(ROOT/'weights/model.safetensors') != plan['weights']['weight_sha256']:
        raise ValueError('Checkpoint diferente del plan')
    images = (data/'images').resolve()
    for file in meta.file:
        path = (images/file).resolve()
        if not path.is_relative_to(images) or not path.is_file():
            raise ValueError(f'Imagen ausente/ruta incorrecta: {file}')
    print('Preflight OK: 101000 imagenes; protocolo, metadatos, clases, pesos y cinco particiones verificados.', flush=True)
    return plan, cfg, meta, hashes


def gpu():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Se requiere PyTorch CUDA y GPU con bf16. Revise instalacion y driver NVIDIA.')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return dict(environment(), gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version())


def build(device='cuda', pretrained=True):
    import timm
    from safetensors.torch import load_file
    # CLS explicito: timm usa average pooling por defecto en DINOv3.
    model = timm.create_model('vit_base_patch16_dinov3.lvd1689m', pretrained=False,
                              num_classes=0, img_size=224, global_pool='token')
    if pretrained:
        model.load_state_dict(load_file(str(ROOT/'weights/model.safetensors')), strict=True)
    model.eval().requires_grad_(False)
    return model.to(device)


def tensor(images, device):
    import torch
    x = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float()
    mean = torch.tensor([.485, .456, .406], device=device).view(1,3,1,1)*255
    std = torch.tensor([.229, .224, .225], device=device).view(1,3,1,1)*255
    return ((x-mean)/std).contiguous(memory_format=torch.channels_last)


def cpu_smoke(data):
    import torch
    torch.set_num_threads(4)
    meta = pd.read_csv(data/'meta.csv')
    with Image.open(data/'images'/meta.file.iloc[0]) as im:
        image = np.asarray(im.convert('RGB')).copy()
    model = build('cpu')
    with torch.inference_mode():
        features = model(tensor([image], 'cpu')).numpy()
    if features.shape != (1,768) or not np.isfinite(features).all():
        raise RuntimeError('Smoke test de pesos/inferencia incorrecto')
    print('CPU smoke OK: pesos reales, carga estricta, una imagen, embedding finito (1,768).', flush=True)


def check_signature(path, expected):
    if read(path) != expected:
        raise ValueError(f'Archivos de otra configuracion/codigo: {path}. Use otro --output.')


def extract(args, plan, meta, hashes):
    import torch
    directory = args.output/'features'
    signature = dict(identity(), batch=args.batch, weights_sha256=plan['weights']['weight_sha256'],
                     shape=[len(meta),768], precision='bf16_forward_fp16_storage', pooling='cls_token', image_size=224)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = directory/'identity.json'
    if stamp.exists():
        check_signature(stamp, signature)
    else:
        write_json(stamp, signature)
    if (directory/'manifest.json').exists():
        checked_features(args)
        print('Embeddings completos conservados.', flush=True)
        return
    progress = read(directory/'progress.json') if (directory/'progress.json').exists() else dict(next_row=0, wall_s=0., gpu_s=0.)
    start_row = progress['next_row']
    if (directory/'features.npy').exists():
        features = np.lib.format.open_memmap(directory/'features.npy', mode='r+')
        if features.shape != (len(meta),768) or features.dtype != np.float16:
            raise ValueError('Archivo parcial de embeddings incorrecto')
    else:
        if start_row:
            raise ValueError('Progreso sin archivo de embeddings')
        features = np.lib.format.open_memmap(directory/'features.npy', mode='w+', dtype=np.float16, shape=(len(meta),768))
    model = build().to(memory_format=torch.channels_last)
    def load(row):
        with Image.open(args.data_dir/'images'/row.file) as im:
            image = np.asarray(im.convert('RGB')).copy()
        if image.shape != (224,224,3) or hashlib.sha256(image.tobytes()).hexdigest() != row.pixel_sha256:
            raise ValueError(f'Contenido RGB diferente de la auditoria: {row.file}')
        return image
    joined = meta[['file']].copy()
    joined['pixel_sha256'] = hashes.pixel_sha256
    for page in range(start_row, len(meta), 2000):
        t0 = time.perf_counter()
        end = min(page+2000,len(meta))
        with ThreadPoolExecutor(args.workers) as pool:
            images = list(pool.map(load, joined.iloc[page:end].itertuples(index=False)))
        forward_s = 0.
        for i in range(0,len(images),args.batch):
            x = tensor(images[i:i+args.batch], 'cuda')
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                out = model(x)
            torch.cuda.synchronize()
            forward_s += time.perf_counter()-t1
            values = out.float().cpu().numpy().astype(np.float16)
            if values.shape != (len(x),768) or not np.isfinite(values).all():
                raise ValueError('Embeddings no finitos o de dimension incorrecta')
            features[page+i:page+i+len(x)] = values
        features.flush()
        elapsed = time.perf_counter()-t0
        progress = dict(next_row=end, wall_s=progress['wall_s']+elapsed, gpu_s=progress['gpu_s']+forward_s)
        write_json(directory/'progress.json',progress)
        rate = (end-start_row)/max(progress['wall_s'],1e-9) if start_row == 0 else (end-page)/elapsed
        print(f'Embeddings {end}/{len(meta)}; {rate:.1f} img/s con lectura/hash; ETA {(len(meta)-end)/rate/60:.1f} min',flush=True)
        del images, x, out, values
    del features,model
    torch.cuda.empty_cache()
    meta[['file','label','split']].to_csv(directory/'ids.csv',index=False)
    write_json(directory/'manifest.json',dict(identity=signature, features_sha256=sha256(directory/'features.npy'),
               ids_sha256=sha256(directory/'ids.csv'), image_content_verified=True,
               extraction_wall_s=progress['wall_s'], forward_gpu_s=progress['gpu_s'],runtime=gpu()))


def checked_features(args):
    directory = args.output/'features'
    manifest = read(directory/'manifest.json')
    if manifest['identity']['plan_sha256'] != identity()['plan_sha256'] or manifest['identity']['source_sha256'] != identity()['source_sha256']:
        raise ValueError('Embeddings de otro plan/codigo')
    if sha256(directory/'features.npy') != manifest['features_sha256'] or sha256(directory/'ids.csv') != manifest['ids_sha256']:
        raise ValueError('Embeddings/IDs modificados')
    ids = pd.read_csv(directory/'ids.csv')
    meta = pd.read_csv(args.data_dir/'meta.csv')
    if not ids.equals(meta[['file','label','split']]):
        raise ValueError('IDs de embeddings desalineados')
    features = np.load(directory/'features.npy',mmap_mode='r')
    if features.shape != (len(meta),768) or features.dtype != np.float16 or not np.isfinite(features).all():
        raise ValueError('Embeddings incompletos')
    return features, manifest


def partition(cfg, seed):
    return pd.read_csv(ROOT/'protocol'/cfg['partitions'][str(seed)]['file'])


def standardized(features, split):
    import torch
    parts = {p:split[split.part.eq(p)] for p in ['train','val','test']}
    x = torch.tensor(features[parts['train'].index],device='cuda',dtype=torch.float32)
    mu, sd = x.mean(0,keepdim=True),x.std(0,keepdim=True)+1e-6
    return parts,(x-mu)/sd,mu,sd


def fit_predict(head, params, xtr, ytr, xquery):
    import torch
    from linear_heads import fit_linear,knn_predict
    if head == 'knn':
        _, scores = knn_predict(xtr,ytr,xquery,params['k'],T=params['temperature'],bs=256)
        return scores, {}
    w,b = fit_linear(xtr,ytr,101,params['lam'],head,params['iters'])
    return xquery@w+b, dict(W=w.cpu(),b=b.cpu())


def choose(candidates):
    if not candidates:
        raise ValueError('No hay candidatos de validacion')
    # Tie break fijo: primer candidato en la grilla declarada.
    return max(candidates,key=lambda c:c['val_acc'])


def select(args, plan, cfg, features):
    import torch
    path = args.output/'selection.json'
    if path.exists():
        stored = read(path)
        if stored['identity'] != identity():
            raise ValueError('Seleccion de otro plan/codigo')
        return stored['parameters']
    split = partition(cfg,42)
    parts,xtr,mu,sd = standardized(features,split)
    # Solo train y val se materializan durante seleccion; test no participa.
    xva = (torch.tensor(features[parts['val'].index],device='cuda',dtype=torch.float32)-mu)/sd
    selected,trials = {},[]
    for head in HEADS:
        candidates = []
        grid = ([dict(lam=lam,iters=200) for lam in plan['validation_grid']['lambda']]
                if head != 'knn' else [dict(k=k,temperature=.05) for k in plan['validation_grid']['k']])
        for params in grid:
            t0=time.perf_counter()
            scores,_ = fit_predict(head,params,xtr,parts['train'].label.values,xva)
            pred=scores.argmax(1).cpu().numpy()
            result=dict(head=head,parameters=params,val_acc=float(np.mean(pred==parts['val'].label.values)),seconds=time.perf_counter()-t0)
            candidates.append(result); trials.append(result)
            print('VALIDACION',result,flush=True)
        selected[head]=choose(candidates)['parameters']
    write_json(path,dict(identity=identity(),seed=42,criterion='max_validation_accuracy_first_tie',parameters=selected,trials=trials,
                         note='Seleccion antes de evaluar test; no se reelige por resultados de test.'))
    del xtr,xva,mu,sd
    torch.cuda.empty_cache()
    return selected


def heads(args,plan,cfg):
    import torch
    from common import seed_all
    features,manifest = checked_features(args)
    selected = select(args,plan,cfg,features)
    for seed in cfg['seeds']:
        seed_all(seed)
        parts,xtr,mu,sd = standardized(features,partition(cfg,seed))
        for mode in MODES:
            parameters=plan['matched_parameters'] if mode=='matched' else selected
            for head in HEADS:
                directory=args.output/'runs'/f'dinov3_b_{head}_{mode}'/f'seed_{seed}'
                stamp=dict(identity(),seed=seed,head=head,mode=mode,parameters=parameters[head],
                           features_sha256=manifest['features_sha256'],split_sha256=cfg['partitions'][str(seed)]['sha256'],
                           selection_sha256=sha256(args.output/'selection.json'))
                if directory.exists():
                    check_signature(directory/'run.json',stamp)
                    if (directory/'metrics.json').exists():
                        print('Conservada',directory.name,head,mode,flush=True)
                        continue
                    raise FileExistsError(f'Corrida parcial: {directory}. Conservar para diagnostico y usar otro --output.')
                directory.mkdir(parents=True)
                write_json(directory/'run.json',stamp)
                result={}
                t0=time.perf_counter()
                # Ajuste una vez. Consulta val para obtener pesos y luego test.
                xva=(torch.tensor(features[parts['val'].index],device='cuda',dtype=torch.float32)-mu)/sd
                scores,state=fit_predict(head,parameters[head],xtr,parts['train'].label.values,xva)
                torch.cuda.synchronize()
                result['fit_plus_val_s']=time.perf_counter()-t0
                state.update(mean=mu.cpu(),std=sd.cpu(),parameters=parameters[head])
                if head=='knn':
                    state.update(train_ids=parts['train'].file.tolist(),features_sha256=manifest['features_sha256'])
                torch.save(state,directory/'head.pt')
                for part in ['val','test']:
                    t1=time.perf_counter()
                    if part=='test':
                        xq=(torch.tensor(features[parts[part].index],device='cuda',dtype=torch.float32)-mu)/sd
                        if head=='knn':
                            from linear_heads import knn_predict
                            _,scores=knn_predict(xtr,parts['train'].label.values,xq,parameters[head]['k'],T=parameters[head]['temperature'],bs=256)
                        else:
                            scores=xq@state['W'].to('cuda')+state['b'].to('cuda')
                    pred=scores.argmax(1).cpu().numpy()
                    frame=pd.DataFrame(dict(file=parts[part].file,y_true=parts[part].label,y_pred=pred))
                    frame.to_csv(directory/f'{part}_predictions.csv',index=False)
                    result[part]=classification_metrics(frame.y_true,frame.y_pred)
                    result[part+'_prediction_sha256']=sha256(directory/f'{part}_predictions.csv')
                    result[part+'_prediction_and_write_s']=time.perf_counter()-t1
                result.update(head_sha256=sha256(directory/'head.pt'),runtime=gpu())
                write_json(directory/'metrics.json',result)
                print('COMPLETO',mode,head,seed,result['test'],flush=True)
                del xva,xq,scores,state
                torch.cuda.empty_cache()
        del xtr,mu,sd
        torch.cuda.empty_cache()


def summarize(args,cfg):
    rows=[]
    for mode in MODES:
        for head in HEADS:
            model=f'dinov3_b_{head}_{mode}'
            for seed in cfg['seeds']:
                directory=args.output/'runs'/model/f'seed_{seed}'
                metrics=read(directory/'metrics.json')
                run=read(directory/'run.json')
                if run['plan_sha256'] != identity()['plan_sha256'] or run['source_sha256'] != identity()['source_sha256']:
                    raise ValueError('Corridas de otro plan/codigo')
                if run['split_sha256'] != cfg['partitions'][str(seed)]['sha256'] or run['protocol_sha256'] != identity()['protocol_sha256']:
                    raise ValueError('Protocolo/particion de corrida alterados')
                if run['seed'] != seed or run['head'] != head or run['mode'] != mode:
                    raise ValueError('Identidad de corrida incorrecta')
                test=partition(cfg,seed).query("part == 'test'")
                pred=read_predictions(directory/'test_predictions.csv',test)
                if sha256(directory/'test_predictions.csv') != metrics['test_prediction_sha256']:
                    raise ValueError('Predicciones modificadas')
                values=classification_metrics(pred.y_true,pred.y_pred)
                if any(not np.isclose(value,metrics['test'][key],atol=1e-12,rtol=0) for key,value in values.items()):
                    raise ValueError('Metricas no coinciden con predicciones')
                rows.append(dict(model=model,seed=seed,**values))
    frame=pd.DataFrame(rows)
    out=args.output/'summary'
    out.mkdir(exist_ok=True)
    frame.to_csv(out/'per_seed.csv',index=False)
    table=frame.groupby('model')[['acc','precision','recall','f1']].agg(['mean','std'])
    table.to_csv(out/'summary.csv')
    lines=['# DINOv3: extension completada','','30 corridas: 3 cabezas x 5 semillas x 2 protocolos de hiperparametros.',
           'Media +/- desviacion muestral entre semillas, porcentajes.','','| Metodo | Accuracy | F1 macro |','|---|---:|---:|']
    for model,row in table.iterrows():
        lines.append(f"| {model} | {100*row['acc','mean']:.3f} +/- {100*row['acc','std']:.3f} | {100*row['f1','mean']:.3f} +/- {100*row['f1','std']:.3f} |")
    lines += ['','matched: mismos hiperparametros de DINOv2; validation_selected: grilla seleccionada solo con validacion semilla 42.',
              'El test y el preentrenamiento no son independientes; la comparacion no aisla una unica causa arquitectonica.',
              'Los tiempos medidos en computadoras diferentes no permiten atribuir al modelo toda la diferencia de velocidad.','']
    (out/'RESULTADOS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_json(out/'summary.json',dict(status='complete',n_runs=len(frame),identity=identity(),
               source_predictions='runs/*/seed_*/test_predictions.csv'))
    if args.baseline_runs:
        compare(args,cfg,frame)
    print('Resumen completo:',out,flush=True)


def compare(args,cfg,frame):
    paired=[]
    for mode in MODES:
        for head in HEADS:
            extension=frame[frame.model.eq(f'dinov3_b_{head}_{mode}')].set_index('seed')
            for baseline in [f'dinov2_s_{head}','resnet50_finetuned']:
                differences={key:[] for key in ['acc','f1']}
                for seed in cfg['seeds']:
                    directory=args.baseline_runs/baseline/f'seed_{seed}'
                    run=read(directory/'run.json'); stored=read(directory/'metrics.json')
                    if run['seed']!=seed or run['model']!=baseline or run['protocol_sha256']!=identity()['protocol_sha256']:
                        raise ValueError('Baseline de otra corrida/protocolo')
                    expected=partition(cfg,seed).query("part == 'test'")
                    pred=read_predictions(directory/'test_predictions.csv',expected)
                    if sha256(directory/'test_predictions.csv')!=stored['test_predictions_sha256']:
                        raise ValueError('Predicciones de baseline alteradas')
                    values=classification_metrics(pred.y_true,pred.y_pred)
                    for key in differences:
                        if not np.isclose(values[key],stored['test'][key],atol=1e-12,rtol=0):
                            raise ValueError('Metricas de baseline alteradas')
                        differences[key].append(float(extension.loc[seed,key]-values[key])*100)
                for metric,delta in differences.items():
                    paired.append(dict(model=f'dinov3_b_{head}_{mode}',baseline=baseline,metric=metric,
                                       n_pairs=len(delta),mean_difference_pp=np.mean(delta),sd_difference_pp=np.std(delta,ddof=1)))
    pd.DataFrame(paired).to_csv(args.output/'summary/paired_differences.csv',index=False)


def benchmark(args):
    import timm
    import torch
    info=dict(runtime=gpu(),batch=128,resolution=224,dtype='bf16',pooling='cls_token',
              weights='random; benchmark measures architecture forward only',warmup=10,measured_batches=30,
              excludes='CPU IO, hashing, normalization, host-to-device transfer, classifier, backward',models={})
    x=torch.randn(128,3,224,224,device='cuda').contiguous(memory_format=torch.channels_last)
    for name in ['vit_small_patch14_dinov2.lvd142m','vit_base_patch16_dinov3.lvd1689m']:
        model=timm.create_model(name,pretrained=False,num_classes=0,img_size=224,global_pool='token').eval().cuda()
        times=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for _ in range(10): model(x)
            torch.cuda.synchronize()
            for _ in range(30):
                t0=time.perf_counter(); model(x); torch.cuda.synchronize(); times.append(time.perf_counter()-t0)
        info['models'][name]=dict(median_batch_s=float(np.median(times)),median_images_per_s=float(128/np.median(times)),batch_times_s=times)
        del model
        torch.cuda.empty_cache()
    write_json(args.output/'benchmark_gpu.json',info)
    print('Benchmark:',info['models'],flush=True)


def export(args):
    status=read(args.output/'summary/summary.json')
    if status['status']!='complete' or status['n_runs']!=30 or status['identity']!=identity():
        raise ValueError('No se exportan resultados incompletos')
    target=args.output/'RESULTADOS_PARA_GRUPO.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(args.output.rglob('*')):
            if not p.is_file() or p==target or 'features' in p.relative_to(args.output).parts:
                continue
            z.write(p,Path('resultados')/p.relative_to(args.output))
        for p in sorted((ROOT/'code').glob('*.py')):
            z.write(p,Path('codigo')/p.name)
        z.write(ROOT/'experiment_plan.json','experiment_plan.json')
        z.write(ROOT/'weights/provenance.json','weights_provenance.json')
    with zipfile.ZipFile(target) as z:
        if z.testzip(): raise ValueError('ZIP de resultados corrupto')
    print('Enviar al grupo:',target,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['preflight','cpu-smoke','extract','heads','summarize','benchmark','export','all'])
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--output',type=Path,default=ROOT/'results/dinov3_v1')
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--baseline-runs',type=Path)
    args=parser.parse_args()
    if not 1<=args.batch<=512 or not 1<=args.workers<=32:
        parser.error('batch 1..512; workers 1..32')
    args.data_dir=args.data_dir.resolve(); args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    if sys.platform == 'win32':
        import msvcrt
        lock=(args.output/'.run.lock').open('a+b')
        lock.seek(0); lock.write(b'1'); lock.flush(); lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            parser.error('Otra instancia usa este directorio de salida. Espere a que termine.')
    if args.command=='cpu-smoke':
        cpu_smoke(args.data_dir); return
    plan,cfg,meta,hashes=preflight(args.data_dir)
    if args.command=='preflight': return
    if args.command in ['extract','heads','benchmark','all']:
        print('Entorno:',gpu(),flush=True)
    if args.command in ['extract','all']: extract(args,plan,meta,hashes)
    if args.command in ['heads','all']: heads(args,plan,cfg)
    if args.command in ['summarize','all']: summarize(args,cfg)
    if args.command in ['benchmark','all']: benchmark(args)
    if args.command in ['export','all']: export(args)


if __name__=='__main__':
    main()
