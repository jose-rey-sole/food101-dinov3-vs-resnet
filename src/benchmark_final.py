"""Benchmark GPU aislado: forward bf16, warmup, mediana, FLOPs instrumentados."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from common import build_model
from protocol import write_json, environment


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args=p.parse_args()
    output=dict(environment=environment(), gpu=torch.cuda.get_device_name(), conditions=dict(
        batch=256, image_shape=[3,224,224], dtype='bf16', warmup_batches=5, measured_batches=30,
        includes='forward_only; excludes_CPU_IO_preprocessing_and_frozen_head',
        flops='PyTorch FlopCounterMode instrumented operations; multiply-add counted as 2 FLOPs; not all elementary operations are counted'), models={})
    for name in ['resnet50','dinov2_s']:
        model=build_model(name,num_classes=0,pretrained=False).eval()
        x=torch.randn(256,3,224,224,device='cuda').contiguous(memory_format=torch.channels_last)
        times=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for _ in range(5): model(x)
            torch.cuda.synchronize()
            for _ in range(30):
                t0=time.perf_counter(); model(x); torch.cuda.synchronize()
                times.append(time.perf_counter()-t0)
        with FlopCounterMode(display=False) as counter,torch.no_grad():
            model(x[:1])
        output['models'][name]=dict(parameters=sum(v.numel() for v in model.parameters()),
            instrumented_gflops_forward=counter.get_total_flops()/1e9,
            median_batch_s=float(np.median(times)),median_images_per_s=float(256/np.median(times)),
            measured_batch_times_s=times)
        del model,x
        torch.cuda.empty_cache()
    write_json(args.output,output)


if __name__=='__main__':
    main()
