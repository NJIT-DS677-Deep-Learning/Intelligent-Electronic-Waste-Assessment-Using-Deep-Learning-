#!/usr/bin/env python3
"""Evaluate fixed ETID-v2 checkpoints under clean/noise/rotation conditions."""
import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from torchvision import datasets, transforms, models
from torchvision.transforms import InterpolationMode, functional as TF
from torch.utils.data import Dataset, DataLoader
from transformers import ViTForImageClassification, ViTConfig

class TestImages(Dataset):
    def __init__(self, root, indices, model_name, condition, value, seed):
        self.base=datasets.ImageFolder(str(root))
        self.indices=np.asarray(indices,dtype=np.int64)
        self.model_name=model_name;self.condition=condition;self.value=value;self.seed=seed
        if model_name=='resnet50':
            self.resize=transforms.Compose([transforms.Resize(232,interpolation=InterpolationMode.BILINEAR),transforms.CenterCrop(224)])
            self.mean=[.485,.456,.406];self.std=[.229,.224,.225]
        else:
            self.resize=transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC)
            self.mean=[.5]*3;self.std=[.5]*3
    def __len__(self):return len(self.indices)
    def __getitem__(self,pos):
        index=int(self.indices[pos]);path,label=self.base.samples[index]
        with Image.open(path) as img: img=img.convert('RGB');img=self.resize(img)
        if self.condition=='rotation':
            img=TF.rotate(img,self.value,interpolation=InterpolationMode.BICUBIC,expand=False,fill=[0,0,0])
        tensor=TF.to_tensor(img)
        if self.condition=='noise':
            rng=np.random.default_rng(self.seed+index)
            noise=torch.from_numpy(rng.normal(0,self.value,size=tuple(tensor.shape)).astype('float32'))
            tensor=(tensor+noise).clamp(0,1)
        tensor=TF.normalize(tensor,self.mean,self.std)
        return tensor,label,index

def get_model(name,path,device):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    state=checkpoint['model_state_dict']
    if name=='resnet50':
        model=models.resnet50(weights=None);model.fc=torch.nn.Linear(model.fc.in_features,23)
    else:
        # ViT-B/16 224 configuration, no network request or re-download.
        config=ViTConfig(image_size=224,patch_size=16,num_channels=3,hidden_size=768,
                         num_hidden_layers=12,num_attention_heads=12,intermediate_size=3072,
                         hidden_act='gelu',hidden_dropout_prob=0.0,attention_probs_dropout_prob=0.0,
                         layer_norm_eps=1e-12,qkv_bias=True,num_labels=23)
        model=ViTForImageClassification(config)
    model.load_state_dict(state,strict=True)
    return model.to(device).eval()

def evaluate(model,loader,name,device):
    ys=[];ps=[];ids=[];confidence=[]
    with torch.inference_mode():
        for images,labels,indices in loader:
            images=images.to(device,non_blocking=True)
            output=model(images) if name=='resnet50' else model(pixel_values=images).logits
            prob=output.softmax(1); pred=prob.argmax(1)
            ys.extend(labels.tolist());ps.extend(pred.cpu().tolist());ids.extend(indices.tolist())
            confidence.extend(prob.max(1).values.cpu().tolist())
    precision,recall,f1,_=precision_recall_fscore_support(ys,ps,labels=list(range(23)),average='macro',zero_division=0)
    return dict(accuracy=float(accuracy_score(ys,ps)),precision_macro=float(precision),recall_macro=float(recall),macro_f1=float(f1)),ys,ps,ids,confidence

def main():
    p=argparse.ArgumentParser()
    for arg in ('dataset-root','indices-dir','replication-root','output-root'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--mode',choices=['clean','all'],default='clean');p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--num-workers',type=int,default=2);p.add_argument('--seed',type=int,default=42)
    args=p.parse_args();random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
    device=torch.device('cuda');indices=np.load(args.indices_dir/'test_indices.npy')
    if len(indices)!=2109:raise RuntimeError('Expected 2109 test images')
    args.output_root.mkdir(parents=True,exist_ok=True)
    names=['resnet50','vit'];conditions=[('clean',0)]
    if args.mode=='all':conditions += [('noise',v) for v in (.05,.10,.20)]+[('rotation',v) for v in (15,30,45)]
    all_rows=[]
    for name in names:
        checkpoint=(args.replication_root/'results/resnet50_full/checkpoints/best_model.pt' if name=='resnet50' else args.replication_root/'results/vit_full/fraction_100/checkpoints/best_model.pt')
        model=get_model(name,checkpoint,device)
        baseline=pd.read_csv(args.replication_root/('results/resnet50_full/test_predictions.csv' if name=='resnet50' else 'results/vit_full/fraction_100/test_predictions.csv'))
        for condition,value in conditions:
            ds=TestImages(args.dataset_root,indices,name,condition,value,args.seed)
            if ds.base.classes!=list(baseline.sort_values('true_label_id').drop_duplicates('true_label_id').sort_values('true_label_id').true_label_name):
                raise RuntimeError('Class-name order does not match baseline')
            loader=DataLoader(ds,batch_size=args.batch_size,num_workers=args.num_workers,shuffle=False,pin_memory=True)
            metrics,ys,preds,ids,conf=evaluate(model,loader,name,device)
            tag=f'{name}_{condition}_{str(value).replace(".","p")}'
            row=dict(model=name,condition=condition,level=value,samples=len(ys),**metrics)
            all_rows.append(row)
            folder=args.output_root/'predictions';folder.mkdir(exist_ok=True)
            pd.DataFrame({'sample_index':ids,'true_label_id':ys,'predicted_label_id':preds,'confidence':conf,'correct':np.equal(ys,preds)}).to_csv(folder/f'{tag}.csv',index=False)
            folder=args.output_root/'confusion_matrices';folder.mkdir(exist_ok=True)
            pd.DataFrame(confusion_matrix(ys,preds,labels=list(range(23))),index=ds.base.classes,columns=ds.base.classes).to_csv(folder/f'{tag}.csv')
            folder=args.output_root/'classification_reports';folder.mkdir(exist_ok=True)
            pd.DataFrame(classification_report(ys,preds,labels=list(range(23)),target_names=ds.base.classes,output_dict=True,zero_division=0)).transpose().to_csv(folder/f'{tag}.csv')
            if condition=='clean':
                if not np.array_equal(np.asarray(ids),baseline.sample_index.to_numpy()) or not np.array_equal(np.asarray(ys),baseline.true_label_id.to_numpy()) or not np.array_equal(np.asarray(preds),baseline.predicted_label_id.to_numpy()):
                    raise RuntimeError(f'CLEAN PREDICTION MISMATCH for {name}; stop before perturbations')
                print(f'CLEAN PREDICTIONS MATCH: {name}',flush=True)
            print(json.dumps(row),flush=True)
        del model;torch.cuda.empty_cache()
    df=pd.DataFrame(all_rows)
    clean=df[df.condition=='clean'].set_index('model')
    df['accuracy_drop_pp']=df.apply(lambda r:100*(clean.loc[r['model'],'accuracy']-r['accuracy']),axis=1)
    df['macro_f1_drop_pp']=df.apply(lambda r:100*(clean.loc[r['model'],'macro_f1']-r['macro_f1']),axis=1)
    df.to_csv(args.output_root/('clean_results.csv' if args.mode=='clean' else 'all_robustness_results.csv'),index=False)
    if args.mode=='all':
        df[df.condition=='noise'].to_csv(args.output_root/'noise_results.csv',index=False)
        df[df.condition=='rotation'].to_csv(args.output_root/'rotation_results.csv',index=False)
    print('ROBUSTNESS EVALUATION COMPLETED',flush=True)
if __name__=='__main__':main()
