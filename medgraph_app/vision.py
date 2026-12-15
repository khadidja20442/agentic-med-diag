"""Live model adapter; uses real checkpoint and validation thresholds, never random weights."""
from .core import LABELS, extract, fuse

class Vision:
    def __init__(self, checkpoint, thresholds, model_id='google/medgemma-4b-it'):
        import torch, numpy as np
        from torchvision import models, transforms
        from transformers import AutoProcessor, AutoModelForImageTextToText
        if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required for live MedGemma; use replay on CPU')
        self.torch=torch; self.device='cuda'; self.dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        data=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.labels=list(data['image_labels']); assert set(LABELS)<=set(self.labels), 'Checkpoint lacks required labels'
        self.dense=models.densenet121(weights=None)
        self.dense.classifier=torch.nn.Linear(self.dense.classifier.in_features,len(self.labels))
        self.dense.load_state_dict(data['model_state_dict'],strict=True); self.dense.to(self.device).eval()
        with np.load(thresholds,allow_pickle=False) as t:
            threshold_map=dict(zip(t['labels'].astype(str),t['thresholds'].astype(float)))
        self.thresholds=[float(threshold_map[x]) for x in self.labels]
        if not all(0<=x<=1 for x in self.thresholds): raise ValueError('Invalid thresholds')
        self.transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        self.processor=AutoProcessor.from_pretrained(model_id)
        self.med=AutoModelForImageTextToText.from_pretrained(model_id,dtype=self.dtype,device_map={'':0}).eval()
        self.model_id=model_id
    def generate(self,image,prompt):
        messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':prompt}]}]
        inputs=self.processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt').to(self.med.device,dtype=self.dtype)
        with self.torch.inference_mode(): output=self.med.generate(**inputs,max_new_tokens=400,do_sample=False)
        return self.processor.decode(output[0][inputs['input_ids'].shape[-1]:],skip_special_tokens=True).strip()
    def predict(self,image):
        from PIL import Image,ImageOps
        x=ImageOps.pad(image.convert('RGB'),(224,224),method=Image.Resampling.BILINEAR,color=(0,0,0))
        with self.torch.inference_mode(): p=self.torch.sigmoid(self.dense(self.transform(x)[None].to(self.device))).cpu().tolist()[0]
        probs=dict(zip(self.labels,p)); dense={k:int(probs[k]>=self.thresholds[self.labels.index(k)]) for k in LABELS}
        draft=self.generate(image,'Describe only findings supported by this chest radiograph, including uncertainty. Return FINDINGS and IMPRESSION. Research draft, not a diagnosis.')
        med=extract(draft)
        return {'dense':dense,'med':med,'or_vector':fuse(dense,med),'image_only_report':draft,'dense_probabilities':{k:probs[k] for k in LABELS}}
