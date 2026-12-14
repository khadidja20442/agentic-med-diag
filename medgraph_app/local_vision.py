"""Actual local CPU classification with the trained DenseNet checkpoint only."""
from .core import LABELS, validate_vector

class LocalDenseNet:
    def __init__(self, checkpoint, thresholds):
        import torch
        import numpy as np
        from torchvision import models, transforms
        self.torch=torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        data=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.labels=list(data['image_labels'])
        if not set(LABELS)<=set(self.labels): raise ValueError('Checkpoint lacks required labels')
        self.dense=models.densenet121(weights=None)
        self.dense.classifier=torch.nn.Linear(self.dense.classifier.in_features,len(self.labels))
        self.dense.load_state_dict(data['model_state_dict'],strict=True)
        self.dense.eval()
        with np.load(thresholds,allow_pickle=False) as t:
            mapping=dict(zip(t['labels'].astype(str),t['thresholds'].astype(float)))
        self.thresholds={k:float(mapping[k]) for k in LABELS}
        if not all(0<=x<=1 for x in self.thresholds.values()): raise ValueError('Invalid thresholds')
        self.transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

    def predict(self,image):
        from PIL import Image,ImageOps
        x=ImageOps.pad(image.convert('RGB'),(224,224),method=Image.Resampling.BILINEAR,color=(0,0,0))
        with self.torch.inference_mode(): p=self.torch.sigmoid(self.dense(self.transform(x)[None])).cpu().tolist()[0]
        probabilities=dict(zip(self.labels,p))
        dense=validate_vector({k:int(probabilities[k]>=self.thresholds[k]) for k in LABELS})
        return {'dense':dense,'dense_probabilities':{k:probabilities[k] for k in LABELS},'dense_thresholds':self.thresholds.copy()}


def summarize_local(vector):
    candidates=', '.join(k for k,v in validate_vector(vector).items() if v)
    return ('DenseNet121 CPU classification only. Candidate labels above their validation thresholds: '
            +(candidates or 'none')+'. These are unverified model outputs, not medical findings. '
            'Labels below threshold are not confirmed absent. MedGemma, OR fusion and generated radiology report were not run. '
            'Retrieved excerpts describe other studies, not the submitted image.')
