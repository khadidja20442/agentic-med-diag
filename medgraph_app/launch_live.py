"""Run the live research UI only after actual GPU model initialization succeeds."""
import os


def preflight():
    import torch
    if os.getenv('MEDGRAPH_MODE')!='live': raise RuntimeError('Set MEDGRAPH_MODE=live')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable. Choose a GPU runtime with sufficient VRAM.')
    print('GPU:',torch.cuda.get_device_name(0),flush=True)
    from . import server
    server.knowledge(); server.ranker(); server.replay(); server.components()
    print('Loading DenseNet121 and MedGemma real weights...',flush=True)
    server.vision()
    print('GPU models loaded; live mode is ready for a research image.',flush=True)
    return server.app


def main():
    import uvicorn
    uvicorn.run(preflight(),host='127.0.0.1',port=8000)

if __name__=='__main__': main()
