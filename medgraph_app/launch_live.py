"""Start only after the selected models have been initialized."""
import os

def preflight():
    import torch
    if os.getenv('MEDGRAPH_MODE')!='live': raise RuntimeError('Set MEDGRAPH_MODE=live')
    from . import server
    if server.vision_backend()=='gpu':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable. Use the CPU GGUF launcher or GPU runtime.')
        print('GPU:',torch.cuda.get_device_name(0),flush=True)
    else:
        torch.set_num_threads(4)
        print('CPU: quantized MedGemma via local llama.cpp',flush=True)
    server.knowledge(); server.ranker(); server.replay(); server.components()
    print('Loading/checking real models...',flush=True)
    server.vision()
    print('Configured models ready; analyze an image to verify inference.',flush=True)
    return server.app

def main():
    import uvicorn
    uvicorn.run(preflight(),host='127.0.0.1',port=8000)

if __name__=='__main__': main()
