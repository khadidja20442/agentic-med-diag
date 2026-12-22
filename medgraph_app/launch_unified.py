"""Open the local UI after the same-origin unified server becomes ready."""
import json, os, socket, threading, time, urllib.request, webbrowser
import uvicorn

def main():
    url='http://127.0.0.1:8000'
    with socket.socket() as s:
        try: s.bind(('127.0.0.1',8000))
        except OSError: raise SystemExit('Port 8000 already in use. Stop the old MedGraphRAG server first.')
    if os.getenv('MEDGRAPH_OPEN_BROWSER','1')=='1':
        def open_when_ready():
            for _ in range(80):
                try:
                    with urllib.request.urlopen(url+'/api/health',timeout=1) as response:
                        if json.load(response).get('mode')=='unified':
                            webbrowser.open(url)
                            return
                except (OSError,ValueError): pass
                time.sleep(.5)
        threading.Thread(target=open_when_ready,daemon=True).start()
    uvicorn.run('medgraph_app.server:app',host='127.0.0.1',port=8000)

if __name__=='__main__': main()
