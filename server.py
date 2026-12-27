from __future__ import annotations
import json, logging, os, socket, subprocess, sys, threading, time, webbrowser
from pathlib import Path
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError
import numpy as np

ROOT=Path(__file__).resolve().parent
UPLOADS=ROOT/'uploads'; UPLOADS.mkdir(exist_ok=True)
MODEL=ROOT/'model.h5'; CLASSES_FILE=ROOT/'class_names.json'; STATUS_FILE=ROOT/'training_status.json'
ALLOWED={'.jpg','.jpeg','.png','.webp','.bmp'}
app=Flask(__name__); app.config['MAX_CONTENT_LENGTH']=15*1024*1024
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
_model=None; _model_error=None; _training_started=False; _lock=threading.Lock()

def read_status():
    if STATUS_FILE.exists():
        try: return json.loads(STATUS_FILE.read_text())
        except Exception: pass
    return {'state':'ready' if MODEL.exists() else 'waiting','message':'Model available.' if MODEL.exists() else 'Preparing the model…','progress':0}

def classes():
    try:
        names=json.loads(CLASSES_FILE.read_text())
        if isinstance(names,list) and len(names)==3: return names
    except Exception: pass
    return ['Healthy','Powdery','Rust']

def load_model():
    global _model,_model_error
    if _model is not None: return _model
    if not MODEL.exists(): return None
    try:
        import tensorflow as tf
        _model=tf.keras.models.load_model(str(MODEL),compile=False)
        _model_error=None
        return _model
    except Exception as e:
        _model_error=f'{type(e).__name__}: {e}'; logging.exception('Model loading failed'); return None

def training_worker():
    global _training_started
    with _lock:
        if _training_started: return
        _training_started=True
    if MODEL.exists():
        write_status('ready','Trained model loaded.',100)
        return
    write_status('downloading','Downloading the training dataset. This may take a few minutes.',2)
    try:
        import train_model
        train_model.train(on_status=write_status)
        write_status('ready','Training complete. The model is ready for leaf analysis.',100)
        logging.info('Training completed successfully.')
    except Exception as e:
        logging.exception('Automatic training failed')
        message=f'{type(e).__name__}: {e}'
        if isinstance(e, OSError) and getattr(e, 'errno', None) == 28:
            message='Your Mac is out of disk space. Free at least 3 GB (5 GB recommended), then restart LeafSense.'
        write_status('needs_attention',message,0)

def write_status(state,message,progress=0,**extra):
    data={'state':state,'message':message,'progress':int(progress),'updated_at':time.time(),**extra}
    STATUS_FILE.write_text(json.dumps(data,indent=2))

@app.get('/')
def home(): return render_template('index.html')
@app.get('/api/status')
def status():
    data=read_status(); data['model_ready']=load_model() is not None
    data['classes']=classes(); return jsonify(data)
@app.post('/api/retrain')
def retrain():
    global _model,_model_error,_training_started
    if read_status().get('state') in ('downloading','training'):
        return jsonify(error='Training is already running.'),409
    _model=None; _model_error=None; _training_started=False
    try: MODEL.unlink(missing_ok=True)
    except OSError: pass
    threading.Thread(target=training_worker,daemon=True).start()
    return jsonify(ok=True,message='Training has started.')
@app.post('/api/predict')
def predict():
    upload=request.files.get('image')
    if not upload or not upload.filename: return jsonify(error='Choose a leaf photo first.'),400
    ext=Path(secure_filename(upload.filename)).suffix.lower()
    if ext not in ALLOWED: return jsonify(error='Please use a JPG, PNG, WEBP or BMP image.'),400
    path=UPLOADS/f'{time.time_ns()}{ext}'
    try:
        upload.save(path)
        with Image.open(path) as im:
            im=im.convert('RGB').resize((225,225))
            x=np.asarray(im,dtype=np.float32)/255.0
        model=load_model()
        if model is None:
            return jsonify(error='The model is not ready yet. Check the training status and try again.',status=read_status()),503
        probs=np.asarray(model.predict(np.expand_dims(x,0),verbose=0))[0]
        names=classes(); idx=int(np.argmax(probs))
        return jsonify(label=names[idx],confidence=round(float(probs[idx])*100,1),scores=[{'label':names[i],'value':round(float(probs[i])*100,1)} for i in range(len(names))])
    except (UnidentifiedImageError,OSError,ValueError): return jsonify(error='This file is not a readable image. Try another leaf photo.'),400
    except Exception as e:
        logging.exception('Prediction failed'); return jsonify(error=f'Prediction error: {type(e).__name__}: {e}'),500
    finally: path.unlink(missing_ok=True)
@app.errorhandler(413)
def too_large(_): return jsonify(error='Image is too large. Maximum size is 15 MB.'),413

def open_chrome(url):
    if sys.platform=='darwin':
        try:
            subprocess.Popen(['open','-a','Google Chrome',url],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); return
        except Exception: pass
    if sys.platform.startswith('win'):
        try: webbrowser.get('chrome').open_new_tab(url); return
        except Exception: pass
    for browser in ('google-chrome','google-chrome-stable','chromium','chromium-browser'):
        try: webbrowser.get(browser).open_new_tab(url); return
        except Exception: pass
    webbrowser.open_new_tab(url)

def start():
    port=5000
    try:
        with socket.socket() as s: s.bind(('127.0.0.1',port))
    except OSError:
        port=5001
    url=f'http://127.0.0.1:{port}'
    app.config['SERVER_NAME']=None
    threading.Thread(target=training_worker,daemon=True).start()
    def browser_later():
        time.sleep(1.3); open_chrome(url)
    threading.Thread(target=browser_later,daemon=True).start()
    print('\n'+'='*58+'\n  LEAFSENSE IS RUNNING\n  '+url+'\n  Training runs automatically in the background.\n  Keep this Terminal window open. Press Ctrl+C to stop.\n'+'='*58+'\n',flush=True)
    app.run(host='127.0.0.1',port=port,debug=False,use_reloader=False,threaded=True)
