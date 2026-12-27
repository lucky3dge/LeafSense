"""Automatic three-class CNN training based on the uploaded course notebook."""
from __future__ import annotations
import json, os, shutil
from pathlib import Path
BASE=Path(__file__).resolve().parent
CLASSES=['Healthy','Powdery','Rust']; IMAGE_SIZE=(225,225); BATCH=32
EXTS={'.jpg','.jpeg','.png','.webp','.bmp'}

def status(cb,state,msg,pct,**kw):
    if cb: cb(state,msg,pct,**kw)

def find_split(root,name):
    for p in [root/name/name,root/name,*root.rglob(name)]:
        if p.is_dir() and all((p/c).is_dir() for c in CLASSES): return p
    raise FileNotFoundError(f"Could not find {name} folders with Healthy, Powdery and Rust classes under {root}")

def get_dataset(cb):
    local=BASE/'Dataset'
    try:
        return {s:find_split(local,s) for s in ('Train','Validation','Test')}
    except Exception: pass
    status(cb,'downloading','Downloading Plant Disease Recognition dataset from Kaggle…',4)
    import kagglehub
    downloaded=Path(kagglehub.dataset_download('rashikrahmanpritom/plant-disease-recognition-dataset'))
    status(cb,'downloading','Dataset downloaded. Checking image folders…',20)
    return {s:find_split(downloaded,s) for s in ('Train','Validation','Test')}

def train(on_status=None):
    free_gb=shutil.disk_usage(BASE).free/(1024**3)
    if free_gb < 3.0:
        raise OSError(f"Not enough free disk space for training: only {free_gb:.1f} GB available. Free at least 3 GB, preferably 5 GB, then restart LeafSense.")
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import Callback,EarlyStopping,ReduceLROnPlateau
    status(on_status,'downloading','Checking dataset…',3)
    splits=get_dataset(on_status)
    for split,path in splits.items():
        for c in CLASSES:
            n=sum(1 for f in (path/c).rglob('*') if f.is_file() and f.suffix.lower() in EXTS)
            if not n: raise ValueError(f'No images found in {path/c}')
    aug=ImageDataGenerator(rescale=1./255,rotation_range=18,width_shift_range=.08,height_shift_range=.08,shear_range=.12,zoom_range=.15,horizontal_flip=True,fill_mode='nearest')
    plain=ImageDataGenerator(rescale=1./255)
    train_gen=aug.flow_from_directory(str(splits['Train']),target_size=IMAGE_SIZE,batch_size=BATCH,classes=CLASSES,class_mode='categorical',shuffle=True,seed=42)
    val_gen=plain.flow_from_directory(str(splits['Validation']),target_size=IMAGE_SIZE,batch_size=BATCH,classes=CLASSES,class_mode='categorical',shuffle=False)
    test_gen=plain.flow_from_directory(str(splits['Test']),target_size=IMAGE_SIZE,batch_size=BATCH,classes=CLASSES,class_mode='categorical',shuffle=False)
    status(on_status,'training',f'Training CNN on {train_gen.samples} images. This can take a while…',25,counts={'train':train_gen.samples,'validation':val_gen.samples,'test':test_gen.samples})
    model=tf.keras.Sequential([
        tf.keras.Input(shape=(225,225,3)),
        tf.keras.layers.Conv2D(32,3,activation='relu'),tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(64,3,activation='relu'),tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Flatten(),tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dropout(.25),
        tf.keras.layers.Dense(3,activation='softmax')])
    model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
    class Progress(Callback):
        def on_epoch_end(self,epoch,logs=None):
            logs=logs or {}; pct=25+int(65*(epoch+1)/12)
            status(on_status,'training',f"Training epoch {epoch+1}/12 · validation accuracy {logs.get('val_accuracy',0)*100:.1f}%",pct,epoch=epoch+1,epochs=12,train_accuracy=round(float(logs.get('accuracy',0))*100,2),validation_accuracy=round(float(logs.get('val_accuracy',0))*100,2))
    # Keep the best weights in memory; avoid a second large checkpoint file on disk.
    callbacks=[Progress(),EarlyStopping(monitor='val_loss',patience=4,restore_best_weights=True),ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=2,min_lr=1e-6)]
    history=model.fit(train_gen,validation_data=val_gen,epochs=12,callbacks=callbacks,verbose=1)
    status(on_status,'evaluating','Evaluating the model on the separate test set…',92)
    metrics=model.evaluate(test_gen,verbose=0,return_dict=True)
    model.save(str(BASE/'model.h5'),include_optimizer=False)
    (BASE/'class_names.json').write_text(json.dumps(CLASSES,indent=2))
    report={'framework':'TensorFlow','tensorflow_version':tf.__version__,'classes':CLASSES,'image_size':list(IMAGE_SIZE),'epochs_completed':len(history.history.get('loss',[])),'test_metrics':{k:float(v) for k,v in metrics.items()},'samples':{'train':train_gen.samples,'validation':val_gen.samples,'test':test_gen.samples}}
    (BASE/'training_report.json').write_text(json.dumps(report,indent=2))
    status(on_status,'ready','Training complete. Your model is ready.',100,metrics=report['test_metrics'],samples=report['samples'])
    return report
