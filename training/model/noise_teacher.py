"""Frozen DeepFilterNet3 encoder + ERB mask decoder as an offline teacher.

Use only their band-gain estimates, never the deep filtering decoder. The
16 kHz clips are interpolated to 48 kHz for the teacher's 20 ms transform.
"""
from pathlib import Path
import tarfile
import numpy as np
import onnxruntime as ort
from .integrity import sha

REV = "7b14b895fe7fc42cab72b4a4c1e49c982bd6404b"
ARCHIVE = Path("runs/full-v098/noise-lab/df3.tar.gz")
HASH = "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"


def bands():
    scale = 24.7*9.265
    edges = np.rint(np.expm1(np.linspace(0,np.log1p(24000/scale),33))*scale/50).astype(int)
    for i in range(1,len(edges)):
        edges[i] = max(edges[i],edges[i-1]+2)
    edges[-1] = 481
    return np.diff(edges)


class Teacher:
    def __init__(self):
        if sha(ARCHIVE)!=HASH:
            raise ValueError("unexpected DeepFilterNet3 archive")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        with tarfile.open(ARCHIVE) as t:
            def load(name):
                content = t.extractfile("tmp/export/"+name+".onnx").read()
                return ort.InferenceSession(content,options,providers=["CPUExecutionProvider"])
            self.encoder,self.decoder = load("enc"),load("erb_dec")
        self.widths = bands()
        self.band = np.repeat(np.arange(32),self.widths)
        self.window = np.sin(.5*np.pi*np.sin(np.pi*(np.arange(960)+.5)/960)**2)

    def predict(self,pcm):
        # Band-limited 3x interpolation. Zero padding keeps the two ends separate.
        x = np.pad(pcm,(160,640))
        f = np.fft.rfft(x)
        f[-1] *= .5
        audio = np.fft.irfft(f,n=3*len(x))*3
        frames = np.lib.stride_tricks.sliding_window_view(audio,960)[::480]
        z = np.fft.rfft(frames*self.window)/960
        idx = np.r_[0,np.cumsum(self.widths)[:-1]]
        erb = 10*np.log10(np.add.reduceat(abs(z)**2,idx,axis=1)/self.widths+1e-10)
        low = z[:,:96].copy()
        mean = np.linspace(-60,-90,32)
        norm = np.linspace(.001,.0001,96)
        for row,spec in zip(erb,low,strict=True):
            mean = .99*mean+.01*row
            norm = .99*norm+.01*abs(spec)
            row[:] = (row-mean)/40
            spec /= np.sqrt(norm)
        # Two frames of lookahead apply only to offline training targets.
        inp = dict(feat_erb=erb[None,None,2:].astype("f"),
                   feat_spec=np.stack((low.real,low.imag))[None,:,2:].astype("f"))
        states = self.encoder.run(None,inp)
        values = dict(zip((v.name for v in self.encoder.get_outputs()),states,strict=True))
        mask, = self.decoder.run(None,{v.name:values[v.name] for v in self.decoder.get_inputs()})
        # Map the band decoder to the Full graph's 8 ms hops and 62.5 Hz bins.
        index = np.arange(len(pcm)//128)*.8
        left = np.floor(index).astype(int)
        a = (index-left)[:,None]
        y = (1-a)*mask[0,0,left]+a*mask[0,0,left+1]
        gains = y[:,self.band[np.rint(np.arange(129)*1.25).astype(int)]]
        if not np.isfinite(gains).all() or gains.min()<0 or gains.max()>1:
            raise ValueError("invalid teacher")
        return gains
