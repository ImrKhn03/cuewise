"""Project a single multilingual decoder step onto the existing 400 encoder states.

Only the first token is consumed, so self attention sees one value. In cross
attention, form K^T Q before touching the 400 states and average the original
states per head before multiplying by W_v. No full decoder cache, transcription
or per-frame [400,384] projections are needed.
"""
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open

from cuewise.languages import aliases
from model.integrity import sha
from regional_sources import CODES
from wide_sources import WORK, PINS

D=384
H=6
S=64
DIR=WORK/"donors/tiny"
CONFIG="a5d5325911f16e74001a72fa13d6e208eee51548f994646de1f4b4cc8b35b512"


def read():
    model=DIR/"model.safetensors"
    config=DIR/"generation_config.json"
    if sha(model)!=PINS["tiny"][-1] or sha(config)!=CONFIG:
        raise ValueError("changed multilingual source")
    info=json.loads(config.read_text())
    codes=list(CODES)
    table=aliases(codes)
    ids={table[k[2:-2]]:v for k,v in info["lang_to_id"].items() if k[2:-2] in table}
    # Whisper Tiny does not name Odia. Preserve the separate regional readout.
    if set(codes)-set(ids)!={"ori"} or len(set(ids.values()))!=len(ids):
        raise ValueError("unexpected token mapping")
    order=[c for c in codes if c in ids]
    with safe_open(model,framework="np") as f:
        weights={k.removeprefix("model.decoder."):f.get_tensor(k).astype("f",copy=False)
                 for k in f.keys() if k.startswith("model.decoder.") and "embed" not in k}
        token=f.get_tensor("model.decoder.embed_tokens.weight")
        start=info["decoder_start_token_id"]
        weights["start"]=token[start]+f.get_tensor("model.decoder.embed_positions.weight")[0]
        weights["projection"]=token[[ids[k] for k in order]].T.copy()
        weights["lang_index"]=np.array([codes.index(k) for k in order])
        for k in ("weight","bias"):
            weights["encoder."+k]=f.get_tensor("model.encoder.layer_norm."+k)
    return weights


def gelu(x):
    from math import erf as erf_number
    erf = np.vectorize(erf_number,otypes=[np.float32])
    return (.5*x)*(1+erf(x/np.sqrt(np.float32(2.))))


def norm(x,w,name):
    centered=x-np.mean(x,axis=-1,keepdims=True)
    var=(centered**2).mean(axis=-1,keepdims=True)
    return centered/np.sqrt(var+1e-5)*w[name+".weight"]+w[name+".bias"]


def linear(x,w,name):
    return x@w[name+".weight"].T+w[name+".bias"]


def step(w,states,*,mask=None,exact=False):
    if states.ndim!=3 or states.shape[2]!=D:
        raise ValueError("expected [batch,frames,384]")
    x=np.broadcast_to(w["start"],(len(states),D))
    views=[]
    pools=[]
    for i in range(4):
        p=f"layers.{i}."
        self_attn=p+"self_attn."
        y=norm(x,w,p+"self_attn_layer_norm")
        x=x+linear(linear(y,w,self_attn+"v_proj"),w,self_attn+"out_proj")
        y=norm(x,w,p+"encoder_attn_layer_norm")
        cross=p+"encoder_attn."
        q=linear(y,w,cross+"q_proj").reshape(-1,H,S)*.125
        k=w[cross+"k_proj.weight"].reshape(H,S,D)
        if exact:
            key=(states@k.reshape(D,D).T).reshape(len(x),-1,H,S)
            att=np.einsum("bhs,bths->bht",q,key)
        else:
            direction=np.einsum("bhs,hsd->bhd",q,k)
            att=direction@states.transpose(0,2,1)
        if mask is not None:
            att=np.where(mask[:,None,:],att,-1.e9)
        a=np.exp(att-att.max(-1,keepdims=True))
        a/=a.sum(axis=-1,keepdims=True)
        if exact:
            v=linear(states,w,cross+"v_proj").reshape(len(x),-1,H,S)
            z=np.einsum("bht,bths->bhs",a,v).reshape(-1,D)
        else:
            v=w[cross+"v_proj.weight"].reshape(H,S,D)
            pooled=a@states
            pools.append(pooled)
            z=np.einsum("bhd,hsd->bhs",pooled,v).reshape(-1,D)+w[cross+"v_proj.bias"]
        x=x+linear(z,w,cross+"out_proj")
        y=norm(x,w,p+"final_layer_norm")
        x=x+linear(gelu(linear(y,w,p+"fc1")),w,p+"fc2")
        views.append(x)
    removed=norm(x,w,"layer_norm")
    return removed@w["projection"],views,pools


def directions(w):
    """First decoder query is constant, so it can be folded into the key weights."""
    p="layers.0."
    x=w["start"]
    y=norm(x,w,p+"self_attn_layer_norm")
    x=x+linear(linear(y,w,p+"self_attn.v_proj"),w,p+"self_attn.out_proj")
    cross=p+"encoder_attn."
    q=linear(norm(x,w,p+"encoder_attn_layer_norm"),w,cross+"q_proj").reshape(H,S)*.125
    k=w[cross+"k_proj.weight"].reshape(H,S,D)
    return np.einsum("hs,hsd->dh",q,k)


def parity():
    w=read()
    rng=np.random.default_rng(20261217)
    for size in (1,4):
        for length in (40,400):
            x=norm(rng.normal(size=(size,length,D)).astype("f"),w,"encoder")
            full,_,_=step(w,x,exact=True)
            packed,_,_=step(w,x)
            diff=float(np.max(abs(full-packed)))
            print("decoder",size,length,"max diff",diff)
            if diff>.005 or not np.array_equal(full.argmax(1),packed.argmax(1)):
                raise ValueError("decoder factorization mismatch")


if __name__=="__main__":
    parity()
