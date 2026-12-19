"""One local PCM16 stream for the Node suppression client."""
import sys
import onnxruntime as ort

from . import NoiseSuppression, PACKET
from ..runtime import Cuewise


def run():
    ort.set_default_logger_severity(3)
    # Keep only the spectral weights and stream state after reading the file.
    ns = NoiseSuppression(Cuewise.load(sys.argv[1],threads=1))
    src,dst = sys.stdin.buffer,sys.stdout.buffer
    dst.write(b"NS01")
    dst.flush()
    while op := src.read(1):
        if op==b"F":
            dst.write(ns.finish())
            dst.flush()
            return
        if op!=b"P":
            raise ValueError("unknown filter command")
        audio,_ = ns.push(src.read(2*PACKET))
        dst.write(audio)
        dst.flush()


if __name__=="__main__":
    run()
