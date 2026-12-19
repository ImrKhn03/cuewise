"""Single-call, local binary pipe for the JS digit preview. No audio logging."""
import struct
import sys
import onnxruntime as ort
from ..runtime import Cuewise, WINDOW
from . import DigitPreview


def run():
    ort.set_default_logger_severity(3)
    threads = int(sys.argv[2]) if len(sys.argv)>2 else 4
    if not 1<=threads<=64:
        raise ValueError("invalid thread count")
    engine = Cuewise.load(sys.argv[1],threads=threads)
    stream = DigitPreview(engine)
    src, dst = sys.stdin.buffer, sys.stdout.buffer
    try:
        dst.write(b"RDY2"+struct.pack("<I",stream.block_bytes))
        dst.flush()
        while header := src.read(5):
            op,n = struct.unpack("<BI",header)
            if op==2 and n==0:
                out = stream.finish()
            elif op in (3,4) and n==0:
                stream.set_private(op==3)
                out = b""
            elif op in (0,1) and 0<n<=2*WINDOW and not n%2:
                samples = src.read(n)
                if len(samples)!=n:
                    raise ValueError("truncated packet")
                out = stream.push(samples,force_mute=bool(op))
            else:
                raise ValueError("invalid packet")
            dst.write(struct.pack("<I",len(out))+out)
            dst.flush()
            if op==2:
                break
    finally:
        stream.close()


if __name__=="__main__":
    try:
        run()
    except Exception:
        sys.exit("Digit preview failed. Discard pending speech.")
