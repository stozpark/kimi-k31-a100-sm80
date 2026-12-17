"""Offline SM80 conversion probe, requires NVRTC and cuobjdump. Not a throughput test."""
import argparse
import ctypes as C
from pathlib import Path
import re
import subprocess
import tempfile

REL = "csrc/quantization/marlin/dequant.h"
ROOT = Path(__file__).resolve().parents[1]


def probe(header):
    start = header.find("#if defined(KIMI_SM80_EXACT_E8M0)")
    sig = "template <>\n__device__ inline void dequant_fp8_scales<nv_bfloat162, vllm::kFE8M0fnu.id()>("
    if start == -1:
        start = header.index(sig)
    end = header.index("\n#endif\n",start)
    return ("using nv_bfloat162 = unsigned;\n" +
            header[start:end].replace(sig,"__device__ inline void convert(") + """
extern "C" __global__ void probe(const int* src, unsigned* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned v[2];
    convert(src[i], v);
    dst[2*i]=v[0];
    dst[2*i+1]=v[1];
}
""")


def assemble(lib, src, exact):
    prog = C.c_void_p()
    opts = [b"--gpu-architecture=sm_80",b"--std=c++17"]
    if exact:
        opts.append(b"-DKIMI_SM80_EXACT_E8M0=1")
    if lib.nvrtcCreateProgram(C.byref(prog), src.encode(), b"probe.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram")
    try:
        if lib.nvrtcCompileProgram(prog,len(opts),(C.c_char_p*len(opts))(*opts)):
            size=C.c_size_t()
            lib.nvrtcGetProgramLogSize(prog,C.byref(size))
            buf=C.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(prog,buf)
            raise RuntimeError(buf.value)
        size=C.c_size_t()
        if lib.nvrtcGetCUBINSize(prog,C.byref(size)):
            raise RuntimeError("no cubin")
        buf=C.create_string_buffer(size.value)
        if lib.nvrtcGetCUBIN(prog,buf):
            raise RuntimeError("cubin extraction")
        return buf.raw
    finally:
        lib.nvrtcDestroyProgram(C.byref(prog))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("upstream",type=Path)
    parser.add_argument("--nvrtc",default="libnvrtc.so.12")
    parser.add_argument("--dump",default="cuobjdump")
    a=parser.parse_args()
    lib=C.CDLL(a.nvrtc)
    result={}
    with tempfile.TemporaryDirectory() as d:
        for name,base in [("stock",a.upstream),("default",ROOT/"overlay"),("exact",ROOT/"overlay")]:
            binary=assemble(lib,probe((base/REL).read_text()), name=="exact")
            path=Path(d)/"probe.cubin"
            path.write_bytes(binary)
            dump=subprocess.check_output([a.dump,"-sass",str(path)],text=True)
            lines=re.findall(r"/\*[0-9a-f]+\*/\s+(.+?);",dump)
            lines=[line.strip() for line in lines]
            if "EXIT" not in lines:
                raise RuntimeError("missing EXIT")
            result[name]=lines[:lines.index("EXIT")+1]
            print(name,len(result[name]),"instructions through EXIT")
        if result["stock"]!=result["default"]:
            raise RuntimeError("default instruction stream changed")
        print("Default SASS matches stock")


if __name__=="__main__":
    main()
