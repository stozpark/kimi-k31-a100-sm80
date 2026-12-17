"""Compile the actual packed conversion body on the host, with BF16 bits as uint32."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class E8M0(unittest.TestCase):
    def test_packed_lanes(self):
        header = Path(__file__).resolve().parents[1]/"overlay/csrc/quantization/marlin/dequant.h"
        src = header.read_text()
        start = src.index("__device__ inline unsigned sm80_e8m0_bf16_pair")
        end = src.index("template <>",start)
        body = src[src.index("{",end):src.index("};",end)+1]
        program = src[start:end].replace("__device__", "") + """
using nv_bfloat162 = unsigned;
void convert(int q, unsigned *frag_b)
""" + body + """
#include <cmath>
#include <cstring>
unsigned ref(unsigned c) {
    if (c == 255) return 0x7fc0;
    float f = std::ldexp(1.f, int(c)-127);
    unsigned bits;
    std::memcpy(&bits, &f, sizeof f);
    return bits >> 16;
}
int main() {
    for (unsigned a=0;a<256;a++) for (unsigned b=0;b<256;b++) {
        unsigned x = a | ((255-b)<<8) | (b<<16) | ((255-a)<<24);
        unsigned out[2];
        convert(static_cast<int>(x),out);
        if (out[0] != (ref(a)|(ref(b)<<16)) ||
            out[1] != (ref(255-b)|(ref(255-a)<<16))) return 1;
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = str(Path(tmp)/"test")
            subprocess.run([shutil.which("c++") or "g++","-std=c++17","-O2","-x","c++","-","-o",exe],
                           input=program,text=True,check=True)
            subprocess.run([exe],check=True)
