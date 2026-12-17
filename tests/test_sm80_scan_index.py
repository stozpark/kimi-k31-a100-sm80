import json
from pathlib import Path
import runpy
import struct
import tempfile
import unittest

scan=runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/kimi_a100_address_state_checks.py"))["scan_checkpoint"]


class Scan(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.names={"e.weight":"w.safetensors","e.weight_scale_inv":"s.safetensors"}
        self.put("e.weight","U8",b"\x88"*16+b"\x01"*16)
        self.put("e.weight_scale_inv","F8_E8M0",bytes([1,254]))

    def put(self,key,dtype,data):
        h=json.dumps({key:dict(dtype=dtype,shape=[1,len(data)],data_offsets=[0,len(data)])}).encode()
        (self.root/self.names[key]).write_bytes(struct.pack("<Q",len(h))+h+data)

    def index(self):
        (self.root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":self.names}))

    def test_coverage(self):
        self.assertEqual(scan(self.root)["status"],"INCONCLUSIVE")
        self.index()
        self.assertEqual(scan(self.root)["status"],"NO_EXCEPTIONS_IN_MATCHED_LAYOUTS")
        self.names["extra"]="absent.safetensors"
        self.index()
        self.assertEqual(scan(self.root)["missing_shards"],["absent.safetensors"])
        self.assertEqual(scan(self.root)["status"],"INCONCLUSIVE")

    def test_bad_codes(self):
        self.index()
        self.put("e.weight_scale_inv","U8",bytes([0,0]))
        r=scan(self.root)
        self.assertEqual(r["status"],"ZERO_CODE_FOUND")
        self.assertEqual(r["counts"]["zero_scale_nonzero_weight"],1)
        self.put("e.weight_scale_inv","U8",bytes([255,0]))
        self.assertEqual(scan(self.root)["status"],"NAN_CODE_FOUND")

    def test_truncated(self):
        self.index()
        p=self.root/"s.safetensors"
        p.write_bytes(p.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError,"truncated"):
            scan(self.root)
