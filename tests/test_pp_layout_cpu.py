"""CPU-only exact-bit tests for the committed PP layout/reference helpers."""
import importlib.util
from pathlib import Path
import sys
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    path = (Path(__file__).resolve().parents[1] / "overlay/vllm/distributed"
            / "pp_transport/sm80_pp_layout.py")
    spec = importlib.util.spec_from_file_location("sm80_pp_layout_cpu", path)
    layout = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = layout
    spec.loader.exec_module(layout)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class PacketLayoutTest(unittest.TestCase):
    def test_bitwise_roundtrip_and_padding(self):
        # Mixed dtypes, uneven fields, lane-local fields, noncontiguous
        # input, TP8/16 and every supported speculative row width.
        generator = torch.Generator().manual_seed(8173)
        def random_tensor(shape, dtype, noncontiguous=False):
            full = (*shape[:-1], shape[-1] * 2) if noncontiguous else shape
            n = 1
            for x in full:
                n *= x
            nbytes = n * torch.empty((), dtype=dtype).element_size()
            raw = torch.randint(0, 256, (nbytes,), dtype=torch.uint8,
                                generator=generator)
            tensor = raw.view(dtype).reshape(full)
            return tensor[..., ::2] if noncontiguous else tensor

        for tp in (8, 16):
            for rows in range(1, 9):
                with self.subTest(tp=tp, rows=rows):
                    fields = {
                        "hidden": random_tensor((rows, 128), torch.bfloat16),
                        "residual": random_tensor((rows, 3, 128), torch.float16, True),
                        "odd": random_tensor((rows, 3), torch.int32),
                        "aux": random_tensor((rows, 128), torch.float32),
                        "tiny": random_tensor((rows, 1), torch.int64),
                    }
                    slots, size = layout.packet_layout(layout.fields_of(fields),
                                                       rows, tp)
                    self.assertEqual(size % 16, 0)
                    packets, inputs = [], []
                    for rank in range(tp):
                        local = dict(fields)
                        for slot in slots:
                            key = slot.field.key
                            if not slot.split:
                                local[key] = random_tensor(fields[key].shape,
                                                           fields[key].dtype)
                        packet = torch.full((size,), 255, dtype=torch.uint8)
                        layout.pack_packet(local, packet, slots, size, tp, rank, False)
                        # Independent wire reference and padding check.
                        mask = torch.zeros(size, dtype=torch.bool)
                        for slot in slots:
                            t = local[slot.field.key]
                            ref = t.contiguous().reshape(-1).view(torch.uint8)
                            if slot.split:
                                width = len(ref) // tp
                                ref = ref[rank * width:(rank+1)*width]
                            lo, hi = slot.offset, slot.offset + slot.nbytes
                            self.assertTrue(torch.equal(packet[lo:hi], ref))
                            mask[lo:hi] = True
                        self.assertTrue(torch.all(packet[~mask] == 0).item())
                        packets.append(packet)
                        inputs.append(local)
                    gathered = torch.cat(packets)
                    for rank in range(tp):
                        out = {k: torch.empty_like(v, memory_format=torch.contiguous_format)
                               for k, v in fields.items()}
                        addresses = {k: t.data_ptr() for k, t in out.items()}
                        layout.unpack_packet(packets[rank], gathered, out,
                                             slots, size, tp, False)
                        for key, t in out.items():
                            expected = inputs[rank][key].contiguous()
                            self.assertTrue(torch.equal(t.reshape(-1).view(torch.uint8),
                                                        expected.reshape(-1).view(torch.uint8)))
                            self.assertEqual(t.data_ptr(), addresses[key])

    def test_invalid_layout(self):
        field = layout.Field("a", torch.bfloat16, (0,))
        for rows, tp in ((0, 8), (1, 0), (1, 8)):
            with self.assertRaises(ValueError):
                layout.packet_layout((field,), rows, tp)


if __name__ == "__main__":
    unittest.main()
