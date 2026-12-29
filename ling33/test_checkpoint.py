import unittest
from checkpoint import validate


class Headers(unittest.TestCase):
    def test_projections(self):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            shape = [4096, 1280] if proj == "down_proj" else [1280, 4096]
            for suffix, dtype, width in [
                ("weight", "F8_E4M3", 1),
                ("weight_scale_inv", "F32", 4),
            ]:
                dims = shape if width == 1 else [x // 128 for x in shape]
                key = f"model.layers.4.mlp.experts.17.{proj}.{suffix}"
                v = dict(
                    dtype=dtype, shape=dims, data_offsets=[0, width * dims[0] * dims[1]]
                )
                validate(key, v)
                for bad in [
                    dict(dtype="I8"),
                    dict(shape=dims[::-1]),
                    dict(data_offsets=[0, 5]),
                ]:
                    with self.assertRaises(ValueError):
                        validate(key, v | bad)


if __name__ == "__main__":
    unittest.main()
