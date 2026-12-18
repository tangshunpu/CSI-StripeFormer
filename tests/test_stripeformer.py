"""Model, metric and release checks that do not require the dataset."""

import csv
import hashlib
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat
from torch import nn

from dataset.cost2100 import load_test
from models.stripeformer import CSIStripeFormer, HybridAttention
from utils import evaluate, load_model

ROOT = Path(__file__).resolve().parents[1]


class StripeFormerTests(unittest.TestCase):
    @torch.no_grad()
    def test_cost2100_settings(self):
        x = torch.rand(1, 2, 32, 32)
        for scenario, patch in (("in", 4), ("out", 2)):
            for cr in (4, 8, 16, 32, 64):
                with self.subTest(scenario=scenario, cr=cr):
                    model = CSIStripeFormer(cr, scenario).eval()
                    output_bn = model.decoder[-2][1]
                    self.assertIsInstance(output_bn, nn.BatchNorm2d)
                    self.assertTrue(output_bn.weight.requires_grad)
                    for bn in (m for m in model.modules() if isinstance(m, nn.BatchNorm2d)):
                        scale = 0.025 if bn is output_bn else 1.0
                        torch.testing.assert_close(bn.weight, torch.full_like(bn.weight, scale))
                        torch.testing.assert_close(bn.bias, torch.zeros_like(bn.bias))
                    code = model.encoder(x)
                    self.assertEqual(code.shape, (1, 2048 // cr))
                    self.assertEqual(model.decoder[1].embed.stride, (patch, patch))
                    y = model.decoder(code)
                    self.assertEqual(y.shape, x.shape)
                    self.assertTrue(((0 <= y) & (y <= 1)).all())

    def test_stripes_restore_spatial_order(self):
        # Zero queries, keys and positional weights give uniform averaging in each stripe.
        attn = HybridAttention(dim=8, heads=4, width=2)
        lepe = nn.Conv2d(4, 4, 3, padding=1, groups=4, bias=False)
        nn.init.zeros_(lepe.weight)
        v = torch.arange(64, dtype=torch.float32).reshape(1, 4, 4, 4)
        qkv = torch.cat((torch.zeros_like(v), torch.zeros_like(v), v), dim=-1)
        for rows, cols in ((2, 4), (4, 2)):
            expected = torch.empty_like(v)
            for i in range(0, 4, rows):
                for j in range(0, 4, cols):
                    window = v[:, i:i + rows, j:j + cols]
                    expected[:, i:i + rows, j:j + cols] = window.mean(dim=(1, 2), keepdim=True)
            y = attn._stripes(qkv, rows, cols, lepe)
            torch.testing.assert_close(y.reshape_as(v), expected)

    def test_residual_cross_attention(self):
        attn = HybridAttention(dim=8, heads=2, width=1)
        a, d = torch.randn(2, 2, 5, 4)
        q, k = attn.cross_qk(d).chunk(2, dim=-1)
        expected = (q @ k.transpose(-1, -2)).softmax(-1) @ attn.value_h(a) + a
        torch.testing.assert_close(attn._cross(a, d, attn.value_h), expected)

    def test_evaluation_groups_are_independent_of_memory_budget(self):
        x = torch.ones(400, 2, 32, 32)
        x[200:] = 0.75
        # A prediction of zero gives linear ratios of 4 and 9 in the two groups.
        for size in (200, 33):
            scores = evaluate(ZeroPrediction(), x, "cpu", batch_size=size)
            self.assertAlmostEqual(scores.nmse_db, 10 * math.log10(6), places=5)
            self.assertAlmostEqual(scores.global_db, 10 * math.log10(6.5), places=5)
            self.assertIsNone(scores.rho)

    def test_complex_channel_order_and_correlation(self):
        rng = np.random.default_rng(7)
        ht = rng.random((3, 2048))
        h = ht.reshape(3, 2, 32, 32) - 0.5
        hf = np.fft.fft(h[:, 0] + 1j * h[:, 1], n=257, axis=-1)[:, :, :125]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            savemat(root / "DATA_Htestout.mat", {"HT": ht})
            raw = root / "DATA_HtestFout_all.mat"
            savemat(raw, {"HF_all": hf.reshape(3, 4000)})
            x, ref = load_test(root, "out")
            scores = evaluate(nn.Identity(), x, "cpu", ref)
            self.assertAlmostEqual(scores.rho, 1.0, places=6)
            self.assertEqual(scores.nmse_db, -math.inf)
            savemat(raw, {"HF_all": hf[:2].reshape(2, 4000)})
            with self.assertRaises(ValueError):
                load_test(root, "out")

    def test_release_weights_and_protocols(self):
        with (ROOT / "results.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        manifest = (ROOT / "weights/SHA256SUMS").read_text().splitlines()
        hashes = {name: digest for digest, name in (line.split() for line in manifest)}
        self.assertEqual(len(hashes), 6)
        self.assertEqual({r["checkpoint"] for r in rows}, set(hashes))
        self.assertEqual(len(rows), 8)
        for name, digest in hashes.items():
            path = ROOT / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            model, info = load_model(path, torch.device("cpu"))
            self.assertTrue(all(torch.isfinite(v).all() for v in model.state_dict().values()))
            self.assertEqual(info["selection_split"], "val")
            for row in rows:
                if row["checkpoint"] == name:
                    self.assertEqual((row["scenario"], int(row["cr"]), int(row["epoch"])),
                                     (info["scenario"], info["cr"], info["epoch"]))
                    self.assertEqual(float(row["val_db"]), info["val_nmse"])
        for cr in ("4", "16"):
            outdoor = {r["protocol"]: r for r in rows if r["cr"] == cr and r["scenario"] == "out"}
            original = outdoor["reproduction"]["checkpoint"]
            self.assertEqual(original, outdoor["zero-shot"]["checkpoint"])
            self.assertNotEqual(original, outdoor["ft100"]["checkpoint"])


class ZeroPrediction(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)
