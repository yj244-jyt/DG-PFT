"""CPU checks for public inputs, reported metrics, and archive extraction."""
import csv
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_metrics_match_archived_per_image_rows(self):
        summary = json.loads((ROOT / 'results/benchmark/summary.json').read_text())
        with (ROOT / 'results/benchmark/per_image.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 438)
        for model in ('DG-PFT 50K', 'PFT-light 50K'):
            selected = [r for r in rows if r['model'] == model]
            self.assertEqual(len(selected), 219)
            for public, original in [('psnr', 'psnr'), ('ssim', 'ssim'), ('lpips', 'lpips'), ('ori_mae', 'l1')]:
                mean = sum(float(r[original]) for r in selected) / len(selected)
                self.assertAlmostEqual(mean, summary['results'][model]['all_219'][public], places=6)

    def test_manifest_is_portable_and_complete(self):
        manifest = json.loads((ROOT / 'results/benchmark/input_manifest.json').read_text())
        records = manifest['records']
        self.assertEqual(len(records), 219)
        self.assertEqual(len({(r['dataset'], r['name']) for r in records}), 219)
        for dataset, count in manifest['datasets'].items():
            self.assertEqual(sum(r['dataset'] == dataset for r in records), count)
        for record in records:
            for key in ('lr', 'gt', 'reference'):
                self.assertFalse(Path(record[key]).is_absolute())
                self.assertNotIn('..', Path(record[key]).parts)
                self.assertEqual(len(record['hashes'][key]), 64)

    def test_archive_traversal_is_rejected(self):
        from scripts.download_assets import safe_extract
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'bad.tar.gz'
            with tarfile.open(archive, 'w:gz') as stream:
                member = tarfile.TarInfo('../escape.txt')
                member.size = 4
                stream.addfile(member, io.BytesIO(b'bad!'))
            with self.assertRaises(ValueError):
                safe_extract(archive, root / 'data')
            self.assertFalse((root / 'escape.txt').exists())

    def test_ablations_have_no_machine_paths(self):
        import yaml
        for path in (ROOT / 'configs').rglob('*.yml'):
            text = path.read_text()
            self.assertNotIn('/home/', text)
            self.assertNotIn('/mnt/', text)
            self.assertIsInstance(yaml.safe_load(text), dict)


if __name__ == '__main__':
    unittest.main()
