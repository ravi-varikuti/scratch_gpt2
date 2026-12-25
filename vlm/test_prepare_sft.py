"""Generated offline fixtures covering each source and image-grouped splitting."""
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from vlm.prepare_sft import (
    SOURCES, build, build_embodied_synth, check_files,
    normalize_robopoint_turns, split, qa, share_dialogue,
)


def png(i):
    f = io.BytesIO()
    Image.new("RGB", (8, 8), (i % 256, i // 256, 0)).save(f, "PNG")
    return f.getvalue()


class PreparationTest(unittest.TestCase):
    def test_all_sources(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            conv = qa("<image>\nWhich object?", "The cup.") + qa("What color?", "Red.")
            llava = []
            with ZipFile(root / "train2017.zip", "w") as z:
                for i in range(500):
                    name = f"train2017/{i}.jpg"
                    z.writestr(name, png(i))
                    llava.append(dict(image="coco/" + name, conversations=conv))
                llava.append(dict(image="gqa/skipped.jpg", conversations=conv))
            (root / "llava_v1_5_mix665k.json").write_text(json.dumps(llava))
            for kind in ["object_ref", "region_ref"]:
                pq.write_table(pa.Table.from_pylist([dict(sample_id=kind, images=[{"bytes": png(3)}],
                    conversations=[dict(role="user", content="point"), dict(role="assistant", content="(1,2)")])]),
                    root / f"shard_{kind}_0000.parquet")
            (root / "data/droid").mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist([dict(id="scene__episode__cam1", image={"bytes": png(500)},
                question="where?", answer="(10,20)")]), root / "data/droid/train-00000-000.parquet")
            for kind in ("trajectory", "affordance"):
                row = dict(image_path="robot#episode_1/frame_0.png", instruction="pick",
                           meta_data=dict(original_width=8, original_height=8),
                           trajectory=[[1, 1], [2, 2]], affordance=dict(x=1, y=2, width=2, height=3))
                path = root / kind / "images" / row["image_path"]
                path.parent.mkdir(parents=True)
                path.write_bytes(png(501))
                (root / kind / f"{kind}.json").write_text(json.dumps([row]))
            self.assertEqual(share_dialogue(row, "affordance")[1]["value"], "[125,250,375,625]")
            self.assertEqual(share_dialogue(row, "trajectory")[1]["value"], "[[125,125],[250,250]]")
            (root / "3D/image").mkdir(parents=True)
            (root / "3D/choice_qa.json").write_text(json.dumps([dict(image=["img.png"], conversations=conv)]))
            with tarfile.open(root / "3D/image/image.tar.gz", "w:gz") as tar:
                member = tarfile.TarInfo("image/img.png")
                raw = png(502)
                member.size = len(raw)
                tar.addfile(member, io.BytesIO(raw))
            for source in ("llava", "robopoint", "trace"):
                check_files(root, source, True)
            with self.assertRaises(ValueError):
                check_files(root, "robopoint", False)
            with self.assertRaises(ValueError):
                check_files(root, "trace", False)
            for source in SOURCES:
                build(root, out, source)
            counts = split(out, list(SOURCES))
            self.assertEqual(sum(sum(v.values()) for v in counts.values()), 506)
            digests = {}
            for key in counts:
                lines = (out / (key + ".jsonl")).read_text().splitlines()
                self.assertGreater(len(lines), 0)
                digests[key] = {json.loads(line)["image"] for line in lines}
            self.assertFalse(digests["train"] & digests["val"])
            record = json.loads((out / "llava.jsonl").read_text().splitlines()[0])
            self.assertEqual(len(record["conversations"]), 4)
            with ZipFile(out / record["archive"]) as z:
                self.assertEqual(z.read(record["image"]), png(0))

    def test_robopoint_norm_upsample_and_embodied(self):
        turns = qa("Point to the mug.", "[(0.421, 0.615), (0.500, 0.312)]")
        norm = normalize_robopoint_turns(turns)
        self.assertEqual(norm[1]["value"], "[[421,615],[500,312]]")
        self.assertIn("0 to 1000", norm[0]["value"])

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            synth_p = Path(tmp) / "embodied_shard_00.jsonl"
            with synth_p.open("w") as f:
                for i in range(10):
                    txt = f"### Robotics Task\nPick bolt {i}\n\n### Reasoning and Plan\n<think>Check clearance {i}</think>\n1. Grasp."
                    f.write(json.dumps({"id": f"e{i}", "text": txt}) + "\n")
            stats = build_embodied_synth([synth_p], out, cap=10)
            self.assertEqual(stats["counts"]["embodied_think"], 10)
            counts = split(out, ["embodied_think"], train_repeats={"embodied_think": 2})
            self.assertEqual(counts["train"]["embodied_think"] % 2, 0)
            self.assertEqual(counts["train"]["embodied_think"] // 2 + counts["val"]["embodied_think"], 10)
