"""Small CPU-only checks including a local bare Git remote. No data or GPUs required."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import requests

import assets023 as assets
import execute023 as execute
import main023 as main
import plan023 as plan
import report023 as report


def question(task, i, key):
    return dict(id=f"{task}/{i:05d}", source="item"+str(i), options=["x", "y"], answer="A", key=key,
                blank_options=[], duplicate_answer=False)


def fake_record(run, key, qs, frames=7):
    # Last frame deliberately gets no sparse tokens. The final partial window still contributes 64.
    points = sorted(w*784+i for w in plan.expected_windows(key, frames) for i in range(64))
    layout = plan.layout_stats(plan.locations(points, frames))
    rows = []
    for q in qs:
        reads = {}
        for arm in plan.ARMS:
            right = arm != "recent3"
            shape = layout[arm]
            reads[arm] = dict(prediction="A" if right else "B", correct=right,
                              logits=[1., 0.] if right else [0., 1.],
                              input_tokens=10+shape["tokens"]+shape["frames"]-1)
        rows.append(dict(id=q["id"], source=q["source"], options=2, text_tokens=10, reads=reads,
                         blank_options=q["blank_options"], duplicate_answer=q["duplicate_answer"]))
    return dict(key=key, frames=frames, run=run.identity, layout=layout, last_pts=(frames-1)*2,
                trace="0"*64, questions=rows, positions=points, positions_sha256=plan.fingerprint(points))


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root/"repo"
        self.repo.mkdir()
        for module, name, path in ((main,"ROOT",self.repo), (plan,"ROOT",self.repo),
                                   (plan,"HERE",self.repo/"exp"), (report,"HERE",self.repo/"exp")):
            mock = patch.object(module, name, path)
            mock.start()
            self.addCleanup(mock.stop)
        (self.repo/"exp").mkdir()
        self.a = plan.Run("d"*40, "a")
        self.b = plan.Run("d"*40, "b")

    def test_mirror_is_explicit_and_file_scoped(self):
        prefix = f"/datasets/{plan.dl.REPO}/resolve/{plan.dl.REV}/MLVU/"
        url = assets.MIRROR+prefix+"json/1_plotQA.json"
        with requests.Session() as session:
            session.trust_env = False
            def auth(address):
                req = session.prepare_request(requests.Request("GET", address))
                return req.headers.get("Authorization")
            with patch.object(assets, "os", SimpleNamespace(environ={"HF_TOKEN":"hf_personal"})):
                assets.configure_auth(session, assets.MIRROR)
                self.assertIsNone(auth(url))
            with self.assertRaises(ValueError):
                assets.MirrorFiles("https://hf-mirror.com.example.invalid", "hf_demo")
            fake_os = SimpleNamespace(environ={"MLVU_MIRROR_AUTH":"fd3"},
                                      fdopen=lambda *args, **kwargs: io.StringIO("hf_demo\n"))
            with patch.object(assets, "os", fake_os):
                assets.configure_auth(session, assets.MIRROR)
            self.assertEqual(auth(url), "Bearer hf_demo")
            self.assertEqual(auth(assets.MIRROR+prefix+"video/2_needle/needle_0.mp4"), "Bearer hf_demo")
            for endpoint in ("https://other.invalid", "http://hf-mirror.com", plan.dl.OFFICIAL):
                self.assertIsNone(auth(endpoint+prefix+"json/1_plotQA.json"))
            self.assertIsNone(auth(assets.MIRROR+"/api/datasets/MLVU/MVLU"))
            self.assertIsNone(auth(url.replace(plan.dl.REV, "main")))
            self.assertTrue(session.should_strip_auth(url, "https://cdn.example.invalid/asset"))

    def write(self, run):
        groups = {}
        for task in plan.BATCHES[run.batch]:
            key = hashlib.sha256(task.encode()).hexdigest()
            qs = [question(task, i, key) for i in range(int(task[0]))]
            groups[key] = qs
            plan.save(run.checkpoint(key), fake_record(run, key, qs))
        return groups

    def test_short_tail_and_capped_sparse_storage(self):
        for frames in (1, 3, 4, 5, 7, 256, 257, 1001):
            row = fake_record(self.a, "vid", [question("2_needle", 0, "vid")], frames)
            pts = row.pop("positions")
            plan.validate(row, "vid", pts, self.a.identity)
            view = plan.locations(pts, frames)
            self.assertEqual(len(view["sparse"]), 64*min((frames+3)//4,64))
            self.assertEqual(len(view["recent3"]), 196*min(frames,3))
            self.assertEqual(view["full"], sorted(set(pts) | set(view["recent3"])))
            self.assertEqual(view["full"] == view["recent3"], frames <= 3)

    def test_three_effective_inputs_and_separate_forwards(self):
        # A minimal NumPy stand-in for the tensor operations, no model weights or real video.
        class Array(np.ndarray):
            def to(self, device): return self
            def float(self): return self
            def flatten(self, lo, hi): return self.reshape(-1, self.shape[-1])
            def index_select(self, dim, order): return self[order]

        def tensor(data, device=None):
            return np.asarray(data).view(Array)

        torch = SimpleNamespace(tensor=tensor, equal=np.array_equal,
                                cat=lambda xs: np.concatenate(xs).view(Array))
        points = list(range(64))+list(range(784,848))
        recent = tensor(np.arange(784,1372).reshape(3,196,1))
        windows = [SimpleNamespace(positions=p, embeddings=tensor(p)[:,None])
                   for p in (points[:64], points[64:])]
        state = SimpleNamespace(seen=7, partial=None, memory=SimpleNamespace(read=lambda _:windows),
                                recent=recent, read=lambda:(tensor(list(range(64))+list(range(784,1372)))[:,None], {}))
        log = []
        def forward(inputs_embeds, use_cache):
            self.assertFalse(use_cache)
            log.append(inputs_embeds[0,:,0].tolist())
            return SimpleNamespace(last_hidden_state=inputs_embeds)

        lm = SimpleNamespace(model=forward, lm_head=lambda x: tensor([[1.,2.,0.,-1.]]))
        model = SimpleNamespace(device=None, language_model=lm, config=SimpleNamespace(video_token_index=9),
                                get_input_embeddings=lambda:lambda ids:ids[...,None])
        backend = SimpleNamespace(model=model, tokenizer=None, template=None, labels=[0,1,2,3], lf=[-1])
        def assemble(text, split, x, model, include_newline):
            return tensor(np.concatenate([text[:,:split],x,text[:,split:]],axis=1))
        from plan012 import study
        with patch.dict(sys.modules, {"torch":torch, "readout":SimpleNamespace(assemble=assemble)}), \
                patch.object(study,"split_prompt",return_value=([-2],[-3])):
            _, views, inputs = execute.inputs(state)
            reads, size = execute.answer(backend, dict(text="q",options=list("abcd")),views,inputs,0)
        self.assertEqual((len(log),size),(3,2))
        for i,arm in enumerate(plan.ARMS):
            self.assertEqual([x for x in log[i] if x>=0],views[arm])
            self.assertEqual(reads[arm]["prediction"],"B")
            self.assertEqual(log[i].count(-1),len(set(x//196 for x in views[arm]))-1)

    def test_blank_choice_keeps_all_letters_and_original_answer(self):
        item = dict(question="What happened?", candidates=["", "two", "three", "  "],
                    answer="two", video="1.mp4")
        files = {f"MLVU/video/{t}/1.mp4":(1, "video") for t in plan.TASKS}
        q = plan.parse("1_plotQA", 23, item, files)
        self.assertEqual(q["id"], "1_plotQA/00023")
        self.assertEqual(q["blank_options"], ["A", "D"])
        self.assertEqual(q["options"], ["", "two", "three", ""])
        self.assertEqual(plan.ovo.letters(q), "ABCD")
        self.assertIn("A. \nB. two\nC. three\nD. ", plan.ovo.prompt(q))
        self.assertEqual(q["answer"], "B")
        self.assertEqual(q["source"], plan.fingerprint(item))
        for i, letter in [(119,"C"), (313,"D")]:
            opts = list("wxyz")
            opts["ABCD".index(letter)] = ""
            q = plan.parse("3_ego", i, dict(item, candidates=opts, answer=""), files)
            self.assertEqual(q["answer"], letter)
            self.assertEqual(q["blank_options"], [letter])
        with self.assertRaisesRegex(ValueError, "empty or missing question"):
            plan.parse("1_plotQA", 23, dict(item, question=" "), files)
        item.update(answer="not an option")
        with self.assertRaisesRegex(ValueError, "answer not found"):
            plan.parse("1_plotQA", 23, item, files)

    def test_exact_match_precedes_stripping_and_last_exact_match_wins(self):
        files = {"MLVU/video/1_plotQA/1.mp4":(1, "video")}
        item = dict(question="q", candidates=["a", "b", "b", "c"], answer="b", video="1.mp4")
        q = plan.parse("1_plotQA", 335, item, files)
        self.assertTrue(q["duplicate_answer"])
        self.assertEqual(q["answer"], "C")
        item["candidates"][2] = " b "
        q = plan.parse("1_plotQA", 335, item, files)
        self.assertTrue(q["duplicate_answer"])
        self.assertEqual(q["answer"], "B")

    def test_real_task_counts_without_real_annotations(self):
        batches = {b:{t:[dict(task=t, blank_options=[], duplicate_answer=False)]*plan.TASK_COUNTS[t]
                      for t in tasks} for b, tasks in plan.BATCHES.items()}
        with patch("builtins.print") as log:
            assets.describe_roster(batches)
            self.assertIn("2174", log.call_args_list[0].args[0])
            self.assertIn("820 questions", log.call_args_list[1].args[0])
            self.assertIn("1354 questions", log.call_args_list[2].args[0])
        batches["b"]["3_ego"].pop()
        with self.assertRaisesRegex(ValueError, "题量"):
            assets.describe_roster(batches)

    def test_blank_flags_survive_archive_and_affect_no_denominators(self):
        groups = self.write(self.b)
        key = next(iter(groups))
        qs = groups[key]
        qs[0].update(blank_options=["B"], options=["x", ""])
        plan.save(self.b.checkpoint(key), fake_record(self.b, key, qs))
        data = report.archive(self.b, groups)
        self.assertEqual(data["videos"][0]["questions"][0]["blank_options"], ["B"])
        self.assertEqual(data["stats"]["1_plotQA"]["questions"], 1)
        self.assertEqual(set(data["stats"]["1_plotQA"]["methods"]), set(plan.ARMS))
        qs[0]["blank_options"] = []
        with self.assertRaisesRegex(ValueError, "Annotation flags"):
            report.read_archive(self.b, groups)

    def test_pinned_roster_and_option_order(self):
        root = self.root
        rows = []
        for task in plan.TASKS:
            name = f"MLVU/json/{task}.json"
            video = f"MLVU/video/{task}/1.mp4"
            raw = json.dumps([dict(question="q", candidates=[2,4,8,1], answer=8, video="1.mp4")]).encode()
            (root/name).parent.mkdir(exist_ok=True, parents=True)
            (root/name).write_bytes(raw)
            key = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
            rows.extend([(name,len(raw),key), (video,5,task if task[0] != "7" else "1_plotQA")])
        batches = plan.roster(rows, root)
        qs = batches["b"]["1_plotQA"]
        self.assertEqual(len(qs),2)
        self.assertEqual(qs[0]["answer"], "C")
        self.assertEqual(qs[0]["options"], ["2","4","8","1"])
        (root/name).write_bytes(b"x"*len(raw))
        with self.assertRaises(RuntimeError):
            plan.roster(rows, root)

    def test_missing_question_and_tampering(self):
        groups = self.write(self.a)
        key = next(iter(groups))
        report.archive(self.a, groups)
        with self.assertRaises(ValueError):
            report.read_archive(self.a, {k:q for k,q in groups.items() if k!=key})
        path = self.a.checkpoint(key)
        row = json.loads(path.read_text())
        row["questions"][0]["reads"].pop("sparse")
        plan.save(path, row)
        with self.assertRaises(ValueError):
            report.archive(self.a, groups)
        report.outputs(self.a)[1].write_bytes(b"truncated")
        with self.assertRaises(ValueError):
            report.read_archive(self.a, groups)

    def test_task_weighting_and_flips(self):
        a = report.archive(self.a, self.write(self.a))
        b = report.archive(self.b, self.write(self.b))
        self.assertNotIn("macro", a["stats"])
        self.assertNotIn("macro", b["stats"])
        rows = a["videos"] + b["videos"]
        rows[0]["questions"][0]["reads"]["recent3"]["correct"] = True
        stats = report.summarize(rows, plan.TASKS)
        self.assertAlmostEqual(stats["macro"]["methods"]["recent3"]["accuracy"],50/7)
        self.assertAlmostEqual(stats["micro"]["methods"]["recent3"]["accuracy"],100/28)
        self.assertEqual(stats["micro"]["full_minus"]["recent3"]["gains"],27)

    def test_release_only_unchanged_owned_paths(self):
        root = self.root/"data"
        self.a.root.mkdir(parents=True)
        name = "MLVU/video/2_needle/1.mp4"
        path = root/name
        path.parent.mkdir(parents=True)
        old = path.with_name("2.mp4")
        old.write_bytes(b"original")
        path.write_bytes(b"good")
        rows = [(name, 4, hashlib.sha256(b"good").hexdigest())]
        ledger = self.a.root/"created.jsonl"
        ledger.write_text(json.dumps([self.a.identity,str(root),name,assets.stamp(path)]))
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            assets.release_files(self.a, rows, root)
        self.assertTrue(path.exists())
        with self.assertRaises(ValueError):
            assets.owned_path(root, "MLVU/video/3_ego/1.mp4", "a")
        with self.assertRaises(ValueError):
            assets.owned_path(root, "MLVU/video/2_needle/../other.mp4", "a")
        path.write_bytes(b"good")
        ledger.write_text(json.dumps([self.a.identity,str(root),name,assets.stamp(path)]))
        assets.release_files(self.a, rows, root)
        assets.release_files(self.a, rows, root)
        self.assertFalse(path.exists())
        self.assertEqual(old.read_bytes(), b"original")

    def test_fetch_ledger_never_claims_preexisting_data(self):
        root = self.root/"mlvu"
        self.b.root.mkdir(parents=True)
        names = ["MLVU/video/1_plotQA/1.mp4", "MLVU/video/7_topic_reasoning/1.mp4"]
        rows = [(name, 4, hashlib.sha256(b"demo").hexdigest()) for name in names]
        original, linked = [root/name for name in names]
        original.parent.mkdir(parents=True)
        original.write_bytes(b"demo")
        with patch.object(assets,"DATA",root):
            assets.fetch_batch(self.b, rows, None, None, 0, 0)
            assets.fetch_batch(self.b, rows, None, None, 0, 0)
        self.assertTrue(linked.samefile(original))
        assets.release_files(self.b, rows, root)
        self.assertTrue(original.is_file())
        self.assertFalse(linked.exists())

    def test_offline_remote_confirmation_and_resume(self):
        repo = self.repo
        def git(*args):
            subprocess.run(["git", *args], cwd=repo, check=True, stdout=subprocess.PIPE)
        git("init","-q","-b","main")
        git("config","user.name","023 offline")
        git("config","user.email","offline@example.invalid")
        git("config","commit.gpgsign","false")
        git("config","core.autocrlf","false")
        git("init","--bare","-q",str(self.root/"remote.git"))
        git("remote","add","origin",str(self.root/"remote.git"))
        (repo/"doc").mkdir()
        for name in ("experiments.md","assets.md"):
            (repo/"doc"/name).write_text("Pre-existing rows\n",encoding="utf8")
        git("add","doc")
        git("commit","-q","-m","base")
        data = {"a":self.write(self.a), "b":self.write(self.b)}
        first = report.archive(self.a, data["a"])
        git("remote","set-url","origin",str(self.root/"missing.git"))
        with self.assertRaises(subprocess.CalledProcessError):
            main.register(self.a, first)
        with patch.object(main,"release_files") as remove:
            with self.assertRaises(subprocess.CalledProcessError):
                main.release(self.a, data, [])
            remove.assert_not_called()
        git("remote","set-url","origin",str(self.root/"remote.git"))
        main.register(self.a, first)
        commit = main.git("rev-parse","HEAD")
        main.register(self.a, first)
        self.assertEqual(main.git("rev-parse","HEAD"),commit)
        with patch.object(main,"release_files") as remove:
            main.release(self.a, data, [])
            remove.assert_called_once()
        second = report.archive(self.b, data["b"])
        scores = report.combine(self.b, report.read_archive(self.a), report.read_archive(self.b))
        main.register(self.b, second, scores)
        with patch.object(main,"release_files") as remove:
            main.release(self.b, data, [])
            remove.assert_called_once()
        self.assertEqual(scores["micro"]["questions"],28)
        self.assertEqual(scores["macro"]["methods"]["full"]["accuracy"],100)

    def test_streamingbench_scope(self):
        spec = importlib.util.spec_from_file_location("sb", Path(__file__).with_name("release-streamingbench.py"))
        sb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sb)
        root = self.root/"videos"
        video = root/"sample_1/video.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(b"video")
        video.with_name("other.mp4").write_bytes(b"keep")
        self.assertEqual(sb.scan(root, {"sample_1/video.mp4", "sample_2/video.mp4"}), [video])


if __name__ == "__main__":
    unittest.main()
