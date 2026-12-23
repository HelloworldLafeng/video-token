"""Synthetic tests. No model, dataset, network or GPU."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import plan027 as p
import assets027 as assets
import execute027 as execute
import main027 as main
import report027 as report
import verify027 as verify
from stream import replay


def mock_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["question_id","time_stamp","task_type","question","options","answer","frames_required"])
    tasks = iter(t for t,n in p.TASKS.items() for _ in range(n))
    for i in range(1,501):
        for j,stamp in enumerate([7,6,7,7,7],1):
            t = next(tasks)
            w.writerow([f"Real-Time Visual Understanding_sample_{i}_{j}",f"00:00:0{stamp}",t,"Color?",
                        ["A. Blue","B. A. text","C. Red","D. Grey"],
                        "A" if t=="Counting" else "D","single"])
    return buf.getvalue().encode()


def mock_run(folder,exclude_332=False):
    raw = mock_csv()
    ann = folder/p.SB_CSV
    ann.parent.mkdir(exist_ok=True,parents=True)
    ann.write_bytes(raw)
    with patch.object(p,"ANN",p.ovo.digest(raw)),patch.object(p,"DATA",folder):
        run = p.Run("f"*40,exclude_332)
    run.target = folder/"summary.json"
    run.root = folder/"checkpoints"
    run.initialize(True)
    for i,video in enumerate(run.videos):
        qs = run.items[video]
        run.expected[i] = 4
        run.verified[i] = dict(digest="validated",prefixes=verify.prefixes([[j] for j in (0.,2.,4.,6.)],qs))
    run.verification = dict(frames=len(run.videos)*4)
    return run


def result(run,key,i):
    video = run.videos[i]
    answers = []
    for k,(prefix,q) in enumerate(zip(run.verified[i]["prefixes"],run.items[video]),1):
        a = dict(prefix,task=q["task"],answer=q["answer"],prediction="A",flush_s=.03,response_s=.08)
        if key.startswith("qwen") or key in ("ov_fluxmem","ov_vaster"):
            a.update(logits=[4.,3.,2.,1.],visual_tokens=392,input_tokens=412)
        if key.startswith("qwen"):
            a.update(forward=k,text_tokens=20,layout_sha256="x"*64)
            if key=="qwen_vaster":
                a.update(grids=4,grids_encoded=4,recent_samples=3,base_tokens=64,dense_tokens=588,
                         overlap=48,visual_tokens=604,input_tokens=624)
            else:
                a.update(grids=2,grids_encoded=2,odd_preview=False)
                if key=="qwen_hermes":
                    a.update(kv_min=392,kv_max=392)
                else:
                    a.update(memory_read_s=.02)
        if key=="ov_fluxmem":
            a.update(short_tokens=784,mid_tokens=0,long_tokens=0,visual_tokens=784,input_tokens=804)
        if key=="ov_vaster":
            a.update(base_tokens=64,extra_tokens=540,base_positions_sha256="x"*64,visual_tokens=604,
                     nonempty_frames=4,added=3,inputs=607,input_tokens=627)
        answers.append(a)
    return dict(row=key,method=p.ROWS[key],video=video,questions=answers,frames=4,decoder="auto8",
                input_digest="validated",run=run.identity,torch="2.4.1+cu121",arm="E",single_readouts=5,
                kv_s=.25,write_s=.5,compression_s=None if key=="ov_rekv" else .25,wall_s=1.,decode_s=.1,
                gpu="A100",gpu_class="idle",gpu_index="5",min_free_mib=40000,max_outside_mib=900,
                reserved_panel=i in run.panel,peak_bytes=2**34,peak_reserved_bytes=2**34)


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_real_time_options_order_and_label(self):
        run = mock_run(self.folder)
        qs = run.items[run.videos[0]]
        self.assertEqual([q["id"][-1] for q in qs],list("21345"))
        self.assertEqual(p.ovo.prompt(qs[0]),"Color?\nA. Blue\nB. A. text\nC. Red\nD. Grey\nAnswer with the option letter only.")
        self.assertEqual(len(run.panel),128)
        self.assertEqual(tuple(p.ROWS.values())[:5],p.ov.METHODS)
        with self.assertRaises(ValueError):
            p.roster(b"wrong")

    def test_no_future_frames_or_exposed_answers(self):
        questions = mock_run(self.folder).items["sample_1/video.mp4"]
        class Backend:
            kv_s,compression_s = .1,.1
            def reset(self,video):
                self.seen = []
                self.during = []
            def write(self,batch):
                self.seen.extend(batch)
            def answer(self,q):
                self.during.append((set(q),list(self.seen)))
                return "A"
            def read_stats(self):
                return {}
        def frame(stamp):
            return SimpleNamespace(to_image=lambda:SimpleNamespace(convert=lambda fmt:stamp))
        model = Backend()
        data = replay(model,[(s,frame(s)) for s in (0,2,4,6,8)],questions,lambda:0,"dummy")
        self.assertEqual([q["frames"] for q in data["questions"]],[4]*5)
        self.assertEqual(model.during,[({"id","options","text"},[0,2,4,6])]*5)

    def test_complete_eight_rows_through_historical_validators(self):
        run = mock_run(self.folder)
        run.read = lambda key,i:run.validate(key,i,result(run,key,i))
        with redirect_stdout(io.StringIO()):
            summary = report.summarize(run)
        self.assertEqual(len(summary["table"]),8)
        self.assertEqual(len(summary["question_inputs"]),2500)
        rows = list(csv.DictReader(io.StringIO(run.target.with_suffix(".csv").read_text(encoding="utf8"))))
        self.assertEqual(len(rows),8)
        self.assertEqual(rows[6]["method"],"FluxMem")
        self.assertEqual(rows[-1]["encoding"],"single")
        self.assertEqual(rows[-1]["backbone"],p.BACKBONES["qwen"])
        self.assertEqual([int(r["projected_tokens"]) for r in rows],[392000]*5+[196000]*2+[392000])
        for row in rows:
            self.assertEqual(float(row["Real_Time_pct"]),100*188/2500)
            self.assertEqual(float(row["macro_pct"]),10.)
            self.assertEqual(float(row["peak_allocated_GiB"]),16.)
            self.assertEqual(float(row["response_ms"]),80.)
            self.assertAlmostEqual(float(row["end_to_end_s_per_min"]),60/7)
        self.assertEqual(json.loads(run.target.read_bytes())["videos"],500)

    def test_checkpoints_are_isolated_and_paired(self):
        run = mock_run(self.folder)
        for key in p.ROWS:
            x = result(run,key,0)
            p.save(run.path(key,0),x)
            self.assertNotIn(0,run.missing(key))
            self.assertIn(1,run.missing(key))
            self.assertEqual(run.read(key,0),x)
            x["questions"][0]["frames"] = 5
            with self.assertRaises(ValueError):
                run.validate(key,0,x)
        with self.assertRaises(ValueError):
            run.validate("ov_fluxmem",0,result(run,"qwen_fluxmem",0))
        with self.assertRaises(ValueError):
            report.score(result(run,"ov_rekv",0)["questions"])

    def test_excl332_uses_original_video_paths_and_all_2495_questions(self):
        run = mock_run(self.folder,True)
        self.assertNotEqual(p.workspace("abc"),p.workspace("abc",True))
        self.assertEqual(len(run.videos),499)
        self.assertEqual(run.nquestions,2495)
        self.assertEqual(run.videos[330:332],["sample_331/video.mp4","sample_333/video.mp4"])
        self.assertEqual(run.videos[-1],"sample_500/video.mp4")
        self.assertEqual(run.check_path(331).name,"video-0332.json")
        self.assertTrue(verify.special(Path(p.BAD_VIDEO)))
        self.assertFalse(verify.special(run.source(331)))
        self.assertEqual(set(run.config["excluded"]),{p.BAD_VIDEO})
        excluded = run.config["excluded"][p.BAD_VIDEO]["questions"]
        self.assertEqual(len(excluded),5)
        self.assertEqual(sum(run.config["tasks"].values()),2495)
        self.assertEqual(sum(run.config["source_tasks"].values()),2500)
        run.read = lambda k,i:run.validate(k,i,result(run,k,i))
        with redirect_stdout(io.StringIO()):
            summary = report.summarize(run)
        self.assertEqual(len(summary["question_inputs"]),2495)
        self.assertTrue(all(q["id"] not in summary["question_inputs"] for q in excluded))
        for item in summary["table"].values():
            self.assertEqual(item["timing"]["videos"],499)
            self.assertEqual(item["scores"]["questions"],2495)
            self.assertAlmostEqual(item["scores"]["accuracy"],100*188/2495)
            self.assertAlmostEqual(item["timing"]["prefix_minutes"],499*7/60)
        rows = list(csv.DictReader(io.StringIO(run.target.with_suffix(".csv").read_text(encoding="utf8"))))
        self.assertEqual(len(rows),8)
        self.assertEqual({(r["scope"],r["videos"],r["questions"]) for r in rows},
                         {("excl332","499","2495")})
        with self.assertRaises(ValueError):
            report.score(result(run,"ov_rekv",0)["questions"],run.task_counts)

    def test_resume_50_existing_videos_without_running_decode(self):
        raw = mock_csv()
        root = self.folder
        (root/p.SB_CSV).parent.mkdir(parents=True)
        (root/p.SB_CSV).write_bytes(raw)
        for n in range(301,351):
            clip = root/"videos"/f"sample_{n}"/"video.mp4"
            clip.parent.mkdir(parents=True)
            clip.write_bytes(b"existing")
        pending = []
        def restore(archive,videos,keys,reserve):
            pending.extend(keys)
            archive.parent.mkdir(parents=True,exist_ok=True)
            archive.touch()
        with patch.object(assets,"DATA",root),patch.object(p,"DATA",root),patch.object(p.ovo,"ASSETS",root), \
                patch.object(assets,"STAGE",root/".archives"/"027"),patch.object(p,"ANN",p.ovo.digest(raw)), \
                patch.object(assets,"fetch"),patch.object(assets,"unpack",restore), \
                patch.object(verify,"verify_one") as checked,redirect_stdout(io.StringIO()):
            run = assets.restore("f"*40,True)
            checked.assert_not_called()
        self.assertEqual(len(pending),450)
        self.assertEqual(set(pending),{v for v in run.videos if not (root/"videos"/v).exists()})
        self.assertEqual((root/"videos"/p.BAD_VIDEO).read_bytes(),b"existing")

    def test_worker_environment(self):
        job = dict(index="5",uuid="GPU-5",tier="idle")
        with patch.dict("os.environ",dict(PYTHONPATH="other",QWEN_DEPS="isolated")):
            for key in p.ROWS:
                env = execute.worker_env(job,False,key)
                self.assertEqual(env.get("PYTHONPATH"),None if key.startswith("ov") else "isolated")
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"],"GPU-5")

    def test_bad_packet_never_shifts_time(self):
        def fail():
            raise ValueError("bad packet")
        def ok(n):
            return SimpleNamespace(decode=lambda:[SimpleNamespace(pts=n,is_corrupt=False)])
        container = SimpleNamespace(demux=lambda v:iter((ok(3),SimpleNamespace(decode=fail,pts=4),ok(8))))
        info = {}
        self.assertEqual([f.pts for f in verify.packets(container,None,info,ValueError)],[3,8])
        self.assertEqual(info["invalid_packets"],[[1,4]])
        with self.assertRaises(ValueError):
            list(verify.packets(container,None,{},KeyError))

    def test_download_only_requested_member_and_reserve(self):
        self.assertEqual(sorted(assets.PACKS),list(range(1,501,50)))
        self.assertEqual(next(iter(assets.PACKS)),301)
        archive = self.folder/"test.zip"
        name = "sample_332/video.mp4"
        target = self.folder/name
        with zipfile.ZipFile(archive,"w") as z:
            z.writestr(name,b"synthetic")
            z.writestr("../ignored",b"invalid")
        with self.assertRaises(RuntimeError):
            assets.unpack(archive,self.folder,[name],2**62)
        self.assertFalse(target.exists())
        assets.unpack(archive,self.folder,[name],0)
        self.assertEqual(target.read_bytes(),b"synthetic")
        with self.assertRaises(ValueError):
            assets.unpack(archive,self.folder,[name],0)

    def test_repeat_registration(self):
        old = main.PENDING+"\n\n## 027 test\n\n## 028 next\n"
        doc = "doc/experiments.md"
        new = main.edits(doc,old,"- report.json","report.json")
        self.assertIn(main.DONE,new)
        self.assertEqual(new,main.edits(doc,new,"- report.json","report.json"))
        self.assertLess(new.index("report.json"),new.index("## 028"))


if __name__=="__main__":
    unittest.main()
