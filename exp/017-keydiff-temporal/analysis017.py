"""Paired estimates for two selectors and the data for accuracy, cost and overlap plots."""
import csv
from collections import Counter

import numpy as np

from plan017 import (ANCHORS, CELLS, GROUPS, LABELS, METHODS, SEEDS, SIDE, TILE, WINDOW, require, save)
from selection016 import write_trace
from trace017 import load_trace, overlap


def outputs(run):
    base = run.result
    return [base]+[base.with_name(base.stem+s) for s in
                   ("-points.csv","-windows.npz","-examples.json","-examples.jpg")]


def example(video, arrays, end, row):
    i = arrays["ends"].tolist().index(end)
    masks = arrays["choices"][i,:,0]
    frames = []
    for f in range(WINDOW):
        a,b = [set((ids[ids//CELLS==f]%CELLS).tolist()) for ids in masks]
        index = end-WINDOW+f
        frames.append(dict(video=video, sample_index=index, pts_s=float(arrays["pts"][index]),
                           tile_xy=[f*TILE,row*TILE], keydiff_only=sorted(a-b),
                           temporal_only=sorted(b-a), shared=sorted(a&b)))
    return frames


def gallery(run, images, path, sheet):
    from PIL import Image
    canvas = Image.new("RGB",(WINDOW*TILE,max(1,len(images))*TILE))
    frames = []
    for row,(video,end) in enumerate(run.examples.items()):
        rgb, tiles = images[video]
        for frame,tile in zip(rgb,tiles,strict=True):
            canvas.paste(Image.fromarray(frame).resize((TILE,TILE),Image.Resampling.LANCZOS),
                         tuple(tile["tile_xy"]))
        frames.extend(tiles)
    canvas.save(sheet,quality=93,subsampling=0)
    save(path,dict(sheet=sheet.name,tile_px=TILE,grid=[SIDE,SIDE],
                   layout="zero-based cell = 14*y+x; tile_xy = top-left pixel; sample_index starts at 0",
                   frames=frames))


def window_rows(i, arrays):
    common,ceiling,counts = overlap(arrays["choices"])
    ends = arrays["ends"]
    # Use the same index in partial and complete calls. Delta coding keeps the export compact.
    cells = np.sort(arrays["choices"][:,:,0],axis=-1)
    deltas = np.diff(cells,axis=-1,prepend=np.zeros_like(cells[:,:,:1]))
    return dict(video_index=np.full(len(ends),i,dtype=np.uint16), ends=ends, first=arrays["first"],
                times_s=arrays["times_s"], common=common.astype("u1"), ceiling=ceiling.astype("u1"),
                anchor_counts=counts.astype("u1"), anchor_deltas=deltas, pts=arrays["pts"])


def ci(x):
    return np.percentile(x,[2.5,97.5]).tolist()


def timing_summary(times):
    if not len(times):
        return dict(calls=0)
    avg = times.mean(axis=0)*1000
    return dict(calls=len(times),selection_ms=avg[:,1].tolist(),score_ms=avg[:,0].tolist(),
                selection_speedup=float(avg[0,1]/avg[1,1]))


def estimates(run, correct, questions, data):
    # Resample whole videos jointly across methods, seeds and windows.
    n = len(questions)
    rng = np.random.default_rng(run.config["bootstrap_seed"])
    w = rng.multinomial(n,np.full(n,1/n),size=run.config["bootstrap_replicates"])
    hits = correct.mean(axis=1)
    acc = 100*hits.sum(axis=0)/questions.sum()
    acc_draw = 100*(w@hits)/(w@questions)[:,None]
    full = data["ends"]%WINDOW==0
    idx = data["video_index"][full]
    def totals(v):
        return np.bincount(idx,weights=v,minlength=n)
    counts = np.bincount(idx,minlength=n)
    times = data["times_s"][full]*1000
    require(len(times)>0, "No complete four-frame windows")
    t = times[:,:,1]
    num = w@counts
    good = num>0
    wt = w[good]
    ms = (wt@np.stack([totals(x) for x in t.T],axis=1))/num[good,None]
    points = {}
    for j,m in enumerate(METHODS):
        points[m] = dict(label=LABELS[m],accuracy_pct=float(acc[j]),accuracy_ci95=ci(acc_draw[:,j]),
                         selection_ms=float(t[:,j].mean()),selection_ci95_ms=ci(ms[:,j]),
                         score_ms=float(times[:,j,0].mean()),
                         rank_random_ms=float((t[:,j]-times[:,j,0]).mean()),
                         selection_median_ms=float(np.median(t[:,j])),
                         selection_p95_ms=float(np.percentile(t[:,j],95)))
    k = data["common"][full].astype(float)
    cap = data["ceiling"][full].astype(float)
    counts_by_frame = data["anchor_counts"][full].astype(float)
    chance = (counts_by_frame[:,0]*counts_by_frame[:,1]).sum(axis=1)/CELLS
    details = dict(mean_common=float(k.mean()),pct=float(100*k.mean()/ANCHORS),
                   ci95_pct=ci(100*(wt@totals(k))/num[good]/ANCHORS),
                   mean_jaccard=float(np.mean(k/(2*ANCHORS-k))),
                   histogram=np.bincount(k.astype(int),minlength=ANCHORS+1).tolist(),
                   mean_max_given_frame_counts=float(cap.mean()),
                   expected_common_uniform_given_frame_counts=float(chance.mean()))
    by_seed = {str(seed):dict(zip(METHODS,(100*correct[:,s].sum(axis=0)/questions.sum()).tolist()))
               for s,seed in enumerate(SEEDS)}
    first = data["first"]
    return dict(points=points,by_seed_pct=by_seed,overlap=details,
                complete_windows=len(k),selection_speedup=float(t[:,0].sum()/t[:,1].sum()),
                selection_speedup_ci95=ci(ms[:,0]/ms[:,1]),
                temporal_minus_keydiff_pp=float(acc[1]-acc[0]),
                delta_ci95_pp=ci(acc_draw[:,1]-acc_draw[:,0]),
                diagnostics=dict(all_calls=timing_summary(data["times_s"]),
                                 previews=timing_summary(data["times_s"][~full]),
                                 complete_by_first={m:timing_summary(data["times_s"][full&(first==j)])
                                                    for j,m in enumerate(METHODS)}))


def summarize(run):
    require(not run.pending(),"Missing videos or traces")
    target,points,windows,examples,sheet = outputs(run)
    target.parent.mkdir(parents=True,exist_ok=True)
    reference = {(r[0],r[1]):dict(zip(run.ref["prediction_columns"],r,strict=True))
                 for r in run.ref["predictions"]}
    rows, parts, images, devices = [], [], {}, []
    correct = np.zeros((len(run.videos),len(SEEDS),len(METHODS)),dtype=np.int16)
    questions = np.zeros(len(run.videos),dtype=np.int32)
    changed = np.zeros(len(SEEDS),dtype=int)
    for i,video in enumerate(run.videos):
        record = run.read(video)
        arrays = load_trace(run,record)
        parts.append(window_rows(i,arrays))
        devices.append([record["gpu_index"],record["gpu"],record["torch"]])
        if video in run.examples:
            tiles = example(video,arrays,run.examples[video],list(run.examples).index(video))
            images[video] = arrays["example_rgb"],tiles
        for q in record["questions"]:
            p = q["predictions"]
            ref = reference[i,q["id"]]
            require(all(q[k]==ref[k] for k in ("seen","time","answer","task")),
                    f"Different question prefix from 016: {q['id']}")
            rows.append([i,q["id"],q["task"],q["time"],q["seen"],q["answer"],*[p[g] for g in GROUPS]])
            questions[i] += 1
            for s,seed in enumerate(SEEDS):
                changed[s] += p[f"keydiff-{seed}"]!=ref[f"fresh-{seed}"]
                for j,m in enumerate(METHODS):
                    correct[i,s,j] += p[f"{m}-{seed}"]==q["answer"]
    data = {k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
    frames = np.array([run.lengths[v] for v in run.videos])
    data.update(frames=frames,correct=correct,questions=questions,videos=np.asarray(run.videos),
                methods=np.asarray(METHODS),seeds=np.asarray(SEEDS),devices=np.asarray(devices))
    result = dict(config=run.config,run_id=run.identity,videos=len(run.videos),questions=len(rows),
                  frames=int(frames.sum()),forwards=len(rows)*len(GROUPS),
                  hardware_videos=dict(Counter(" / ".join(d) for d in devices)),
                  changed_keydiff_answers_vs_016=dict(zip(map(str,SEEDS),changed.tolist())),
                  plot_files=[p.name for p in outputs(run)[1:]],
                  prediction_columns=["video_index","id","task","time","seen","answer",*GROUPS],
                  predictions=rows,**estimates(run,correct,questions,data))
    write_trace(windows,data)
    gallery(run,images,examples,sheet)
    with points.open("w",encoding="utf8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method","accuracy_pct","accuracy_low","accuracy_high","selection_ms",
                         "selection_low_ms","selection_high_ms","score_ms","rank_random_ms",
                         "median_ms","p95_ms",*[f"accuracy_{s}_pct" for s in SEEDS]])
        for m,p in result["points"].items():
            writer.writerow([p["label"],p["accuracy_pct"],*p["accuracy_ci95"],p["selection_ms"],
                             *p["selection_ci95_ms"],p["score_ms"],p["rank_random_ms"],
                             p["selection_median_ms"],p["selection_p95_ms"],
                             *[result["by_seed_pct"][str(s)][m] for s in SEEDS]])
            print(f"{m}: {p['accuracy_pct']:.2f}% selection {p['selection_ms']:.3f} ms/4 frames")
    save(target,result)
    print(f"Temporal speedup {result['selection_speedup']:.2f}x, overlap {result['overlap']['pct']:.2f}%")
    print("Changed KeyDiff answers vs 016 by seed:",changed.tolist())
    print("Report:",target)
    return result
