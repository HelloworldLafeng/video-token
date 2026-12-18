"""Compute every plot from the actual selections used for QA; no embeddings required."""
from collections import Counter
import csv
import json
import os

import numpy as np

from plan016 import (BLOCK, CELLS, GROUPS, METHODS, NAMES, REFERENCE, SEEDS, SIDE,
                     group_names, require, save)
from selection016 import load_counts

FIELDS = ("anchor", "supplement", "overall", "additional", "anchor_selections", "supplement_selections")
COVERAGE = FIELDS[:4]
PAIRS = (("fixed","top64"), ("fresh","top64"), ("oldest","top64"),
         ("fresh","fixed"), ("oldest","fresh"), ("oldest","fixed"))


def outputs(run):
    p = run.result
    return [p, p.with_name(p.stem+"-points.csv"), p.with_name(p.stem+"-heatmaps.csv"),
            p.with_name(p.stem+"-videos.npz")]


def cell_totals(counts):
    # [blocks, anchors + 10 readouts, y, x]. Count once per block for coverage,
    # but retain multiplicity as a separate statistic for frequency maps.
    anchor = np.broadcast_to(counts[:,:1],counts[:,1:].shape)
    extra = counts[:,1:]
    a, s = anchor > 0, extra > 0
    totals = np.stack([x.sum(axis=0,dtype=np.uint32)
                       for x in (a, s, a | s, s & ~a, anchor, extra)],axis=1)
    require(np.array_equal(totals[:,2],totals[:,0]+totals[:,3]), "Coverage union failed")
    require(np.all(totals[:,4:].sum(axis=(2,3)) == 128*len(counts)), "Incomplete block")
    return totals


def combine(records, cells, run):
    # Rows are videos. Keep every resampled video and its seeds together.
    n = len(records)
    sizes = np.asarray([len(r["questions"]) for r in records])
    blocks = np.asarray([r["blocks"] for r in records])
    correct = np.array([[sum(q["predictions"][g]==q["answer"] for q in r["questions"])
                         for g in GROUPS] for r in records],dtype=np.int64)
    require(cells.shape == (n,len(GROUPS),len(FIELDS),SIDE,SIDE), "Unexpected maps")
    rng = np.random.default_rng(run.config["bootstrap_seed"])
    draws = rng.multinomial(n,np.full(n,1/n),size=run.config["bootstrap_replicates"])
    denom_q = draws @ sizes
    denom_b = draws @ blocks
    points, seeded, maps, paired, samples = {}, {}, {}, {}, {}

    def interval(values):
        if n < 2 or len(values)==0:
            return None
        return np.percentile(values,[2.5,97.5]).tolist()

    def stats(indices):
        successes = correct[:,indices].mean(axis=1)
        totals = cells[:,indices].sum(axis=(0,1),dtype=np.int64)
        observations = int(blocks.sum()*len(indices))
        acc = 100*successes.sum()/sizes.sum()
        boot = 100*(draws @ successes)/denom_q
        point = dict(accuracy_pct=float(acc), accuracy_ci95_pct=interval(boot), block_seed_pairs=observations)
        for i,key in enumerate(COVERAGE):
            point[key+"_coverage"] = float(totals[i].sum()/observations) if observations else None
        if observations:
            u = cells[:,indices,FIELDS.index("supplement")].sum(axis=(1,2,3))/len(indices)
            valid = denom_b>0
            xdraw = (draws[valid] @ u)/denom_b[valid]
            point["coverage_ci95"] = interval(xdraw)
            point["repeat_fraction"] = 1-point["supplement_coverage"]/128
        else:
            point.update(coverage_ci95=None,repeat_fraction=None)
        return point, totals, boot

    for method in METHODS:
        groups = group_names(method)
        ids = [GROUPS.index(g) for g in groups]
        point, totals, samples[method] = stats(ids)
        points[method] = point
        maps[(method,"mean")] = (totals,point["block_seed_pairs"])
        seeded[method] = {}
        if method != "top64":
            for seed,j in zip(SEEDS,ids,strict=True):
                p, totals, _ = stats([j])
                seeded[method][str(seed)] = p
                maps[(method,str(seed))] = (totals,p["block_seed_pairs"])
    for x,y in PAIRS:
        paired[f"{x}-{y}"] = dict(delta_pp=points[x]["accuracy_pct"]-points[y]["accuracy_pct"],
                                  ci95_pp=interval(samples[x]-samples[y]))
    return points,seeded,maps,paired,correct


def heatmap_rows(maps,points):
    for (method,seed),(totals,observations) in maps.items():
        if not observations:
            continue
        p = totals[:4]/observations
        freq = totals[4:]/(observations*BLOCK)
        require(np.all((p>=0)&(p<=1)) and np.all((freq>=0)&(freq<=1)), "Invalid probability")
        if seed == "mean":
            for i,key in enumerate(COVERAGE):
                require(np.isclose(p[i].sum(),points[method][key+"_coverage"]), "Line/map mismatch")
        for cell in range(CELLS):
            y,x = divmod(cell,SIDE)
            yield [method,seed,cell,y,x,observations,*totals[:,y,x].tolist(),
                   *p[:,y,x].tolist(), *freq[:,y,x].tolist()]


def write_csv(path, header, rows):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    tmp.replace(path)


def summarize(run):
    records, aggregate = [], []
    for video in run.videos:
        record = run.read(video)
        aggregate.append(cell_totals(load_counts(run.trace_path(video),record)))
        records.append(record)
    cells = np.stack(aggregate)
    n_q = sum(len(r["questions"]) for r in records)
    blocks = sum(r["blocks"] for r in records)
    if run.full:
        require(len(records)==499 and n_q==2495 and blocks>0, "Incomplete StreamingBench run")
    points,seeded,maps,paired,correct = combine(records,cells,run)
    files = outputs(run)
    run.result.parent.mkdir(parents=True,exist_ok=True)
    write_csv(files[1], ["method","label","supplement_coverage","accuracy_pct","coverage_low","coverage_high",
                         "accuracy_low_pct","accuracy_high_pct","anchor_coverage","overall_coverage",
                         "additional_coverage","repeat_fraction","blocks","n_seeds"],
              ([m,NAMES[m],z["supplement_coverage"],z["accuracy_pct"],*(z["coverage_ci95"] or [None,None]),
                *(z["accuracy_ci95_pct"] or [None,None]),z["anchor_coverage"],z["overall_coverage"],
                z["additional_coverage"],z["repeat_fraction"],blocks,len(group_names(m))]
               for m,z in points.items()))
    write_csv(files[2], ["method","seed","cell","y","x","block_seed_pairs",
                         *[k+"_blocks" for k in COVERAGE], *FIELDS[4:],
                         *["p_"+k for k in COVERAGE],"per_frame_anchor","per_frame_supplement"],
              heatmap_rows(maps,points))
    tmp = files[3].with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,videos=np.array(run.videos),groups=np.array(GROUPS),fields=np.array(FIELDS),
                            blocks=np.array([r["blocks"] for r in records]),cells=cells,correct=correct,
                            frames=np.array([r["frames"] for r in records]))
    tmp.replace(files[3])
    old_blocks = json.loads(REFERENCE.read_text(encoding="utf8"))["coverage"]["blocks"]
    result = dict(config=run.config, run_id=run.identity, videos=len(records),questions=n_q,
                  frames=sum(r["frames"] for r in records), blocks=blocks,
                  blocks_match_002=blocks==old_blocks if run.full else None,
                  forwards=sum(r["forwards"] for r in records),
                  points=points,by_seed=seeded,paired=paired,plot_files=[p.name for p in files[1:]],
                  hardware=dict(Counter(r["gpu"] for r in records)),
                  prediction_columns=["video_index","id","task","time","seen","answer",*GROUPS],
                  predictions=[[i,q["id"],q["task"],q["time"],q["seen"],q["answer"],
                                *[q["predictions"][g] for g in GROUPS]]
                               for i,r in enumerate(records) for q in r["questions"]])
    save(run.result,result)
    for m,z in points.items():
        print(m,"coverage",z["supplement_coverage"],"accuracy %",z["accuracy_pct"])
    print("016 blocks",blocks,"match 002",result["blocks_match_002"],"saved",run.result,flush=True)
    return result
