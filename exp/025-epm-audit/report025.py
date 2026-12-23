"""Paired accuracy accounting, with all implementation mismatches visible."""
import csv
import io
from statistics import mean

from plan025 import ARMS, CHECKS, METHOD, require, save


def group_stats(qs):
    targets = ["old024",*ARMS]
    scores = {key:sum(q["correct"][key] for q in qs) for key in targets}
    pairs = {}
    for after,before in [("pair_vaster","old024"),("single_vaster","pair_vaster"),
                         ("single_dense","pair_dense"),("pair_dense","pair_vaster"),
                         ("single_dense","single_vaster")]:
        diff=[int(q["correct"][after])-int(q["correct"][before]) for q in qs]
        pairs[after+"_minus_"+before]=dict(gains=diff.count(1),losses=diff.count(-1),
                                           delta_pp=100*sum(diff)/len(qs))
    interaction=(scores["single_vaster"]-scores["pair_vaster"]
                 -scores["single_dense"]+scores["pair_dense"])
    return dict(questions=len(qs),correct=scores,accuracy_pct={k:100*v/len(qs) for k,v in scores.items()},
                visual_mean={k:mean(item["arms"][k]["visual"] for item in qs) for k in ARMS},
                comparisons=pairs,interaction_pp=100*interaction/len(qs))


def summarize(run):
    cases,results=[],[]
    for i in run.indices:
        row=run.read(METHOD,i)
        for q in row["questions"]:
            key=q["id"]
            old=run.original["question_stats"][key]
            base=q["arms"]["pair_vaster"]
            pred=run.original["predictions_by_id"][key]
            correct={name:a["prediction"]==q["answer"] for name,a in q["arms"].items()}
            correct["old024"]=pred==q["answer"]
            record=dict(id=key,task=q["task"],index=i,source=row["video"].split("/")[0],
                        frames=q["frames"],arms=q["arms"],correct=correct,checks=q["checks"],
                        layout_match=old["layout_sha256"]==base["layout"],
                        prediction_match=pred==base["prediction"],old024_prediction=pred,
                        max_logit_error=max(abs(x-y) for x,y in zip(old["logits"],base["logits"],strict=True)),
                        selector_difference=q["selector_symmetric_difference"],vector_error=q["vector_max_error"])
            results.append(record)
            if q["task"]=="EPM":
                cases.append(record)
    require(len(results)==len({r["id"] for r in results})==389 and len(cases)==297,
            "Not all original queries were answered")
    grouped=dict(all=cases,OpenEQA=[q for q in cases if q["source"]=="OpenEQA"],
                 Ego4D=[q for q in cases if q["source"]=="Ego4D"],
                 odd=[q for q in cases if q["frames"]%2],even=[q for q in cases if q["frames"]%2==0],
                 frames33_64=[q for q in cases if 33<=q["frames"]<=64])
    require([len(g) for g in grouped.values()]==[297,101,196,126,171,89],"EPM roster drift")
    stats={name:group_stats(g) for name,g in grouped.items()}
    require(stats["all"]["correct"]["old024"]==144,"Old EPM result mismatch")
    failures={k:[r["id"] for r in results if not r["checks"][k]] for k in CHECKS}
    for field in ["layout_match","prediction_match"]:
        failures[field]=[r["id"] for r in results if not r[field]]
    status="inspect" if any(failures.values()) else "reproduced"
    report=dict(config=run.config,verification=run.verification,status=status,
                videos=len(run.indices),questions=len(results),epm=len(cases),
                failures=failures,max_logit_error=max(r["max_logit_error"] for r in results),
                max_vector_error=max(r["vector_error"] for r in results),groups=stats,records=results)
    save(run.target,report)
    buf=io.StringIO()
    wr=csv.writer(buf,lineterminator="\n")
    wr.writerow(["subset","questions","condition","correct","accuracy_pct","mean_visual_tokens"])
    for group,s in stats.items():
        for condition,n in s["correct"].items():
            wr.writerow([group,s["questions"],condition,n,s["accuracy_pct"][condition],
                         s["visual_mean"].get(condition)])
    run.target.with_suffix(".csv").write_text(buf.getvalue(),encoding="utf-8-sig",newline="")
    print("025 audit",status,{k:len(v) for k,v in failures.items()},stats["all"])
    return report
