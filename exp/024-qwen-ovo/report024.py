"""014 score and latency definitions with measured paired-grid counts."""
import csv
import io
from statistics import mean

from plan024 import LABEL, METHODS, NFRAMES, NQUESTIONS, NVIDEOS, PILOT, CELLS, require, save
from report014 import compact, stages, scores


def timing(rows):
    stat = stages(rows)
    qa = [q for row in rows for q in row["questions"]]
    logical = sum(row["questions"][-1]["grids"] for row in rows)
    actual = sum(row["questions"][-1]["grids_encoded"] for row in rows)
    # Override the legacy OneVision stage's fixed 196 * raw_frame_count.
    stat.update(projected_tokens=CELLS*actual,final_prefix_grid_tokens=CELLS*logical,
                odd_prefix_questions=sum(q["odd_preview"] for q in qa),
                mean_memory_in_read_ms=1000*mean(q.get("memory_read_s",0.) for q in qa))
    return stat


def summarize(run):
    table, rows_by_method = {}, {}
    for method in METHODS:
        rows = [run.read(method,i) for i in run.indices]
        rows_by_method[method] = rows
        qa = [q for row in rows for q in row["questions"]]
        require(len({a["id"] for a in qa})==len(qa),"Duplicate question")
        item = dict(scores=scores(qa),timing=timing(rows),**compact(rows))
        if not run.pilot:
            subset = [rows[i] for i in sorted(run.panel)]
            require(len(subset)==128, "Changed 014 device subset")
            item.update(panel=timing(subset),panel_all_idle=all(r["gpu_class"]=="idle" for r in subset))
        item["predictions_by_id"] = {a["id"]:a["prediction"] for a in qa}
        item["question_stats"] = {a["id"]:{k:a[k] for k in a if k not in
            ("id","answer","prediction","prefix","time","last_pts")} for a in qa}
        table[method] = item
    check_pairing(rows_by_method)
    expected = (len(PILOT),1570,47) if run.pilot else (NVIDEOS,NFRAMES,NQUESTIONS)
    for data in table.values():
        t = data["timing"]
        require((t["videos"],t["frames"],t["questions"])==expected,"Unexpected 024 scope")
    require(len({gpu for item in table.values() for gpu in item["timing"]["gpus"]})==1,"Mixed GPU types")
    result = dict(config=run.config,verification=run.verification,videos=expected[0],
                  frames=expected[1],questions=expected[2],table=table)
    if run.pilot:
        save(run.target,result)
        print("024 pilot passed",expected,run.target)
        return result
    result["vs_vaster"] = {k:compare(data,table["vaster"]) for k,data in table.items() if k!="vaster"}
    save(run.target,result)
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["method","RT_pct","BT_pct","RT_BT_pct","response_p50_ms","response_p95_ms",
                     "write_s_per_min","end_to_end_s_per_min","peak_allocated_GiB","write_fps",
                     "refresh_ms","read_after_flush_ms","response_ms","mean_visual_positions",
                     "memory_inside_read_ms","projected_tokens"])
    for method,data in table.items():
        s,t = data["scores"],data["timing"]
        writer.writerow([LABEL[method],s["RT"],s["BT"],s["RT_BT"],t["response_ms"]["p50"],
                         t["response_ms"]["p95"],t["write_s_per_video_minute"],t["seconds_per_video_minute"],
                         t["peak_allocated_bytes"]/2**30,t["write_fps"],t["refresh_ms"]["mean"],
                         t["read_ms"]["mean"],t["response_ms"]["mean"],t["mean_visual_tokens"],
                         t["mean_memory_in_read_ms"],t["projected_tokens"]])
    run.target.with_suffix(".csv").write_text(buf.getvalue(),encoding="utf-8-sig",newline="")
    print(buf.getvalue())
    return result


def check_pairing(rows):
    def layout(r):
        return (r["video"],r["input_digest"],[(a["id"],a["prefix"],a["frames"],a["text_tokens"],
                a["grids_encoded"]) for a in r["questions"]])
    require(set(rows)==set(METHODS),"Missing method")
    for triplet in zip(*(rows[m] for m in METHODS),strict=True):
        require(all(layout(r)==layout(triplet[0]) for r in triplet),"Different model inputs")


def compare(other,ours):
    def ratios(which):
        a,b = other[which],ours[which]
        return dict(write=a["write_s"]/b["write_s"], end_to_end=a["cumulative_wall_s"]/b["cumulative_wall_s"],
                    read=a["read_after_flush_s"]/b["read_after_flush_s"],
                    response=a["response_ms"]["mean"]/b["response_ms"]["mean"],
                    peak_allocated=a["peak_allocated_bytes"]/b["peak_allocated_bytes"])
    return dict(vaster_minus_other_pp={k:ours["scores"][k]-other["scores"][k] for k in ("RT","BT","RT_BT")},
                other_over_vaster=ratios("timing"),panel_other_over_vaster=ratios("panel"))
