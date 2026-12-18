"""Audit actual ranked choices and retain sufficient statistics for later plots."""
import numpy as np

from plan017 import ANCHORS, BUDGET, CELLS, SEEDS, WINDOW, require
from selection016 import checksum


def validate_trace(record, arrays):
    pts,ends,first,choices,times,maps,example=(arrays[k] for k in
        ("pts","ends","first","choices","times_s","scores","example_rgb"))
    n = record["frames"]
    require(pts.shape==(n,) and np.isfinite(pts).all() and pts[0]>=0 and np.all(np.diff(pts)>=0),"Bad PTS")
    expected = set(range(WINDOW,n+1,WINDOW))
    for q in record["questions"]:
        seen=int(np.searchsorted(pts,q["time"],side="right"))
        require(seen==q["seen"] and seen>0 and pts[seen-1]==q["last_pts"],"Wrong question prefix")
        expected.add(seen)
        require(all(w>0 and w%WINDOW==0 for w in q["window_ends"][:-1]),"A preview entered history")
    size=len(expected)
    require(ends.tolist()==sorted(expected) and size==record["calls"]
            and np.array_equal(first,(np.arange(size)+record["ordinal"])%2),"Wrong calls or timing order")
    require(times.shape==(size,2,2) and np.isfinite(times).all() and np.all(times>0)
            and np.all(times[:,:,0]<=times[:,:,1]),"Invalid synchronized timings")
    require(choices.dtype==np.uint16 and choices.shape==(size,2,1+len(SEEDS),ANCHORS)
            and maps.shape==(size,2,CELLS*WINDOW) and np.isfinite(maps).all(),"Invalid score/position trace")
    limits = ((ends-1)%WINDOW+1)*CELLS
    require(np.all(choices<limits[:,None,None,None]), "Future frame selected")
    valid = np.arange(WINDOW*CELLS)[None,None,:] < limits[:,None,None]
    ranked = np.argsort(np.where(valid,-maps,np.inf),axis=2,kind="stable")[:,:,:BUDGET]
    require(np.array_equal(choices[:,:,0],ranked[:,:,:ANCHORS]),"Incorrect Top-32 selection")
    anchors = np.broadcast_to(choices[:,:,:1],choices[:,:,1:].shape)
    selected = np.sort(np.concatenate((anchors,choices[:,:,1:]),axis=-1),axis=-1)
    require(np.all(np.diff(selected,axis=-1)>0),"Repeated position")
    require(np.all(selected//CELLS==np.sort(ranked//CELLS,axis=2)[:,:,None,:]),"Wrong per-frame quota")
    if record["example_end"] is None:
        require(example.size==0,"Unexpected example")
    else:
        require(record["example_end"] in expected and record["example_end"]%WINDOW==0
                and example.ndim==4 and example.shape[0]==WINDOW and example.shape[-1]==3
                and example.dtype==np.uint8,"Missing illustration frames")


def overlap(choices):
    # Identity is (frame, cell), represented by a single index in [0, 784).
    a, b = choices[:,0,0], choices[:,1,0]
    common = (a[:,:,None]==b[:,None,:]).any(axis=2).sum(axis=1)
    # This upper bound separates allocation across frames from agreement within frames.
    nums = np.stack([(choices[:,:,0]//CELLS==f).sum(axis=-1) for f in range(WINDOW)],axis=-1)
    ceiling = nums.min(axis=1).sum(axis=-1)
    require(np.all((common<=ceiling)&(ceiling<=ANCHORS)),"Invalid intersection")
    return common,ceiling,nums


def load_trace(run, record):
    path=run.trace_path(record["video"])
    require(checksum(path)==record["sha256"],f"Trace checksum mismatch: {path}")
    with np.load(path,allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    validate_trace(record,arrays)
    return arrays
