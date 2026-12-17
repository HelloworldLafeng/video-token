"""CPU-only tests of the actual 006 policy and the 015 wrapper. No models."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from plan015 import BUDGET, HERE, REFERENCE, TRIALS, Study, policy_for
import execute015
from execute015 import SplitBackend

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0,str(HERE.parent/"006-budget-allocation"))
try:
    import policies
finally:
    sys.path.pop(0)


def history(policy):
    return policy.History("fixture", ("time_time",), (42,))


def choose(h, unit):
    result = h.choose(len(unit), None, lambda:unit)[h.groups[0]]
    assert len(set(result)) == len(result) == BUDGET
    return np.array(result)


def inputs(n):
    values = np.random.default_rng(20).normal(size=(n,196,6)).astype("float32")
    return values/np.linalg.norm(values,axis=-1,keepdims=True)


class Splits(unittest.TestCase):
    def test_unchanged_budget_and_isolation(self):
        self.assertEqual(TRIALS,(16,48))
        original = history(policies)
        arms = {n:history(policy_for(n)) for n in (16,32,48)}
        for idx,unit in enumerate(np.split(inputs(80),20)):
            ref = choose(original,unit)
            for n,h in arms.items():
                selected = choose(h,unit)
                np.testing.assert_array_equal(selected//196,ref//196)
                if n==32:
                    np.testing.assert_array_equal(selected,ref)
                np.testing.assert_array_equal(h.by_frame["time"].sum(axis=1),
                                              np.array([n,64-n])*(idx+1))
        self.assertEqual(policies.ANCHORS,32)
        self.assertNotIn(REFERENCE,TRIALS)

    def test_ties_in_global_quota(self):
        scores = np.zeros((4,196))
        for n in TRIALS:
            a,b = policy_for(n).global_quota(scores)
            np.testing.assert_array_equal(a,[n,0,0,0])
            np.testing.assert_array_equal(b,[64-n,0,0,0])

    def test_partial_question_cannot_change_history(self):
        unit = inputs(8)
        for n in TRIALS:
            policy = policy_for(n)
            seen, continuous = history(policy),history(policy)
            for start in (0,4):
                for length in (1,2,3):
                    choose(seen,unit[start:start+length])
                    self.assertEqual(seen.frame,start)
                np.testing.assert_array_equal(choose(seen,unit[start:start+4]),choose(continuous,unit[start:start+4]))

    def test_wrapper_resets_only_selection(self):
        class Backend:
            def reset(self,video):
                self.state=SimpleNamespace(history=history(policies),keep=3)
                self.forwards=0
        wrapped = SplitBackend(Backend(),48)
        wrapped.reset("fixture")
        orig=wrapped.state.history
        choose(orig,inputs(4))
        self.assertEqual(wrapped.state.keep,3)
        self.assertEqual(list(orig.by_frame["time"].sum(axis=1)),[48,16])
        wrapped.reset("other")
        self.assertIsNot(orig,wrapped.state.history)
        self.assertEqual(wrapped.state.history.frame,0)
        self.assertEqual(wrapped.forwards,0)

    @unittest.skipUnless(torch is not None, "Requires CPU torch for the actual 007 visual memory")
    def test_real_memory_partial_windows_and_eviction(self):
        fake = SimpleNamespace(AutoTokenizer=None, LlavaOnevisionProcessor=None,
                               LlavaOnevisionForConditionalGeneration=None)
        with patch.dict(sys.modules, {"transformers":fake, "av":SimpleNamespace()}):
            from backend012 import TimedE
            from cues import frame_ids
        states = {}
        for n in (16,32,48):
            backend = object.__new__(TimedE)
            backend.keep = 3
            states[n] = backend if n == 32 else SplitBackend(backend,n)
            states[n].reset("fixture")
        units = inputs(271)
        for start,stop in zip((0,1,5,16,255,262), (1,5,16,255,262,271)):
            batch = torch.from_numpy(units[start:stop])
            for arm in states.values():
                arm.state.write(batch,batch)
            visual,baseline = states[32].state.read()
            for n in TRIALS:
                state = states[n].state
                actual,stats = state.read()
                np.testing.assert_array_equal(frame_ids(state),frame_ids(states[32].state))
                self.assertEqual(actual.shape,visual.shape)
                self.assertEqual(stats["extra_tokens"],baseline["extra_tokens"])
                self.assertTrue(torch.equal(actual[-588:],visual[-588:]))
                if stop >= 16:
                    self.assertNotEqual(stats["base_positions_sha256"],baseline["base_positions_sha256"])
                np.testing.assert_array_equal(state.history.by_frame["time"].sum(axis=1),
                                              np.array([n,64-n])*(stop//4))

    def test_refuse_budget_or_input_drift(self):
        study = object.__new__(Study)
        study.base = Mock()
        q = dict(id="q",prefix="ok",base_tokens=64,extra_tokens=524,visual_tokens=588,
                 added=2,nonempty_frames=3,inputs=590,input_tokens=606)
        study.base.read.return_value={"questions":[q]}
        row=dict(anchors=16,oldest=48,counts_by_frame=[[16,0,0,0],[48,0,0,0]],frames=4,questions=[q])
        study.check_row(16,0,row)
        for bad in (dict(row,anchors=32),dict(row,counts_by_frame=[[1]*4,[2]*4]),
                    dict(row,questions=[dict(q,added=3)]),dict(row,questions=[dict(q,prefix="different")])):
            with self.assertRaises(ValueError):
                study.check_row(16,0,bad)
        with self.assertRaises(ValueError):
            study.make_arm(32)

    def test_dispatch_skips_completed_and_never_runs_32(self):
        with tempfile.TemporaryDirectory() as d:
            pending = [0]
            finished=SimpleNamespace(missing=lambda m:[],root=Path(d))
            active=SimpleNamespace(missing=lambda m:pending,root=Path(d),videos=["v"],
                                   items={"v":[dict(time=1.)]},panel={0})
            study=SimpleNamespace(arms={16:finished,48:active},config={"code":"test"})
            candidate=dict(index="5",uuid="GPU-test",tier="idle")
            def spawn(cmd,**kw):
                self.assertEqual(cmd[-1],"48")
                self.assertEqual(kw["env"]["CUDA_VISIBLE_DEVICES"],"GPU-test")
                pending.clear()
                return Mock(pid=1,wait=Mock(return_value=0))
            with patch.object(execute015,"candidates",return_value=([candidate],[{"5":{"free":80000}}]*2)), \
                 patch.object(execute015.subprocess,"Popen",side_effect=spawn) as launch,redirect_stdout(io.StringIO()):
                execute015.dispatch(study)
            self.assertEqual(launch.call_count,1)
            with self.assertRaises(ValueError):
                execute015.worker(study,32)


if __name__ == "__main__":
    unittest.main()
