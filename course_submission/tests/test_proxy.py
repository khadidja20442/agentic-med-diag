"""Small deterministic software tests; fixtures are not benchmark data."""
import unittest
import numpy as np
from src.model import RadarProxy
from src.amelioration import fit_policy, predict_policy, masked_f1, deduplicated_retrieval
from src.report_metrics import bleu4, rouge_l, tokens

class ProxyTest(unittest.TestCase):
    def setUp(self):
        self.train = np.array([[1,0,0],[0,1,0],[1,1,0],[0,0,1]],dtype=bool)
        self.model = RadarProxy(self.train,np.ones_like(self.train),top_k=2)
        self.expert = np.array([[1,0,0],[0,1,0]],dtype=bool)
        self.vlm = np.array([[0,0,0],[0,1,1]],dtype=bool)

    def test_agreement_and_supplement_are_disjoint(self):
        pf,sf=self.model.stages(self.expert,self.vlm)
        np.testing.assert_array_equal(pf,self.expert & self.vlm)
        self.assertFalse((pf & sf).any())

    def test_gate_never_introduces_outside_candidate(self):
        pred=self.model.gated(self.expert,self.vlm)
        self.assertFalse((pred & ~(self.expert | self.vlm)).any())

    def test_policy_depends_on_validation_and_skips_retrieval(self):
        group={"y":self.expert|self.vlm,"mask":np.ones_like(self.expert),
               "densenet":self.expert,"medgemma":self.vlm}
        policy=fit_policy(self.model,group)
        # OR index 1; inference must not require a retrieval instance.
        np.testing.assert_array_equal(predict_policy(None,group,np.ones(3,dtype=int)),group["y"])
        self.assertEqual(policy.shape,(3,))

    def test_deduplicated_retrieval_exact(self):
        expert=np.repeat(self.expert,3,axis=0)
        vlm=np.repeat(self.vlm,3,axis=0)
        pred,ids=deduplicated_retrieval(self.model,expert,vlm)
        np.testing.assert_array_equal(ids,self.model.retrieve(expert))
        np.testing.assert_array_equal(pred,self.model.predict(expert,vlm))

    def test_masked_f1(self):
        y=np.array([[1,1],[0,0]],dtype=bool)
        pred=np.array([[1,0],[1,0]],dtype=bool)
        mask=np.array([[1,0],[0,0]],dtype=bool)
        np.testing.assert_array_equal(masked_f1(y,pred,mask),[1.,0.])

    def test_identical_lexical_strings(self):
        s=tokens("one two three four five")
        self.assertAlmostEqual(bleu4([(s,s)]),1.)
        self.assertAlmostEqual(rouge_l(s,s),1.)
if __name__=="__main__":
    unittest.main()
