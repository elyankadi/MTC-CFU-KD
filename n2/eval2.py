"""N2 evaluator: the frozen N1 Evaluator (unchanged; all N1 metrics and safeguards are kept) plus
evaluation-only sets that allow RETRAINING-RELATIVE safeguards.

N1's typical set is typ = correct(M0) & correct(A100) & correct(B100). A100 and B100 therefore score 1.0
on it by construction and cannot serve as retraining references for typ. N2 adds
    typA = correct(M0) & correct(A100)          (B100 and C100 are independent of its definition)
    memA = correct(M0) & ~correct(A100)
so that B100 and C100 can be used as exchangeable references for typA. Nothing here guides any algorithm.
"""
from n1.mtc_eval import Evaluator


class N2Evaluator(Evaluator):
    def __init__(self, ctx, m, s, st):
        super().__init__(ctx, m, s, st)
        cM0 = self._correct(st["M0"], self.xD, self.yD)
        cA = self._correct(st["A100"], self.xD, self.yD)
        self.typA = cM0 & cA
        self.memA = cM0 & ~cA

    def __call__(self, st):
        out = super().__call__(st)
        cD = self._correct(st, self.xD, self.yD).double()
        out["typA"] = float(cD[self.typA].mean()) if self.typA.any() else None
        out["memA"] = float(cD[self.memA].mean()) if self.memA.any() else None
        return out
