"""PlanCert: plan-level recall and precision certificates for cascades of semantic filters and joins.

Modules
-------
universe   cached oracle outputs, stage scores and costs (the replay ground truth)
plans      cascade configurations, plan evaluation on samples and on the whole universe
stats      signed-excess statistics, betting / Hoeffding / empirical-Bernstein tests
select     PlanCert: candidate proposals on split A, intersection-union tests on split B
baselines  B1, B2, B4-style even split, B6-style same-sample posterior, B7 grid Learn-then-Test
replay     repetitions with common random numbers, Wilson intervals, paired bootstrap
"""
from .universe import Universe, Predicate
from .plans import StageGrid, PlanSpace
from .stats import (signed_excess, betting_reject, hoeffding_reject, eb_reject, BettingTest,
                    sampling_weights)
from .select import Targets, PlanCertResult, plancert
from . import baselines, replay

__all__ = ["Universe", "Predicate", "StageGrid", "PlanSpace", "signed_excess", "betting_reject",
           "hoeffding_reject", "eb_reject", "BettingTest", "sampling_weights", "Targets",
           "PlanCertResult", "plancert", "baselines", "replay"]
__version__ = "0.1.0"
