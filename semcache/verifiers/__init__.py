from semcache.verifiers.baselines import (CosineThreshold, ExactMatch,
                                          LogisticRegressionVerifier, MLPVerifier)
from semcache.verifiers.neural import CrossEncoderVerifier, FineTunedBiEncoder, RetrieveRerank

VERIFIERS = {v.name: v for v in (ExactMatch, CosineThreshold, LogisticRegressionVerifier,
                                 MLPVerifier, FineTunedBiEncoder, CrossEncoderVerifier,
                                 RetrieveRerank)}
