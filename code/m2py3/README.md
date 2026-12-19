Python 3 port of the NUS M2 scorer (GPL-3.0, see LICENSE.md) from the copy shipped in CAMeL-Lab/arabic-gec
(alignment/evaluate/m2scorer). Changes: print functions, items()/zip/next(), list(filter(...)); no change to the
scoring logic. Sanity check: QALB-2014 test gold corrections (first 60 docs) score P=0.9951, R=0.9961, F0.5=0.9953;
the uncorrected source scores R=0.
