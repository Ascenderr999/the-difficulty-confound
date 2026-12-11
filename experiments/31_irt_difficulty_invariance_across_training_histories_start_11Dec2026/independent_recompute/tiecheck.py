import sys
sys.path.insert(0, '.')
import numpy as np
import recompute as R
R.block_acc = lambda Y: Y.reshape(R.NB, 5, -1).sum(1).astype(float)   # exact integer counts
for ds, c, ms in R.SETTINGS:
    p = R.g2(ds, c, ms)['pooled']
    print(ds, round(p['full']['r_x'], 6), round(p['full']['r_w1'], 6), round(p['full']['r_w2'], 6), round(p['full']['c'], 6), round(p['D']['hi'], 6))
