import unittest,numpy as np,pandas as pd
from src.models import make_features
class TestFeatures(unittest.TestCase):
 def test_no_future(self):
  a=np.arange(30,dtype=float); b=a.copy(); b[15:]=999
  self.assertEqual(make_features(a,15,pd.Timestamp('2015-01-01')),make_features(b,15,pd.Timestamp('2015-01-01')))
