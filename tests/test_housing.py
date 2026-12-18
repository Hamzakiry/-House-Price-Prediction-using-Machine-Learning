import unittest
import numpy as np
import pandas as pd
from housing import prepare,train
class HousingTest(unittest.TestCase):
 def frame(self):
  rng=np.random.default_rng(42);size=rng.uniform(500,3500,90)
  return pd.DataFrame({'sqft_living':size,'bedrooms':rng.integers(1,6,90),'price':size*170+rng.normal(0,10000,90),'city':['A','B','C']*30,'street':['property-'+str(i//2) for i in range(90)]})
 def test_cleaning_and_schema(self):
  frame=self.frame();frame.loc[0,'price']=0;frame.loc[1,'price']=np.nan
  cleaned,info=prepare(frame);self.assertEqual(len(cleaned),88);self.assertNotIn('price',info['features']);self.assertNotIn('street',info['features'])
  with self.assertRaises(ValueError):prepare(frame.drop(columns='price'))
 def test_initial_interface(self):
  from streamlit.testing.v1 import AppTest
  from pathlib import Path
  app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run(timeout=30)
  self.assertEqual(len(app.exception),0)
  self.assertEqual(app.title[0].value,'House Price Prediction')
 def test_pipeline_validation_and_prediction(self):
  frame=self.frame();frame.loc[0,'bedrooms']=np.nan
  model,report,diagnostic,_=train(frame)
  self.assertIn('Grouped',report['split']);self.assertEqual(report['train_rows']+report['test_rows'],90);self.assertEqual(len(report['validation']),3)
  self.assertEqual(len(diagnostic),report['test_rows']);self.assertTrue(np.isfinite(list(report['test_metrics'].values())).all())
  row=pd.DataFrame([{'sqft_living':1500,'bedrooms':np.nan,'city':'Unseen city'}]);self.assertTrue(np.isfinite(model.predict(row)).all())
if __name__=='__main__':unittest.main(verbosity=2)
