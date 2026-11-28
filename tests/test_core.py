import unittest
import pandas as pd
from churn.data import REQUIRED,clean_customers,make_features
from churn.model import train_models,predict_customers
from churn.retention import enrich_predictions

class TestCore(unittest.TestCase):
    def test_pipeline(self):
        rows=[]
        for i in range(100):
            row={c:"No" for c in REQUIRED}
            row.update(customerID=str(i),gender="Female",SeniorCitizen=0,tenure=i+1,MonthlyCharges=40+i%50,TotalCharges=(i+1)*50,Contract="Month-to-month" if i%2 else "One year",Churn="Yes" if i%2 else "No")
            rows.append(row)
        df=clean_customers(pd.DataFrame(rows))
        self.assertEqual(make_features(df).shape[0],100)
        trained=train_models(df)
        self.assertEqual(len(trained["leaderboard"]),3)
        scored=enrich_predictions(predict_customers(trained["model"],df))
        self.assertTrue(scored.ChurnProbability.between(0,1).all())
        self.assertEqual(len(scored),100)
        self.assertIn("RetentionAction",scored)
    def test_bad_schema(self):
        with self.assertRaises(ValueError):
            clean_customers(pd.DataFrame({"Churn":["Yes"]}))

if __name__=="__main__":
    unittest.main()
