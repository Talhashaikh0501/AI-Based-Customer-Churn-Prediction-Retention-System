from pathlib import Path
from urllib.request import urlretrieve
from churn.data import read_customers
url="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
path=Path(__file__).parent/"data"/"telco_churn.csv"
path.parent.mkdir(exist_ok=True)
tmp=path.with_suffix(".tmp")
try:
    urlretrieve(url,tmp)
    data=read_customers(tmp)
    if "Churn" not in data:
        raise ValueError("Dataset lacks labels")
    tmp.replace(path)
    print(f"Downloaded {len(data)} customer records to {path}")
finally:
    tmp.unlink(missing_ok=True)
