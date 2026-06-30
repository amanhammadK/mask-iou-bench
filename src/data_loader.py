import pandas as pd
from datasets import Dataset

def load_dummy_finance_data() -> Dataset:
    """
    Loads a tiny mocked dataset for boilerplate demonstration purposes.
    In reality, you would load from CSV, HuggingFace Hub, or an external database.
    """
    data = {
        "text": [
            "The company's quarterly earnings exceeded all analyst expectations.",
            "Revenue dropped by 15% due to supply chain disruptions.",
            "The stock remains relatively stable amidst market volatility.",
            "We are upgrading the stock to a BUY rating.",
            "Bankruptcy fears loom as the debt crisis deepens."
        ],
        "label": [2, 0, 1, 2, 0] # 0 = Negative, 1 = Neutral, 2 = Positive
    }
    df = pd.DataFrame(data)
    return Dataset.from_pandas(df)
