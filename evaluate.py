import json
from scamshield.model import train_models
if __name__ == "__main__":
    r=train_models()
    print(json.dumps({"dataset":r["dataset"],"metrics":r["metrics"]},indent=2))
