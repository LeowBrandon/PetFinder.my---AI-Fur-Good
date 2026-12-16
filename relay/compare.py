"""Run from the repository root with python -m relay.compare."""
from relay.study import (data, groups, test, truth, prob, metrics, paired_auc,
                         OUT, X, report, grant_list, pool, grants)
from ml_engine.inference import PawPulseInferenceEngine
import numpy as np
import pandas as pd
import json, time, pathlib, shutil
root = pathlib.Path("relay")
previous = pd.read_csv("data/official_petfinder/petfinder_real_profiles.csv")
assert not set(previous.PetID).intersection(data.PetID)
assert not set(previous.RescuerID).intersection(groups)
engine = PawPulseInferenceEngine.from_file()
rows = data.iloc[test].drop(columns="AdoptionSpeed").fillna("").to_dict("records")
legacy = np.array([engine.predict_pet_urgency(r)["long_stay_probability"] for r in rows])
report["scores"]["PawPulse"] = metrics(truth,legacy)
report["legacy_delta"] = paired_auc(truth,prob,legacy,groups[test])[1]
old = grants(pool.assign(score=legacy))
report["grants"]["PawPulse"] = dict(recipients=len(old),long_stays=int(data.AdoptionSpeed[old.index].ge(3).sum()),
                                   rescuers=old.RescuerID.nunique(),RM=int(old.RM.sum()))
print(report["scores"]["PawPulse"], report["legacy_delta"], report["grants"]["PawPulse"])
for name in ["model.json","report.json"]:
    if name=="report.json":
        (root/"site"/name).write_text(json.dumps(report,indent=2,allow_nan=False))
    else:
        shutil.copyfile(OUT/name,root/"site"/name)
# Local-only inputs for JS parity tests. No names, descriptions or IDs.
(OUT/"parity.json").write_text(json.dumps({"rows":X[test].tolist(),"expected":prob.tolist()}))
