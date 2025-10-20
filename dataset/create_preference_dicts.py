import json
import pandas as pd

hf_downloads = [
    "dataset/preferences_Beauty.csv",
    "dataset/preferences_Sports_and_Outdoors.csv",
    "dataset/preferences_steam.csv",
    "dataset/preferences_Toys_and_Games.csv"
]

for download in hf_downloads:
    cur_dict = {}
    cur_df = pd.read_csv(download)
    dataset = "_".join(download.split("_")[1:]).split(".")[0]
    for index, item in cur_df.iterrows():
        user_id = item["user_id"]
        item_id = item["item_id"]
        preference = item["preference"]
        if not user_id in cur_dict:
            cur_dict[user_id] = {}
        if not item_id in cur_dict[user_id]:
            cur_dict[user_id][item_id] = []
        cur_dict[user_id][item_id].append(preference)

    import pdb; pdb.set_trace()
    with open(f"dataset/preference_dict_{dataset}.json", "w") as outfile:
        json.dump(cur_dict, outfile)