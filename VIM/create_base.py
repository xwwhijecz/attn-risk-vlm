import pandas as pd

# ===========================
# Paths
# ===========================
full_training_path = "/home/wayne/Desktop/Thesis_code/RAM/config/full_training.txt"
mini_test_path = "/home/wayne/Desktop/Thesis_code/RAM/config/mini_test.txt"

metadata_csv = "/home/wayne/Documents/MMAU/video_metadata.csv"

output_csv = "/home/wayne/Documents/MMAU/case_base_metadata.csv"


# ===========================
# Read video ids from txt
# ===========================
def load_video_ids(txt_path):
    """
    Read the first token (video id) from each line.

    Example line:
        5/029 1 158 307 280,a motorbike crosses the road

    Return:
        {"5/029", "12/003", ...}
    """
    video_ids = set()

    with open(txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            video_id = line.split()[0]
            video_ids.add(video_id)

    return video_ids


train_ids = load_video_ids(full_training_path)
test_ids = load_video_ids(mini_test_path)

print(f"Training videos : {len(train_ids)}")
print(f"Test videos     : {len(test_ids)}")

case_base_ids = train_ids - test_ids

print(f"Case base videos: {len(case_base_ids)}")

def convert_video_name(video_id):
    """
    Convert:
        5/029 -> 5_29
        12/003 -> 12_3
    """
    folder, number = video_id.split("/")
    return f"{folder}_{int(number)}"

case_base_video_names = {
    convert_video_name(v)
    for v in case_base_ids
}

df = pd.read_csv(metadata_csv)
print(f"Metadata rows: {len(df)}")

case_base_df = df[df["VideoName"].isin(case_base_video_names)]
case_base_df.to_csv(output_csv, index=False)

print(f"Saved {len(case_base_df)} rows")
print(f"Output: {output_csv}")