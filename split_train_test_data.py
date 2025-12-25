import pandas as pd
from sklearn.model_selection import train_test_split

# Load CSV
df = pd.read_csv("LUNA25_Public_Training_Development_Data.csv")

print(f"📊 Total rows: {len(df)}")
print(f"   Malignant: {df['label'].sum()}")
print(f"   Benign: {len(df) - df['label'].sum()}")

# First split: 70% train, 30% temp (valid+test)
train_df, temp_df = train_test_split(
    df,
    test_size=0.3,  # 30% for valid+test
    stratify=df['label'],  # Keep class distribution
    random_state=42
)

# Second split: 15% valid, 15% test (50% of 30%)
valid_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,  # 50% of temp = 15% of original
    stratify=temp_df['label'],  # Keep class distribution
    random_state=42
)

# Save results
train_df.to_csv("train.csv", index=False)
valid_df.to_csv("valid.csv", index=False)
test_df.to_csv("test.csv", index=False)

print(f"\n✅ Data split completed (70/15/15):")
print(f"🟢 Train: {len(train_df)} rows ({len(train_df)/len(df)*100:.1f}%)")
print(f"   Malignant: {train_df['label'].sum()}, Benign: {len(train_df) - train_df['label'].sum()}")

print(f"🔵 Valid: {len(valid_df)} rows ({len(valid_df)/len(df)*100:.1f}%)")
print(f"   Malignant: {valid_df['label'].sum()}, Benign: {len(valid_df) - valid_df['label'].sum()}")

print(f"🟡 Test: {len(test_df)} rows ({len(test_df)/len(df)*100:.1f}%)")
print(f"   Malignant: {test_df['label'].sum()}, Benign: {len(test_df) - test_df['label'].sum()}")

# Verify class distribution
print(f"\n📈 Class distribution:")
print(f"   Train - Malignant: {train_df['label'].sum()/len(train_df)*100:.1f}%")
print(f"   Valid - Malignant: {valid_df['label'].sum()/len(valid_df)*100:.1f}%")
print(f"   Test - Malignant: {test_df['label'].sum()/len(test_df)*100:.1f}%")