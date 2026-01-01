import pandas as pd

# Load both files
df1 = pd.read_csv("data_v4_debug_2.csv")  # Old data
df2 = pd.read_csv("data_v4_debug.csv")   # New data (after re-wearing)

# Combine them
df_combined = pd.concat([df1, df2], ignore_index=True)

# Save
df_combined.to_csv("data_robust_final.csv", index=False)
print("Files merged! You now have a multi-session dataset.")