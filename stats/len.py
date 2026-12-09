
import pandas as pd
pd.read_parquet("data/speed/qualitative").groupby("category")
df = pd.read_parquet("data/speed/qualitative")
df
df.groupby("category")
df.groupby("category").agg(l = ("turns", lambda col: col.str.len().mean()))
df.groupby("category").agg(l = ("turns", lambda col: col.str.join('').len().mean()))
df.groupby("category").agg(l = ("turns", lambda col: col.str.join('').str.len().mean()))
df.groupby("category").agg(l = ("turns", lambda col: col.str.join('').str.len().mean())).to_latex()
print(df.groupby("category").agg(l = ("turns", lambda col: col.str.join('').str.len().mean())).to_latex())
%histroy
%history
%history
%history -f "len.py"
