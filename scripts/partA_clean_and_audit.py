import json, numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders,flag_outliers,impute_train_test
from pathlib import Path
Path("reports").mkdir(exist_ok=True)
raw=pd.read_csv("data/orders.csv",keep_default_na=False,na_values=[""])
clean,log=clean_orders(raw)
tr,te=train_test_split(clean,test_size=.2,random_state=42,stratify=clean.cancelled)
tr,te,bounds=flag_outliers(tr,te)
tr.to_csv("data/train.csv",index=False); te.to_csv("data/test.csv",index=False)
ti,vi=impute_train_test(tr,te); ti.to_csv("data/train_imputed.csv",index=False); vi.to_csv("data/test_imputed.csv",index=False)
assert ti.isna().sum().sum()==0 and vi.isna().sum().sum()==0
rest=pd.read_csv("data/restaurants.csv"); cust=pd.read_csv("data/customers.csv").drop(columns="city")
m=ti.merge(rest,on="restaurant_id",how="left",indicator="_merge_restaurant").merge(cust,on="customer_id",how="left",indicator="_merge_customer")
assert (m._merge_restaurant=="both").all() and (m._merge_customer=="both").all()
p=m.groupby(["city","weather"],dropna=False).delivery_time_min.agg(["mean","count"]).reset_index()
citypct=m.assign(late=m.delivery_time_min>60).groupby("city").late.mean()*100
cities=sorted(m.city.unique()); weathers=["clear","rain","heavy_rain"]
arr=m.delivery_time_min.to_numpy(); ca=m.city.to_numpy(); wa=m.weather.to_numpy()
npct={c:float(np.mean(arr[ca==c]>60)*100) for c in cities}
mat=np.array([[np.mean(arr[(ca==c)&(wa==w)]) for w in weathers] for c in cities])
assert max(abs(npct[c]-citypct[c]) for c in cities)<1e-6
skew1=clean.delivery_time_min.skew(); skew2=clean.order_value_inr.skew()
corr=ti.select_dtypes("number").corr().delivery_time_min.drop("delivery_time_min").abs().sort_values(ascending=False).head(3)
s=ti.sample(500,random_state=42); clear=s[s.weather=="clear"].delivery_time_min; rain=s[s.weather=="rain"].delivery_time_min
sh1=stats.shapiro(clear); sh2=stats.shapiro(rain)
test=stats.ttest_ind(clear,rain,equal_var=False) if sh1.pvalue>.05 and sh2.pvalue>.05 else stats.mannwhitneyu(clear,rain)
anova=stats.f_oneway(*[g.delivery_time_min.values for _,g in ti.groupby("city")])
chi=stats.chi2_contingency(pd.crosstab(ti.payment_mode,ti.cancelled))
mean=ti.delivery_time_min.mean(); sd=ti.delivery_time_min.std(); n=len(ti); ci=(mean-1.96*sd/np.sqrt(n),mean+1.96*sd/np.sqrt(n))
rows="\\n".join(f"| {z['step']} | {z['rows']} | {z['missing_cells']} |" for z in log)
report=f"""# Part A — Data audit
## Cleaning log
| Step | Rows | Missing cells |
|---|---:|---:|
{rows}
| Outlier flags | train={int(tr.is_value_outlier.sum())}; test={int(te.is_value_outlier.sum())} | fences={bounds} |
| Imputation | train/test missing after imputation: {int(ti.isna().sum().sum())}/{int(vi.isna().sum().sum())} | 0 |
Cleaned rows: **{len(clean)}**. Split is stratified by `cancelled`, seed 42; all learned statistics below use training only.
## Exploratory analysis
Delivery-time skew={skew1:.4f}; order-value skew={skew2:.4f}. Correlates: {corr.to_dict()}.
## Statistical tests
- Weather normality Shapiro clear W={sh1.statistic:.4f}, p={sh1.pvalue:.4g}; rain W={sh2.statistic:.4f}, p={sh2.pvalue:.4g}. Selected {'Welch t-test' if sh1.pvalue>.05 and sh2.pvalue>.05 else 'Mann–Whitney U'}; statistic={test.statistic:.4f}, p={test.pvalue:.4g}.
- City comparison one-way ANOVA F={anova.statistic:.4f}, p={anova.pvalue:.4g}.
- Payment/cancellation chi-square={chi.statistic:.4f}, p={chi.pvalue:.4g}; observed:\\n\\n{pd.crosstab(ti.payment_mode,ti.cancelled).to_markdown()}\\n\\nExpected:\\n\\n{pd.DataFrame(chi.expected_freq).to_markdown()}\\nAssociation is not causation because confounders and operational factors may affect both variables.
- Mean ETA 95% CI: [{ci[0]:.3f}, {ci[1]:.3f}] minutes. A 95% procedure captures the true mean in 95% of repeated samples. Type I error is falsely claiming a weather difference; Type II is missing a real difference.
## Pandas/NumPy validation
Per-city >60 min percentages: {npct}; 5x3 mean matrix (cities {cities}, weather {weathers}):\\n\\n{mat.tolist()}
"""
Path("reports/partA_data_audit.md").write_text(report)
print(f"Part A complete: cleaned_rows={len(clean)}; train={len(tr)}; test={len(te)}; imputed_missing=0")
