import numpy as np, glob, os
import pandas as pd

def load(p):
    d = np.load(p); return d['y_true'], d['y_pred']

# ---- 阈值方法 ----
def thr_fpr(y, s, pass_rate):
    # 真图中 pass_rate 比例被判为真(s <= t)
    return float(np.quantile(s[y == 0], pass_rate))

def thr_acc(y, s):
    # 最大化准确率,预测规则 s > t 为假
    r, f = np.sort(s[y == 0]), np.sort(s[y == 1])
    cand = np.unique(s)
    cand = np.concatenate([[cand[0] - 1e-9], cand])
    correct = np.searchsorted(r, cand, side='right') + (len(f) - np.searchsorted(f, cand, side='right'))
    return float(cand[int(np.argmax(correct))])

def metrics(y, s, t):
    p = s > t
    return (~p[y == 0]).mean() * 100, p[y == 1].mean() * 100, (p == y).mean() * 100

NAME = {
    'imagenet_ai_0419_biggan': 'BigGAN', 'imagenet_ai_0419_sdv4': 'SD V1.4',
    'imagenet_ai_0419_vqdm': 'VQDM', 'imagenet_ai_0424_sdv5': 'SD V1.5',
    'imagenet_ai_0424_wukong': 'Wukong', 'imagenet_ai_0508_adm': 'ADM',
    'imagenet_glide': 'GLIDE', 'imagenet_midjourney': 'Midjourney',
}

# ---- 校准集定阈值(固定后不再改)----
yc, sc = load('scores/calib_sdv4.npz')
thrs = {
    '0.5': 0.5,
    'FPR5%': thr_fpr(yc, sc, 0.95),
    'FPR1%': thr_fpr(yc, sc, 0.99),
    'maxacc': thr_acc(yc, sc),
}
print("校准得到的阈值:", {k: round(v, 5) for k, v in thrs.items()})
print("校准集内部: ", {k: tuple(round(x, 2) for x in metrics(yc, sc, t)) for k, t in thrs.items()}, "(real, fake, acc)")

# ---- 应用到 8 个 val 子集 ----
rows = []
for f in sorted(glob.glob('scores/val_*.npz')):
    key = os.path.basename(f)[4:-4]
    y, s = load(f)
    for k, t in thrs.items():
        r, fk, a = metrics(y, s, t)
        rows.append((NAME[key], k, r, fk, a))
    r, fk, a = metrics(y, s, thr_acc(y, s))     # oracle:在测试集自己上找阈值,仅作上限
    rows.append((NAME[key], 'oracle', r, fk, a))

df = pd.DataFrame(rows, columns=['gen', 'thr', 'real_acc', 'fake_acc', 'acc'])
order_cols = ['0.5', 'FPR5%', 'FPR1%', 'maxacc', 'oracle']
order_rows = ['BigGAN', 'VQDM', 'Wukong', 'SD V1.4', 'SD V1.5', 'ADM', 'GLIDE', 'Midjourney']

for col in ['acc', 'real_acc', 'fake_acc']:
    t = df.pivot(index='gen', columns='thr', values=col)[order_cols].loc[order_rows]
    print(f"\n== {col} ==")
    print(t.round(2).to_string())

no_sd = df[df.gen != 'SD V1.4']
print("\n== 平均(8 个,含 SD V1.4) ==")
print(df.groupby('thr')[['real_acc', 'fake_acc', 'acc']].mean().loc[order_cols].round(2).to_string())
print("\n== 平均(7 个,去掉 SD V1.4) ==")
print(no_sd.groupby('thr')[['real_acc', 'fake_acc', 'acc']].mean().loc[order_cols].round(2).to_string())

df.to_csv('ufd_genimage_calibrated.csv', index=False)
print("\n已保存 ufd_genimage_calibrated.csv")
