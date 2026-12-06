#!/usr/bin/env python3
"""
汉堡基金 v2 · 估值引擎 (v2.2, 实时价修复)
为5大师各配一套可复算的估值方法, 用真实数据算参考价。
⚠️ 股价/市值/PE/PB 一律优先取【新浪实时行情】(GBK解码), 回退本地快照, 保证最新市场价。
用法: python hamburger_valuate.py 002446
"""
import pandas as pd, numpy as np, pickle, os, sys, json, subprocess

BASE = r'D:/HermesFiles/data/ashare'
code = sys.argv[1].split('.')[0].zfill(6) if len(sys.argv)>1 else '002446'

def get_realtime(code):
    """新浪实时行情 (GBK), 返回最新价/昨收/最高/最低/日期/时间"""
    mkt = 'sz' if code[0] in '03' else ('sh' if code[0] == '6' else 'bj')
    url = f'https://hq.sinajs.cn/list={mkt}{code}'
    try:
        r = subprocess.run(['curl','-s','--max-time','8','-H','Referer: https://finance.sina.com.cn', url],
                           capture_output=True, encoding='gbk', errors='replace', timeout=12)
        txt = r.stdout
        if 'hq_str_' in txt and '"' in txt:
            body = txt.split('"')[1]  # 引号内数据
            f = body.split(',')
            if len(f) > 10:
                return {'price': float(f[3]), 'open': float(f[1]), 'prev_close': float(f[2]),
                        'high': float(f[4]), 'low': float(f[5]), 'date': f[30], 'time': f[31]}
    except Exception:
        pass
    return None

def load():
    mv = pd.read_csv(f'{BASE}/monthly_valuation.csv', dtype={'ts_code':str})
    sl = pd.read_csv(f'{BASE}/stock_list.csv', dtype={'ts_code':str})
    fin = pd.read_csv(f'{BASE}/quarterly_financials_v2.csv', dtype={'ts_code':str})
    with open(f'{BASE}/all_daily_data_adj.pkl','rb') as f:
        daily = pickle.load(f)
    return mv, sl, fin, daily

mv, sl, fin, daily = load()
s = sl[sl['ts_code'].astype(str).str.zfill(6)==code]

# --- 实时价优先(新浪) ---
rt = get_realtime(code)
if rt and rt.get('price'):
    price = rt['price']; prev_close = rt['prev_close']
    chg = (price/prev_close-1)*100 if prev_close and prev_close>0 else None
    src = f"实时(新浪 {rt.get('date','')} {rt.get('time','')})"
else:
    price = s['price'].iloc[0] if not s.empty else np.nan
    chg = None; src = "本地快照(实时获取失败)"

# 股本(稳定) → 用快照市值/快照价
if not s.empty and s['price'].iloc[0] and s['price'].iloc[0]>0:
    shares = s['total_mv'].iloc[0]/s['price'].iloc[0]
    circ_shares = s['circ_mv'].iloc[0]/s['price'].iloc[0]
else:
    shares = circ_shares = np.nan
mv_yi = price*shares/1e8 if shares and not np.isnan(shares) else np.nan
circ_yi = price*circ_shares/1e8 if circ_shares and not np.isnan(circ_shares) else np.nan

# --- 估值历史 ---
v = mv[mv['ts_code'].astype(str).str.zfill(6)==code].replace([np.inf,-np.inf],np.nan)
pe_med = v['pe'].dropna().median(); pb_med = v['pb'].dropna().median()
eps_ttm = v['eps_ttm'].dropna().iloc[-1]; bvps = v['bvps'].dropna().iloc[-1]

# --- 财务 ---
f = fin[fin['ts_code'].astype(str).str.zfill(6)==code].sort_values('report_date')
roe_last = f['roe'].dropna().iloc[-1] if not f['roe'].dropna().empty else np.nan
roes_recent = f['roe'].dropna().tail(4)
roe_norm = roes_recent[roes_recent>-5].mean() if (roes_recent>-5).any() else roes_recent.mean()
ocf_last = f['ocf_per_share'].dropna().iloc[-1] if not f['ocf_per_share'].dropna().empty else np.nan

# --- 技术面 (日线, 未复权) ---
df = None
for k,dd in daily.items():
    if str(k).split('.')[0].zfill(6)==code:
        df = dd.sort_values('trade_date').reset_index(drop=True); break
if df is not None and len(df)>0:
    cc = df['close'].astype(float)
    ma20u=cc.rolling(20).mean().iloc[-1]; ma60u=cc.rolling(60).mean().iloc[-1]
    std2=cc.rolling(20).std().iloc[-1]; mid2=cc.rolling(20).mean().iloc[-1]
    bbu, bbl = mid2+2*std2, mid2-2*std2
    last_date = str(df['trade_date'].iloc[-1])
else:
    bbu=bbl=ma20u=ma60u=mid2=last_date=np.nan

# 实时 PE/PB (用最新现价)
pe_disp = round(price/eps_ttm,1) if eps_ttm and eps_ttm>0 else None
pb_disp = round(price/bvps,2) if bvps and bvps>0 else None

print(f"\n🍔 汉堡基金 v2 · 估值引擎  [{code}]  数据源: {src}")
chg_str = f'{chg:.2f}%' if chg is not None else 'NA'
print(f"📌 最新市场价 {price:.2f} 元 (涨跌幅 {chg_str}) | 总市值 {mv_yi:.1f}亿 | 流通 {circ_yi:.1f}亿")
print(f"   PE(实时,现价/eps_ttm) {pe_disp} | PB {pb_disp} | EPS_ttm {eps_ttm:.3f} | BVPS {bvps:.2f}")
print(f"   历史PE中位 {pe_med:.1f} | 历史PB中位 {pb_med:.1f} | ROE近4期均 {roe_norm:.1f}% | 每股OCF {ocf_last:.2f}")

print("\n" + "="*60)
print("① 巴菲特估值 (基本面: 合理PE×EPS / PB-ROE / DCF)")
eps_conserv = eps_ttm
eps_normal = max(roe_norm/100*bvps, 0.02)
eps_opti = 0.24
buff_reasonable_pe = 25
p_buff_c = eps_conserv*buff_reasonable_pe; p_buff_n = eps_normal*buff_reasonable_pe; p_buff_o = eps_opti*buff_reasonable_pe
pb_fair = min(max(roe_norm/10, 0.5), 2.0); p_buff_pb = pb_fair*bvps
print(f"  合理PE×EPS(TTM {eps_conserv:.2f}): {p_buff_c:.2f}")
print(f"  合理PE×正常化EPS({eps_normal:.2f}): {p_buff_n:.2f}")
print(f"  合理PE×乐观EPS({eps_opti:.2f}): {p_buff_o:.2f}")
print(f"  PB-ROE(合理PB {pb_fair:.2f}×BVPS {bvps}): {p_buff_pb:.2f}")
buff_vals = [p_buff_c,p_buff_n,p_buff_o,p_buff_pb]
print(f"  → 巴菲特参考区间: {min(buff_vals):.2f} ~ {max(buff_vals):.2f} 元 (中枢 {np.median(buff_vals):.2f})")

print("\n② 西蒙斯估值 (技术面: 布林/均线/区间, 日线至"+str(last_date)+")")
print(f"  布林上轨 {bbu:.2f} | 中轨 {mid2:.2f} | 下轨 {bbl:.2f} | MA20 {ma20u:.2f} | MA60 {ma60u:.2f}")
print(f"  → 西蒙斯技术参考: 支撑{bbl:.2f} / 中枢{mid2:.2f} / 上轨{bbu:.2f}")

print("\n③ 伊坎估值 (事件/估值修复: 历史PE中位×EPS)")
p_icahn = pe_med*eps_normal; p_icahn_opt = pe_med*eps_opti
print(f"  历史PE中位({pe_med:.0f})×正常化EPS({eps_normal:.2f}): {p_icahn:.2f}")
print(f"  历史PE中位({pe_med:.0f})×乐观EPS({eps_opti:.2f}): {p_icahn_opt:.2f}")
print(f"  → 伊坎估值修复位: {p_icahn:.2f} ~ {p_icahn_opt:.2f} 元")

print("\n④ 风控估值 (风险调整: 悲观情景/下行支撑)")
p_risk_bear = 1.0*bvps; p_risk_pb_med = pb_med*bvps
print(f"  悲观破净(PB1×BVPS): {p_risk_bear:.2f}")
print(f"  历史PB中位×BVPS: {p_risk_pb_med:.2f}")
print(f"  止损参考(-8% off {price:.2f}): {price*0.92:.2f}")
print(f"  → 风控参考: 支撑{p_risk_bear:.2f} / 合理上沿{p_risk_pb_med:.2f}")

print("\n⑤ 芒格估值 (内在价值/安全边际: 零增长DCF + 保守PB)")
p_munger_dcf = eps_normal/0.10; p_munger_pb = 1.0*bvps if roe_norm<8 else 2.0*bvps
print(f"  零增长DCF(EPS{eps_normal:.2f}/10%): {p_munger_dcf:.2f}")
print(f"  保守PB(ROE{roe_norm:.1f}%): {p_munger_pb:.2f}")
print(f"  → 芒格内在价值: {min(p_munger_dcf,p_munger_pb):.2f} ~ {max(p_munger_dcf,p_munger_pb):.2f} 元")

print("\n" + "="*60)
all_vals = [np.median(buff_vals), mid2, p_icahn, p_risk_bear, p_munger_dcf]
all_vals = [x for x in all_vals if not np.isnan(x)]
ref_lo = min(min(buff_vals), bbl, p_risk_bear, min(p_munger_dcf,p_munger_pb))
ref_hi = max(max(buff_vals), bbu, p_icahn_opt, p_risk_pb_med)
center = np.median(all_vals)
print(f"综合参考价区间: {ref_lo:.2f} ~ {ref_hi:.2f} 元")
print(f"合理价值中枢(各大师估值中位): {center:.2f} 元")
print(f"📌 当前最新市场价 {price:.2f} vs 中枢 {center:.2f} → 溢价 {(price/center-1)*100:.0f}%")
print(f"   相对基本面派低估位: 高估 {(price/np.median([p_munger_dcf,p_buff_n,p_risk_bear])-1)*100:.0f}%")
